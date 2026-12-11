# PAP: Privacy-Aware Projector

**PAP is the privacy version of the MEUSLI projector.** MEUSLI is the
multilingual speech projector of the SpeechTek group at FBK. It connects a
Whisper encoder to an LLM for ASR. The original projector is here:
[SpeechTek/MEUSLI_projector_v2](https://huggingface.co/SpeechTek/MEUSLI_projector_v2)
(other variants: [SpeechTek on Hugging Face](https://huggingface.co/SpeechTek)).

PAP starts from the MEUSLI projector and removes speaker information from its
output. It folds a closed-form LEACE eraser into the projector weights, then
re-fits the decoder LoRA so that ASR quality is kept.

This repository has the code and reference results for the SLT 2026 paper
*Privacy Leakage in Speech-LLMs: Detection and Mitigation*.

The paper studies whether privacy defenses for speech-LLMs survive an **adaptive
attacker** — one that retrains its probe on the defended representations rather
than reusing the probe the defense was built to fool. It compares three defenses
on a Whisper → MEUSLI projector → EuroLLM pipeline:

| | what it does | needs training? |
|---|---|---|
| **SAM** | adversarial perturbation of the log-mel input (inference-time) | no |
| **Family C** | removes the top-K attribute-centroid subspace from the projector output | closed-form fit only |
| **PAP** (ours) | folds a closed-form LEACE eraser into the MEUSLI projector, then re-fits the decoder LoRA | closed-form fit + short LoRA fine-tune |

Headline result: under the adaptive attacker, SAM's apparent protection
disappears (speaker ID *rises* to 98.7%), while PAP drives it from 75.4% to 5.5%
— near the 1.4% chance floor — at ≈1.4pp WER.

---

## What you can reproduce, and what you need for it

Reproduction is split in two tiers because they have very different requirements.

### Tier 1 — every privacy/leakage number, CPU-only, self-contained

No GPU, no audio, no model downloads. Needs this repository plus the
pre-extracted projector representations (`data/z_cache/`, 288 MB), which are
distributed separately (see "Large files" below).
Covers Table III (privacy columns), Table IV (both halves), Table V (privacy
columns), and Figure 2a's source data — i.e. all the actual privacy claims.

```bash
pip install -r requirements.txt
# first place the z_cache .npz files under data/z_cache/ (see "Large files")
bash scripts/reproduce_tier1.sh          # ~1-2 h on a many-core CPU box
```

That writes fresh outputs to `repro_output/` and diffs them against the
reference values in `results/`. To check the shipped reference values against
the numbers as typeset in the paper instead:

```bash
python3 scripts/verify_paper_numbers.py  # 71 checks, no computation
```

### Tier 2 — the WER columns

The WER columns (Table III's two WER sub-columns, Table V's WER column) decode
real audio through the full pipeline, so they additionally need:

- **audio corpora**, which we cannot redistribute: Common Voice (English), and
  RAVDESS + SAVEE + TESS for the affective setting;
- **model checkpoints** from HuggingFace: `openai/whisper-large-v3-turbo`,
  EuroLLM-1.7B-Instruct, and the `SpeechTek/MEUSLI_projector_v2` projector;
- **SLAM-LLM** (pinned to commit `1b7cc72`), whose `slam_llm` package the
  decoding controller imports.

Point the config at your copies and run the Tier-2 scripts directly:

```bash
export SLT_SLAM_LLM=/path/to/SLAM-LLM
export SLT_EUROLLM=/path/to/eurollm-1.7b-instruct
export SLT_MEUSLI_CKPT=/path/to/MEUSLI_projector_v2/model.pt
python3 scripts/eval_wer_xd_lora_slt.py --xd_ckpt ... --xd_lora ...   # CV WER
python3 scripts/eval_wer_rst_indomain_slt.py --device cuda:0          # Table V WER
```

All paths resolve through `scripts/slt_config.py`, which reads environment
variables and otherwise falls back to repo-relative defaults — print them with
`python3 scripts/slt_config.py`.

---

## Layout

```
scripts/       all code (flat: the scripts import each other by module name)
data/
  z_cache/     pre-extracted projector representations (.npz) - Tier 1 inputs
  metadata/    label metadata (.csv.gz) + label encoders
checkpoints/   the PAP and Family C projectors + their decoder LoRAs
results/       reference outputs: every number in the paper comes from these
  seed_spread/ 5-seed probe runs backing the variance claim
vendor/        in-house modules the GPU scripts import (whisper_anon, stage_sam_control)
```

### Large files

The git repository holds code, metadata and reference results only (~3 MB).
The binaries are distributed separately:

- `checkpoints/` (209 MB): the PAP projector (`meusli_d_leace/projector_leace.pt`,
  `proj_r4.pt`), the PAP decoder LoRA (`lora_best_r70.pt`) and the Family C
  projector + LoRA.
- `data/z_cache/` (288 MB): pre-extracted projector representations, the
  Tier-1 inputs.

Download location: *to be added.* Place the files at the paths above;
`checksums.sha256` lists the exact files and their hashes
(`sha256sum -c checksums.sha256`).

The `.npz` files are derived from Common Voice, RAVDESS, SAVEE and TESS. Use
them under the terms of those corpora.

### A note on `data/metadata/privacy_metadata_cv_stage_slim.csv.gz`

The original CV metadata file is 167 MB, over GitHub's 100 MB per-file limit.
The shipped file keeps **every row in the original order** and drops only the
columns the probe scripts never read (`audio_path`, `transcript`, `target`,
`key`, `emotion`). This matters because label alignment depends on
`.sample(n=8192, random_state=42)`, which is sensitive to row count and order.
We verified the slim file yields **bit-identical label arrays** to the full one
(all 8 arrays, train and test). Tier-2 decoding needs the original file, since
it reads `audio_path`.

### Speaker count

`label_encoders.json` lists 71 speakers, but 2 have no gender label and are
dropped. The experiments use 69 speakers (chance level 1.4%).

---

## Which script produces which number

| Paper artifact | Script | Reference output |
|---|---|---|
| Table III — SAM row | `eval_sam_cv_slt.py` | `results/sam_cv_slt.json` |
| Table III — Family C / PAP privacy cols | `mlp_probe_compare_slt.py` | `results/mlp_probe_compare_cv_slt.json` |
| Table III — PAP row (also) | — | `results/xd_probe_leace_slt.json` |
| Table III — WER cols | `eval_wer_xd_lora_slt.py` (+ `combine_pap_lora_shards_slt.py`) | `results/wer_*_cv_slt.json` |
| Table IV — CV half | `mlp_probe_compare_slt.py` | `results/mlp_probe_compare_cv_slt.json` |
| Table IV — RST half | `mlp_probe_compare_rst_indomain_slt.py` | `results/mlp_probe_compare_rst_indomain_slt.json` |
| Table V — privacy cols | `eval_adaptive_smsr_rst_indomain_slt.py` | `results/adaptive_smsr_rst_indomain_slt.json` |
| Table V — SAM row | `eval_sam_rst_indomain_slt.py` | `results/sam_rst_indomain_slt.json` |
| Table V — WER col | `eval_wer_rst_indomain_slt.py` | `results/wer_rst_indomain_slt.json` (PAP cell: see "Known deviation" below) |
| Fig 2a — PAP curve | `sweep_leace_privacy_slt.py` | `results/leace_privacy_sweep_cv_slt.json` |
| Fig 2a — Family C curve | `eval_family_c_sweep_slt.py` | `results/family_c_sweep_slt.json` (the `rst_emotion*` fields come from a superseded cross-corpus cache that is not shipped; they are skipped unless `SLT_RST_AC_STAGE_CACHE` is set, and no figure or table uses them) |
| Fig 2 (rendering) | `plot_fig2_slt.py` | `figures/fig2_leakage_slt.pdf` |
| Seed-variance appendix | `run_probe_seed_spread.sh` → `aggregate_probe_seed_spread.py` | `results/seed_spread/` |

Table II is reproduced from our prior Odyssey 2026 paper (Sepanta & Brutti) and is
not recomputed here. Table I is corpus statistics.

Several files keep names from earlier iterations of the project and are easy to
mistake for dead code. They are **imported as libraries** and must stay:

- `eval_wer_xd_lora_slt.py` — written for an earlier ablation ("[X-D]"), now the
  generic two-pass WER decoder behind every Table III WER cell.
- `eval_sam_rst_ac_slt.py`, `eval_adaptive_smsr_rst_ac_slt.py` — the in-domain
  RST scripts import helper functions from them. Their own `main()` targets a
  superseded cross-corpus setting and should not be run.
- `train_meusli_d_lm.py`, `train_meusli_d_lm_b.py`, `train_meusli_d_lm_conf.py` —
  superseded projector trainers from before PAP, but `refit_lora_leace_slt.py`
  loads LM-loss/collation helpers out of them at import time. Do not run them
  as trainers; PAP does not train a projector.

---

## Expected exactness

Not every number is exactly reproducible, and the difference is principled:

- **Most cells reproduce bit-exactly**, including everything the paper argues
  from: speaker accuracy 75.4 / 54.6 / 5.5, the whole PAP row, and the SMSR
  values. Closed-form fits (LEACE, Family C) and decisive probes are stable.
- **A few cells move by <=0.4pp** across library versions. This is *not* a
  linear-vs-MLP split — we measured that and it does not hold (on CV every MLP
  cell was exact while seven linear cells drifted; on RST the reverse). It
  tracks how many test points sit near a decision boundary: 0.0254pp is one
  flipped prediction out of 3934. Reproducing every decimal needs the pinned
  `scikit-learn==1.7.2`. Full table in `REPRODUCIBILITY.md` §5a.
- **WER** — deterministic *when the defense operator is loaded from a fixed
  checkpoint*. We re-decoded the same checkpoint on a different GPU and got
  bit-identical WER, and in Table V the clean, Family C and SAM conditions
  reproduced to 16 digits.

  **Known deviation — Table V, PAP: 22.2 vs the published 21.7.** This is the
  one number in the paper we could not reproduce exactly, and we are leaving
  the published value as it stands. PAP's Table V row is the only condition
  whose eraser is *refit at run time* rather than loaded, and the LEACE fit
  inverts a 2048x2048 covariance whose result is not bit-stable across BLAS
  thread counts (~1e-13 relative). Beam search turns that into occasional token
  flips, and across only 752 short utterances that moves WER by ~0.5 pp. The
  paper's claim is unaffected: PAP at 22.2 is still below the 25.1 clean
  baseline, and still nowhere near Family C's +18.7 pp. Read 21.7 as "on the
  authors' BLAS configuration". Full diagnosis in `REPRODUCIBILITY.md` §5b.

`requirements.txt` pins the versions the published numbers were produced with;
`requirements_frozen.txt` is the full environment dump. See `REPRODUCIBILITY.md`
for the verification log, including a checkpoint-provenance bug we found and
fixed while preparing this release.

---

## Citation

Please cite the SLT 2026 paper. (BibTeX to be added once the proceedings entry
is available.)

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The
upstream models (Whisper, EuroLLM, the MEUSLI projector) and the speech corpora
keep their own licenses.
