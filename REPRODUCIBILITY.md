# Reproducibility record

What we checked before publishing this repository, what passed, and — more
usefully — what does *not* reproduce exactly and why. The goal is that anyone
who clones this and gets a different number can tell immediately whether they
have found a real problem or a known, characterised one.

Two verification passes: **2026-08-12** (checkpoint provenance) and
**2026-09-09** (full re-verification for release).

---

## 1. Every number in the paper traces to the shipped results — VERIFIED

`scripts/verify_paper_numbers.py` checks each value as typeset in the paper
against the reference JSONs in `results/`. This catches transcription errors
between experiment output and manuscript.

```
71/71 checks passed
```

Covering Table III (all rows incl. SAM, both WER sub-columns), Table IV (both
halves), Table V (all rows incl. SAM), Figure 2a endpoints, and the in-text
r=4 matched-suppression comparison. Run it yourself — it needs no compute.

## 2. Checkpoint provenance — VERIFIED, and one real bug found

Every `.pt` was checksummed against the exact file referenced by the JSON that
reports its number, rather than matched by filename. That caught a genuine
packaging error:

> The checkpoint directory contained a top-level `lora_best.pt` sitting
> alongside `r70/lora_best.pt`. The plausible-looking top-level file is
> referenced by **no published result** — every WER number (pilot, smoke test,
> and the full 46,421-utterance run) uses the `r70/` one, and the two differ in
> all 96 tensors (max abs diff 0.0097 — a different training run, not a
> serialisation artefact). Shipping the wrong one would have silently produced
> a different WER. The correct file ships as `lora_best_r70.pt`.

`checksums.sha256` pins all 17 binary artefacts. The Family C checkpoint pair
had no such ambiguity (single unambiguous file).

## 3. End-to-end reproduction

| what | result |
|---|---|
| CV probes (Table III privacy cols, Table IV top), Aug-12 | **exact**, 0/30 cells differ |
| CV WER, PAP + LoRA, 1000-utt pilot, on a *different GPU* | **exact to 13+ decimals** |
| CV WER, Family C + LoRA, **full 46,421-utt test**, sharded over 2 GPUs | **exact**, 0.0000000000 pp |
| RST probes (Table IV bottom), Sep-09, under drifted libraries | linear cells **exact**; MLP cells ≤0.4pp |
| Table V **privacy columns** (all 3 rows + SMSR), Sep-09 | **exact**, 0.0000 pp on every cell |
| Table V WER, Sep-09 | clean / Family C / SAM **bit-identical**; PAP differs 0.5pp (see §5b) |
| Table III **SAM row**, Sep-09 | adaptive speaker 98.7290 **exact**; fixed-probe 0.0% and both WER cells **exact**; three non-target cells drift ≤0.15pp (see §5c) |
| Fig 2a Family C curve, Sep-09 | **exact** at every K except K=50 (0.05pp); the reported K=20 is exact |
| Fig 2a PAP rank curve, Sep-09 | endpoints **exact** (r=0 and the reported r=68); intermediate ranks ≤0.20pp |
| Figure 2 regeneration | data values **exact** (PDF bytes differ — PDFs embed timestamps) |

## 4. Library drift is survivable for the deterministic numbers

The September pass deliberately ran on a *drifted* environment: **pandas 3.0.5**
(paper used 2.3.3 — a major version jump) and scikit-learn 1.7.1 (paper: 1.7.2).

This mattered because CV label alignment depends on
`df.sample(n=8192, random_state=42)`, so a change in pandas' sampling RNG would
have shifted every CV number wholesale. It did not: sample sizes (8192 / 3934),
speaker count (69 with complete labels, of the 71 encoder IDs) and LEACE rank (68 = 69 - 1) were unchanged, and the numbers the
paper argues from reproduced exactly — speaker 75.4 / 54.6 / 5.5, the whole PAP
row, both CV SMSR values, and on the affective side the 15.293% emotion
accuracy and 0.819 SMSR.

What did move, by ≤0.4pp, is covered in §5a: a small number of cells with
borderline predictions. Exact reproduction of *every* decimal requires the
pinned `scikit-learn==1.7.2`, not merely a nearby version.

## 5. What does NOT reproduce exactly

### 5a. A handful of cells move by ≤0.4pp across library versions

We initially assumed the split would be "linear probes are deterministic, MLP
probes are stochastic". **We measured it, and that is wrong.** In the Sep-09
pass, every CV MLP cell reproduced *exactly* while seven linear cells drifted; on
RST it was the reverse — linear exact, MLP drifting. Which cells drift depends on
the run (see the Dec-09 pass below), not on the probe type.

What actually predicts drift is how much probability mass sits near a decision
boundary. A cell whose predictions are decisive reproduces bit-exactly; a cell
with borderline points flips a few predictions under any numerical perturbation
(a library patch version, a different BLAS thread count). The magnitudes are
correspondingly tiny — on the 3934-utterance CV test set, 0.0254pp is *one*
flipped prediction and 0.0763pp is three.

Measured on 2026-09-09 (sklearn 1.7.1 / pandas 3.0.5 vs the pinned 1.7.2 / 2.3.3):

| | max drift |
|---|---|
| CV linear cells (gender / age / accent, clean and Family C) | 0.0763 pp (3 predictions) |
| CV MLP cells — all of them | **exact** |
| CV speaker cells (the target), all PAP cells, both SMSR values | **exact** |
| RST linear cells | **exact** |
| RST MLP cells | 0.40 pp (16 predictions) |

A third pass on **2026-12-09**, on a different machine (FBK Atlas, 16 CPU cores)
and with the **pinned** versions from `requirements.txt`, shows that pinning the
libraries is not enough to make every decimal exact: the hardware/BLAS also
matters. This time the CV *MLP* gender cells drifted and almost every CV linear
cell was exact:

| | max drift (Dec-09, pinned versions) |
|---|---|
| CV MLP gender (clean and Family C) | 0.4067 pp (16 predictions) |
| CV MLP SMSR (Family C) | 0.2034 pp |
| CV linear cells | 0.0508 pp (Family C gender, 2 predictions); all others exact |
| CV speaker cells (the target), all PAP cells | **exact** |
| RST MLP emotion (clean / Family C) | 0.40 / 0.13 pp |
| Table V privacy columns (all 18 values) | **exact** |

A useful regularity: the **reported operating points are exact**, and it is the
intermediate sweep points that wobble. Family C at K=20 reproduces exactly
(54.6263) while K=50 moves 0.05pp; PAP at full erasure r=68 reproduces exactly
(5.5923 speaker, 53.1012 accent) while intermediate ranks move up to 0.20pp.
That is the same boundary-mass story: a fully erased or clearly-separated
representation gives decisive predictions.

Nothing the paper argues from is affected: speaker 75.4 / 54.6 / **5.5**, the
entire PAP row, and the SMSR values reproduce exactly. What *would* print
differently at the paper's 1-decimal precision, if you run on sklearn 1.7.1
rather than the pinned 1.7.2:

- Table III **Age** column: the 82.7 baseline reads 82.8, Family C's 67.3 reads 67.2.
- The in-text r=4 matched-suppression comparison: speaker 55.4 reads 55.3,
  accent 73.1 reads 72.9, age 78.8 reads 78.9 (gender 86.1 is unchanged).

All are ≤0.2pp and none change the comparison being made — at r=4 PAP still
preserves more of every demographic than Family C at K=20 (72.9 vs 64.6 accent,
78.9 vs 67.3 age, 86.1 vs 82.6 gender).

`compare_runs.py` therefore bands differences at 0.5pp rather than by probe
type, and prints the implied number of flipped predictions.

### 5b. Table V, PAP WER: 22.20 vs the published 21.71

The one substantive gap. In the September re-run of Table V's WER column, three
of the four conditions came back **bit-identical to 16 digits** (clean
0.2509378020290098, Family C 0.4379282273837968, SAM 0.24861067436943532) and
only PAP differed, 22.20 vs 21.71 (0.50 pp).

Root-caused: PAP is the only condition whose operator is **refit at run time**
inside the decode script, and LEACE's fit inverts a 2048x2048 covariance
(whitening). That fit is *not* bit-stable across BLAS thread counts — refitting
the same eraser under `OMP_NUM_THREADS` of 1 / 8 / 96 gives Frobenius norms of
46.073697081630044 / 46.07369708163008 / 46.07369708163008. The difference is
~1e-13 relative, but beam-search decoding converts a tiny input perturbation
into discrete token flips, and on 752 short utterances a handful of flipped
tokens moves WER by ~0.5pp. Family C reproduces exactly because its operator is
an SVD of a 7x2048 centroid matrix — numerically trivial by comparison.

Reproduce the diagnostic with `verify_20260909/leace_determinism.py` (thread
sweep over the same fit).

The scientific claim is unaffected: PAP at 22.2% against a 25.1% clean baseline
is still *below* clean, still "no degradation", and still nowhere
near Family C's +18.7 pp. But the exact 21.7 in Table V should be read as
"21.7 on the authors' BLAS configuration", not as a bit-reproducible constant.

### 5c. Table III SAM row: three non-target cells drift ≤0.15 pp

Re-running the SAM row reproduced the load-bearing numbers exactly — adaptive
speaker recovery 98.7290% (the paper's "98.7", i.e. the whole
illusion-of-privacy finding), the fixed-probe 0.0%, and both WER cells
(7.7410 → 7.8868). The three non-target adaptive accuracies moved slightly:

| cell | Sep-09 | published |
|---|---|---|
| gender | 92.3233 | 92.2725 |
| age | 85.8414 | 85.7397 |
| accent | 90.6457 | 90.7982 |

At the paper's 1-decimal precision, gender is unchanged (92.3) while age
(85.7→85.8) and accent (90.8→90.6) would round differently. SAM's defended
representations are regenerated by GPU PGD rather than loaded from a fixed
operator, so the probes retrained on them inherit that float-level
nondeterminism. Nothing in the paper's argument depends on these decimals.

## 6. Environment notes for anyone reproducing

- `requirements.txt` pins what the published numbers used; the containers we
  re-verified on had already drifted from it (see §4), which is the realistic
  case.
- The import surface is larger than the scripts suggest: the Tier-2 decoding
  path pulls `peft`, `jiwer` and (transitively, via `slam_llm`) `wandb`. None
  were present in our own containers at re-verification time.
- Tier-2 also downloads ~1.5 GB of EuroLLM weights on first run.
- For bit-stable Tier-2 results, pin BLAS threads (`OMP_NUM_THREADS`) — see §5b.
- Tier 1 also needs `torch` (imported by `fit_leace_projector_slt.py` and
  `eval_family_c_sweep_slt.py`); the CPU build of 2.9.1 is enough. Found when
  reproducing on a clean environment (FBK Atlas, 2026-12-09).
- The scripts find the bundled `vendor/` modules through `slt_config.VENDOR`.
  Earlier copies pointed at an internal path (`/workspace/ssepanta/vpc2026`)
  instead, so Tier-2 imports of `whisper_anon` failed outside the authors' machines.
- `eval_family_c_sweep_slt.py` (Fig 2a Family C curve) read its CV inputs from internal
  paths; it now uses the bundled `data/z_cache` and `label_encoders.json`. Its extra
  RST->AC emotion columns need an unshipped cross-corpus cache and are skipped (written
  as null) unless `SLT_RST_AC_CACHE` points at it. Figure 2a does not use them.

## 7. Still not independently verified

- **Table II** is reproduced from our prior Odyssey 2026 paper; no script
  here recomputes it.
- The **PAP + LoRA full-test WER** was verified at the 1000-utterance pilot
  scale (exact) but not re-run over all 46,421 utterances in the September pass;
  the Family C equivalent was, and matched exactly.
- Audio-corpus drift: Common Voice re-releases could change the underlying
  audio behind `privacy_metadata_cv_stage.csv`. RAVDESS/SAVEE/TESS are static.
