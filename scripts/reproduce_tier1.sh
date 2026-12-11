#!/bin/bash
# Tier 1 reproduction: the Family C and PAP privacy/leakage numbers, CPU-only.
# Needs this repository plus the pre-extracted representations in data/z_cache/
# (download: README, "Large files").
#
# Covers: the clean, Family C and PAP rows of Table III and Table V (privacy
# columns), Table IV (both halves), Figure 2a source data. It does NOT cover the
# SAM rows (GPU PGD) or the WER columns -- those need the audio corpora and the
# EuroLLM/Whisper checkpoints (README, "Tier 2").
#
#   bash scripts/reproduce_tier1.sh [OUTDIR]
#
# Outputs go to OUTDIR (default: repro_output/), then are diffed against the
# reference values shipped in results/.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
OUT="${1:-$REPO/repro_output}"
mkdir -p "$OUT"

# every script resolves its output dir through slt_config, which honours this:
export SLT_RESULTS="$OUT"

echo "repo:   $REPO"
echo "output: $OUT"
echo
echo "[0/6] checking tier-1 inputs ..."
python3 "$HERE/slt_config.py" || exit 1
echo

echo "[1/6] CV probes, linear vs MLP   (Table III privacy cols, Table IV top)"
python3 "$HERE/mlp_probe_compare_slt.py" \
    --clean_z "$REPO/data/z_cache/cv_meusli_v2.npz" \
    --seed 42 --out "$OUT/mlp_probe_compare_cv_slt.json" || exit 1

echo "[2/6] RST probes, linear vs MLP  (Table IV bottom)"
python3 "$HERE/mlp_probe_compare_rst_indomain_slt.py" \
    --seed 42 --out "$OUT/mlp_probe_compare_rst_indomain_slt.json" || exit 1

echo "[3/6] RST adaptive SMSR          (Table V privacy cols)"
python3 "$HERE/eval_adaptive_smsr_rst_indomain_slt.py" || exit 1

echo "[4/6] PAP rank sweep             (Fig 2a PAP curve, in-text r=4)"
python3 "$HERE/sweep_leace_privacy_slt.py" \
    --clean_z "$REPO/data/z_cache/cv_meusli_v2.npz" || exit 1

echo "[5/6] Family C K sweep           (Fig 2a Family C curve)"
python3 "$HERE/eval_family_c_sweep_slt.py" || exit 1

echo
echo "[6/6] comparing against reference values in results/ ..."
python3 "$HERE/compare_runs.py" --new "$OUT" --ref "$REPO/results"
