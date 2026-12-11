#!/bin/bash
# 5-seed spread for the Table IV probe comparisons (CV speaker + RST emotion).
# CPU-only, runs on cached Z. Seeds 42..46 in parallel (42 = published, sanity check).
# Run INSIDE a container (paths are /workspace).  Outputs -> results/seed_spread/.
set -u
SLT="/workspace/ssepanta/SLT 2026"
OUT="$SLT/results/seed_spread"
mkdir -p "$OUT"

export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12

for SEED in 42 43 44 45 46; do
  (
    python3 "$SLT/src/mlp_probe_compare_slt.py" \
        --clean_z "$SLT/results/z_cache/cv_meusli_v2.npz" \
        --seed $SEED --out "$OUT/mlp_probe_compare_cv_seed${SEED}.json" \
        > "$OUT/cv_seed${SEED}.log" 2>&1
    python3 "$SLT/src/mlp_probe_compare_rst_indomain_slt.py" \
        --seed $SEED --out "$OUT/mlp_probe_compare_rst_seed${SEED}.json" \
        > "$OUT/rst_seed${SEED}.log" 2>&1
  ) &
done
wait
echo "ALL SEEDS DONE" > "$OUT/DONE"
