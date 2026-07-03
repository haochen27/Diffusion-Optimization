#!/bin/bash
# Sweep all problems x algorithms on the 5-image FFHQ test set.
# Incompatible pairs are skipped cleanly by the solver compat check.
# Usage: bash scripts/run_all.sh [exp_name]
set -u
cd "$(dirname "$0")/.."
EXP=${1:-sweep}

PROBLEMS=(gaussian_blur motion_blur down_sampling inpainting phase_retrieval
          nonlinear_blur hdr gaussian_blur_poisson motion_blur_poisson inpainting_poisson)
ALGOS=(wiener cg gd lbfgs lm newton pgd fista dr admm pdhg rl irls dfo mh mala smc)

for p in "${PROBLEMS[@]}"; do
  for a in "${ALGOS[@]}"; do
    echo "=== problem=$p algorithm=$a ==="
    python main.py problem="$p" algorithm="$a" exp_name="$EXP" || echo "FAILED: $p/$a"
  done
done
