#!/usr/bin/env bash
set -euo pipefail

candidate_dir=${1:-/home/suzuki/PARC2026_FINAL/candidates}
evaluator=${TRACK1_EVALUATOR:-/home/suzuki/RobotCompetition/evaluate.py}
output_root=${TRACK1_OUTPUT_ROOT:-/home/suzuki/PARC2026_FINAL/experiments/replan_sweep}

for replan in null 5 10 20 50; do
  zip="$candidate_dir/replan_${replan}.zip"
  output="$output_root/replan_${replan}"
  printf 'EVAL_OUTPUT_DIR=%q python3 %q %q --n-episodes 2 --max-steps 300 --seed 42\n' \
    "$output" "$evaluator" "$zip"
done
