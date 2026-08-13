#!/usr/bin/env bash
set -euo pipefail

root=/home/suzuki/PARC2026_FINAL
mkdir -p \
  "$root/baseline_locked" \
  "$root/candidates" \
  "$root/experiments/replan_sweep" \
  "$root/data_explore/outputs" \
  "$root/data_explore/figures" \
  "$root/data_explore/videos" \
  "$root/logs"
