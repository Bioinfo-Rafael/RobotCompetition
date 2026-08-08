# PARC failure diagnostics

`diagnostics/` is a local, passive analysis toolkit. It records observations,
executed actions, timing, and optional simulator-only state during a local
example-task rollout. It does **not** change the official evaluator, scorer, or
HTTP protocol. Simulator object positions and collision proxies are explicitly
marked privileged: they are written only after an environment step and are
never supplied to `get_action`.

## Fast local check

```bash
make diagnostics-test
make diagnostics-demo
open /tmp/parc-diagnostics-demo/analysis/report.html  # macOS
```

The demo creates five synthetic traces (success, stuck, oscillation, collision,
failed grasp), runs the complete analysis, and is safe on a Mac without LIBERO
or a model. Real rollouts should be run only on the remote Linux/GPU host.

## Real example-task recording

Start the submission server with optional, passive policy-side recording:

```bash
PARC_DIAGNOSTICS=1 PARC_DIAGNOSTICS_DIR=diagnostic_runs/baseline/policy_debug \
python submissions/smolvla_baseline/policy_server.py --port 8000
python -m diagnostics.run_rollouts --server-url http://127.0.0.1:8000 \
  --track track1 --n-episodes 10 --max-tasks 1 --output diagnostic_runs/baseline --record-video
python -m diagnostics.all diagnostic_runs/baseline
```

The guarded policy hook records `replan`, queue size, generated action chunks,
adapter time and model-forward time in `policy_events.jsonl`; it is inactive
unless `PARC_DIAGNOSTICS=1`. The rollout recorder measures end-to-end `/act`
latency independently. Joining policy events into `policy_debug.npz` is a
planned convenience step; the JSONL remains lossless and inspectable now.

Each run contains `run_metadata.json`, `episodes.csv`, and per episode
`metadata.json`, compressed `trace.npz`, `events.jsonl`, and figures. Raw and
adapter-transformed front/wrist frames are stored when a real recorder runs;
`raw_vs_transformed.png` makes the configured 180-degree flip/resize visible.
Files are intentionally ignored by Git because frames and traces may be large.

## What each figure tells you

- `actions_by_dimension`, `action_norms`, and `rotation_analysis`: action scale,
  sign flips, saturation, and unnecessary rotation. A saw-tooth pattern or
  repeated opposing commands supports an oscillation hypothesis.
- `eef_xyz`, velocity/acceleration/jerk, and 2D/3D trajectories: whether the
  arm approaches, revisits locations, stalls, or takes an excessive path.
- `gripper_timeline`: whether close/open changes line up with object motion;
  rapid toggles indicate chatter.
- `chunk_*_heatmap`: the requested action chunk. Feature extraction compares
  overlapping future actions at replans, reports MSE/MAE/cosine/sign mismatch,
  boundary jumps, and tail drift; high tail drift suggests open-loop chunks are
  too long.
- `contact_sheet` and `raw_vs_transformed`: camera orientation/view mapping and
  key events in one glance.
- `success_vs_failure_distributions` and `correlation_pearson`: descriptive
  group separation only; small samples must not be interpreted as p-values.
- `report.html` and `failure_atlas.html`: summary, breakdowns, worst episodes,
  direct plot/image/video links, and multi-label taxonomy.

`distribution_shift.py` accepts a participant-provided compatible training NPZ
and compares image/state/action ranges. `sensitivity/` provides offline view
ablation and perturbation variants; it never applies them to a competition
rollout. Model-internal flow-matching iteration diagnostics are deliberately
not implemented: the shipped LeRobot API does not expose them stably without
altering the model implementation.

## Comparing policies/replan intervals

```bash
python -m diagnostics.compare_runs diagnostic_runs/baseline diagnostic_runs/replan10 diagnostic_runs/replan20
```

It writes a CSV and HTML table with per-metric means, paired task/seed deltas
when possible, win/tie/loss, and a descriptive bootstrap interval. It does not
claim statistical significance.
