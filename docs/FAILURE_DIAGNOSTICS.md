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

## Linux/GPU renderer notes

The rollout path now probes MuJoCo rendering before it creates the LIBERO
environment. That probe is intentionally separate from the official evaluator
and exists only for diagnostics. On Linux with NVIDIA and a working Mesa OSMesa
stack, the safest default is to run with the software renderer:

```bash
NO_PROXY=127.0.0.1,localhost \
no_proxy=127.0.0.1,localhost \
python -m diagnostics.run_rollouts \
  --server-url http://127.0.0.1:8010 \
  --track track1 \
  --n-episodes 1 \
  --max-tasks 1 \
  --max-steps 10 \
  --output diagnostic_runs/renderer_smoke \
  --render-backend osmesa
```

Use `--render-backend egl` only when the host EGL stack can create a headless
device display. If EGL reports `Cannot initialize a EGL device display` or a
missing `PLATFORM_DEVICE` extension, the host does not support that path for
this diagnostic job. The probe output now prints the selected renderer, the
current `MUJOCO_GL` and `PYOPENGL_PLATFORM`, the relevant driver path, the
library search results, and the next command to try.

`PYOPENGL_PLATFORM=osmesa` must be set before any OpenGL or MuJoCo import when
OSMesa is used. The diagnostic runner does that internally now, so the normal
entry point is enough. `LD_LIBRARY_PATH` is no longer rewritten for the whole
process, because that can break the policy server or curl-based localhost health
checks.

### Why ImageMagick/Wand and OpenGL stay separate

ImageMagick/Wand and OpenGL/MuJoCo use different native library families. If a
single broad `LD_LIBRARY_PATH` mixes conda's ImageMagick libraries with the
system OpenGL stack, PyOpenGL can bind the wrong `libGL` and fail with opaque
`glGetError` or null-function-pointer errors. The diagnostics runner therefore
keeps the OpenGL search path and `MAGICK_HOME` handling separate and only sets
them when they are missing.

### Proxy-safe localhost access

The policy server health check and rollout client both need to bypass HTTP
proxies for localhost. Set both variables before invoking the diagnostics
commands:

```bash
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
```

### What the probe failure means

If the real rollout fails during renderer initialization, the problem is not the
policy server and not the synthetic diagnostics path. Do not auto-switch to the
synthetic report. Instead, inspect the probe failure, fix the renderer stack,
and rerun the rollout. The synthetic pipeline remains available separately:

```bash
python -m diagnostics.synthetic --output /tmp/parc-diagnostics-synthetic
python -m diagnostics.all /tmp/parc-diagnostics-synthetic
```

That synthetic run is still useful when the real model or renderer is
unavailable, but it is not a fallback for a failed real rollout.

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
