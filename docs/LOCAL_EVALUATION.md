# Reproducible local evaluation and rollout diagnostics

The policy server and evaluator are deliberately separate processes. SmolVLA,
LeRobot, CUDA, and model weights belong to the policy environment. LIBERO,
MuJoCo, PyOpenGL, ImageMagick, and the software renderer belong to the evaluator.
They communicate only through the PARC HTTP protocol.

## Reproducible components

| Component | Pinned value |
|---|---|
| Evaluation Python | 3.10 |
| pip / setuptools / wheel | 26.2.1 / 81.0.0 / 0.47.0 |
| MuJoCo | 3.7.0 |
| robosuite | 1.4.0 |
| PyOpenGL | 3.1.9 |
| NumPy | 1.26.4 |
| SciPy | 1.15.3 |
| h5py | 3.13.0 |
| Mesa/OSMesa | 24.3.4, built in a private prefix |
| LIBERO-plus | `4976dc30028e805ff8094b55501d532c48fec182` |
| Base LIBERO assets | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |
| LIBERO-plus asset dataset | `dd2bd61b7d9a6fef1abc52d606e983b41886a149` |

Python pins are in `requirements/evaluation.txt`. `setup.sh` verifies existing
LIBERO checkouts instead of silently moving them to another revision. It uses
the repository checkout through `PYTHONPATH=<repo>/LIBERO-plus:<repo>:<repo>/compe`
and does not install another LIBERO distribution from PyPI.

## One-command local smoke test (macOS or Linux with Docker)

Docker is the supported path on macOS because the evaluation target is Linux
and OSMesa is a Linux runtime:

```bash
make diagnostics-local-smoke
```

This builds `Dockerfile.evaluation`, starts the unmodified random policy server
in one container, then runs the evaluator in a second container. The evaluator
checks Python/PyOpenGL, OSMesa, MuJoCo `GLContext`, a 64x64 RGB render, LIBERO
import and task initialization, policy health, a 1 task x 1 episode x 10 step
rollout, and diagnostics report generation. Traces are written under
`diagnostic_runs/` and ignored by Git.

The random protocol server uses the dedicated `policy-smoke` image target
(Python/FastAPI/msgpack/NumPy only). Mesa, LIBERO, MuJoCo, and evaluator
libraries exist only in the `evaluation-tested` target. Its direct pins are in
`requirements/policy-smoke.txt`.

For renderer-only verification:

```bash
make diagnostics-renderer-smoke
```

## Native Linux evaluator

Use a dedicated Python 3.10 and private Mesa prefix. The script never modifies
the training environment:

```bash
PYTHON=python3.10 scripts/setup_local_evaluation.sh
```

Building Mesa requires a compiler, Meson/Ninja, LLVM development headers, and
the standard Mesa build headers. On managed hosts where those are unavailable,
build `Dockerfile.evaluation` or provide a previously built prefix:

```bash
PARC_OSMESA_PREFIX=/path/to/mesa-24.3.4 \
PYTHON=python3.10 \
scripts/setup_local_evaluation.sh
```

The renderer variables are applied only to wrapper child processes:

```bash
PARC_OSMESA_PREFIX="$PWD/.parc-eval/osmesa" \
scripts/run_local_diagnostics.sh renderer-smoke
```

The wrapper sets `LD_PRELOAD`, `LD_LIBRARY_PATH`, `MUJOCO_GL`,
`PYOPENGL_PLATFORM`, `LIBGL_ALWAYS_SOFTWARE`, `GALLIUM_DRIVER`,
`LIBGL_DRIVERS_PATH`, `MAGICK_HOME`, `PYTHONPATH`, `LIBERO_ROOT`, `NO_PROXY`,
and `no_proxy`. It does not export them into the calling shell and does not put
renderer libraries into the policy server.

The default Gallium driver is `llvmpipe` on x86_64 Linux. On ARM64 Linux
(including Docker Desktop on Apple Silicon), the wrapper selects `softpipe`:
Mesa 24.3.4's LLVM JIT path can segfault while rendering under the ARM64 Docker
virtualization layer, whereas the same private OSMesa build renders correctly
with `softpipe`. Override this explicitly only when testing a known host:

```bash
PARC_GALLIUM_DRIVER=llvmpipe scripts/run_local_diagnostics.sh renderer-smoke
```

Do not use `menpo/osmesa`: its 2016 binary requires the obsolete
`libgcrypt.so.11` ABI. Do not create a compatibility symlink or replace system
Mesa/NVIDIA libraries.

## Start the real SmolVLA policy server

In the separate Python 3.12 inference environment:

```bash
conda activate smolvla-train
PREF="$(pwd)"
PARC_USE_INSTALLED_LEROBOT=1 \
PARC_DIAGNOSTICS=1 \
PARC_DIAGNOSTICS_DIR="$PREF/diagnostic_runs/smolvla/policy_debug" \
NO_PROXY=127.0.0.1,localhost \
no_proxy=127.0.0.1,localhost \
python submissions/smolvla_baseline/policy_server.py \
  --config /tmp/parc_policy_diagnostics.yaml \
  --port 8010
```

Verify it from another terminal:

```bash
curl --noproxy '*' http://127.0.0.1:8010/health
```

## Run a real rollout smoke test

On native Linux, with the policy server healthy:

```bash
PARC_OSMESA_PREFIX="$PWD/.parc-eval/osmesa" \
PARC_SERVER_URL=http://127.0.0.1:8010 \
scripts/run_local_diagnostics.sh full-smoke
```

This executes the required `track1`, one episode, one task, ten steps, seed 42,
with the renderer probe enabled. It then runs `diagnostics.all` on the output.

To run the containerized evaluator against a policy on the same Linux host:

```bash
docker build -f Dockerfile.evaluation -t parc2026-evaluation .
docker run --rm --network host \
  -e PARC_SERVER_URL=http://127.0.0.1:8010 \
  -v "$PWD/diagnostic_runs:/workspace/diagnostic_runs" \
  parc2026-evaluation \
  scripts/run_local_diagnostics.sh full-smoke
```

## Failure evidence

`diagnostics.renderer_smoke` prints the evaluation Python, Python version,
renderer backend, `PYTHONPATH`, `LIBERO_ROOT`, `LD_PRELOAD`, library paths,
loaded `libOSMesa` mappings, MuJoCo version, and `ldd` output when a stage
fails. A renderer failure is not hidden with `--no-render-probe`; repair the
private renderer prefix and rerun the same command.
