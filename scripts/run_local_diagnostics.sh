#!/usr/bin/env bash
# Process-local bootstrap for modern OSMesa evaluation. It never starts or
# modifies the policy server environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-full-smoke}"
if [ "$#" -gt 0 ]; then
    shift
fi

SERVER_URL="${PARC_SERVER_URL:-http://127.0.0.1:8010}"
OUTPUT="${PARC_DIAGNOSTICS_OUTPUT:-$ROOT/diagnostic_runs/smoke_$(date +%Y%m%d_%H%M%S)}"
EVAL_PYTHON="${PARC_EVAL_PYTHON:-$ROOT/.parc-eval/venv/bin/python}"

if [ ! -x "$EVAL_PYTHON" ] && [ -x "$ROOT/venv/bin/python" ]; then
    EVAL_PYTHON="$ROOT/venv/bin/python"
fi

if [ ! -x "$EVAL_PYTHON" ]; then
    echo "Evaluation Python not found. Set PARC_EVAL_PYTHON or run setup.sh." >&2
    exit 2
fi

find_osmesa_prefix() {
    local candidate
    for candidate in \
        "${PARC_OSMESA_PREFIX:-}" \
        /opt/parc-osmesa \
        "$ROOT/.parc-eval/osmesa" \
        "$ROOT/.parc-osmesa"; do
        if [ -n "$candidate" ] && [ -f "$candidate/lib/libOSMesa.so" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

OSMESA_PREFIX="$(find_osmesa_prefix || true)"
if [ -z "$OSMESA_PREFIX" ]; then
    echo "Modern OSMesa was not found. Set PARC_OSMESA_PREFIX to its private prefix." >&2
    echo "Do not use the obsolete menpo/osmesa package." >&2
    exit 2
fi

OSMESA_LIBRARY="$OSMESA_PREFIX/lib/libOSMesa.so"
DRIVER_PATH="$OSMESA_PREFIX/lib/dri"
if [ ! -d "$DRIVER_PATH" ]; then
    DRIVER_PATH="$(find /usr/lib -type d -name dri -print -quit 2>/dev/null || true)"
fi
if [ -z "$DRIVER_PATH" ]; then
    DRIVER_PATH="$OSMESA_PREFIX/lib/dri"
fi

LOCAL_PYTHONPATH="$ROOT/LIBERO-plus:$ROOT:$ROOT/compe"
if [ -n "${PYTHONPATH:-}" ]; then
    LOCAL_PYTHONPATH="$LOCAL_PYTHONPATH:$PYTHONPATH"
fi

if [ -n "${PARC_GALLIUM_DRIVER:-}" ]; then
    GALLIUM_DRIVER_NAME="$PARC_GALLIUM_DRIVER"
else
    case "$(uname -m)" in
        aarch64|arm64) GALLIUM_DRIVER_NAME="softpipe" ;;
        *) GALLIUM_DRIVER_NAME="llvmpipe" ;;
    esac
fi

renderer_env=(
    "LD_PRELOAD=$OSMESA_LIBRARY"
    "LD_LIBRARY_PATH=$OSMESA_PREFIX/lib"
    "MUJOCO_GL=osmesa"
    "PYOPENGL_PLATFORM=osmesa"
    "LIBGL_ALWAYS_SOFTWARE=true"
    "GALLIUM_DRIVER=$GALLIUM_DRIVER_NAME"
    "LIBGL_DRIVERS_PATH=$DRIVER_PATH"
    "MAGICK_HOME=${PARC_MAGICK_HOME:-/usr}"
    "HOME=${PARC_EVAL_HOME:-$HOME}"
    "PYTHONPATH=$LOCAL_PYTHONPATH"
    "LIBERO_ROOT=$ROOT/LIBERO-plus"
    "NO_PROXY=127.0.0.1,localhost,policy,host.docker.internal"
    "no_proxy=127.0.0.1,localhost,policy,host.docker.internal"
)

renderer_smoke() {
    env "${renderer_env[@]}" "$EVAL_PYTHON" -m diagnostics.renderer_smoke "$@"
}

health_check() {
    env \
        -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        NO_PROXY=127.0.0.1,localhost,policy,host.docker.internal \
        no_proxy=127.0.0.1,localhost,policy,host.docker.internal \
        "$EVAL_PYTHON" - "$SERVER_URL" <<'PY'
import sys
import requests

url = sys.argv[1].rstrip("/") + "/health"
response = requests.get(url, timeout=10)
response.raise_for_status()
print(f"Policy health OK: {url} {response.status_code} {response.text}")
PY
}

rollout_smoke() {
    health_check
    env "${renderer_env[@]}" "$EVAL_PYTHON" -m diagnostics.run_rollouts \
        --server-url "$SERVER_URL" \
        --track track1 \
        --n-episodes 1 \
        --max-tasks 1 \
        --max-steps 10 \
        --seed 42 \
        --output "$OUTPUT" \
        --render-backend osmesa \
        "$@"
    env "${renderer_env[@]}" "$EVAL_PYTHON" -m diagnostics.all "$OUTPUT"
    echo "Diagnostics output: $OUTPUT"
}

case "$MODE" in
    renderer-smoke)
        renderer_smoke "$@"
        ;;
    rollout-smoke)
        rollout_smoke "$@"
        ;;
    full-smoke)
        renderer_smoke
        rollout_smoke "$@"
        ;;
    *)
        echo "Usage: $0 {renderer-smoke|rollout-smoke|full-smoke} [run_rollouts options]" >&2
        exit 2
        ;;
esac
