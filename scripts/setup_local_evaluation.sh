#!/usr/bin/env bash
# Isolated native-Linux evaluator setup. macOS uses Dockerfile.evaluation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3.10}"
EVAL_ROOT="${PARC_EVAL_ROOT:-$ROOT/.parc-eval}"
OSMESA_PREFIX="${PARC_OSMESA_PREFIX:-$EVAL_ROOT/osmesa}"

if [ "$(uname -s)" != "Linux" ]; then
    echo "Native evaluation setup is Linux-only." >&2
    echo "On macOS run: make diagnostics-local-smoke" >&2
    exit 2
fi

mkdir -p "$EVAL_ROOT/home"
PARC_EVAL_VENV="$EVAL_ROOT/venv" \
PARC_EVAL_HOME="$EVAL_ROOT/home" \
PARC_ENV_FILE="$EVAL_ROOT/env.sh" \
PYTHON="$PYTHON_BIN" \
bash "$ROOT/setup.sh"

if [ ! -f "$OSMESA_PREFIX/lib/libOSMesa.so" ]; then
    "$ROOT/scripts/build_modern_osmesa.sh" "$OSMESA_PREFIX"
fi

cat <<EOF
Evaluation setup complete.
  Python: $EVAL_ROOT/venv/bin/python
  OSMesa: $OSMESA_PREFIX/lib/libOSMesa.so

Run:
  PARC_OSMESA_PREFIX="$OSMESA_PREFIX" scripts/run_local_diagnostics.sh renderer-smoke
EOF
