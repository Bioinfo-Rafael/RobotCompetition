#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 /absolute/path/model.safetensors /absolute/path/submission.zip" >&2
  exit 2
fi

python3 - "$1" "$2" <<'PY'
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import zipfile

EXPECTED_MODEL = "5baaa16441f379bdb7338d52bb6c51c773bc77778c69cf72219968c0af82134e"
EXPECTED_ZIP = "f3a3ba02af651783b8a221c10c6c2b8b0a4f7f1683135397e30c1307eeab6490"
model_path, zip_path = map(Path, sys.argv[1:])


def sha256_stream(handle) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_stream(handle)


model_sha = sha256_file(model_path)
zip_sha = sha256_file(zip_path)
with zipfile.ZipFile(zip_path) as archive:
    policies = [name for name in archive.namelist() if name.rstrip("/").endswith("policy_config.yaml")]
    models = [name for name in archive.namelist() if name.rstrip("/").endswith("model.safetensors")]
    if len(policies) != 1 or len(models) != 1:
        raise SystemExit(f"expected one policy and model in ZIP; got policies={policies}, models={models}")
    policy = archive.read(policies[0]).decode("utf-8")
    with archive.open(models[0]) as handle:
        internal_model_sha = sha256_stream(handle)
    model_size = archive.getinfo(models[0]).file_size

match = re.search(r"(?m)^\s*replan_interval:\s*([^#\s]+)", policy)
print(f"model_path: {model_path}")
print(f"model_sha256: {model_sha}")
print(f"model_size: {model_path.stat().st_size}")
print(f"zip_path: {zip_path}")
print(f"zip_sha256: {zip_sha}")
print(f"zip_internal_model_sha256: {internal_model_sha}")
print(f"zip_internal_model_size: {model_size}")
print(f"replan_interval: {match.group(1) if match else 'MISSING'}")
print("policy_config:")
print(policy, end="" if policy.endswith("\n") else "\n")

if model_sha != EXPECTED_MODEL or internal_model_sha != EXPECTED_MODEL:
    raise SystemExit("FAIL: model SHA does not match known-good baseline")
if zip_sha != EXPECTED_ZIP:
    raise SystemExit("FAIL: ZIP SHA does not match known-good baseline")
print("verification: PASS")
PY
