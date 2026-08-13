#!/usr/bin/env bash
set -euo pipefail

search_root=/home/suzuki
expected_model=5baaa16441f379bdb7338d52bb6c51c773bc77778c69cf72219968c0af82134e
expected_zip=f3a3ba02af651783b8a221c10c6c2b8b0a4f7f1683135397e30c1307eeab6490

python3 - "$search_root" "$expected_model" "$expected_zip" <<'PY'
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import zipfile

root = Path(sys.argv[1])
expected_model = sys.argv[2]
expected_zip = sys.argv[3]


def sha256_stream(handle) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_stream(handle)


def walk_named(suffix: str):
    for directory, _, files in os.walk(root, followlinks=False):
        for name in files:
            if name == suffix or (suffix == ".zip" and name.lower().endswith(".zip")):
                yield Path(directory) / name


print("MODEL_MATCHES")
for path in walk_named("model.safetensors"):
    try:
        digest = sha256_file(path)
        if digest == expected_model:
            print(f"{digest}\t{path.stat().st_size}\t{path}")
    except (OSError, PermissionError) as exc:
        print(f"WARN\t{path}\t{exc}", file=sys.stderr)

print("ZIP_CANDIDATES")
for path in walk_named(".zip"):
    try:
        zip_digest = sha256_file(path)
        internal_matches = []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.rstrip("/").endswith("model.safetensors"):
                    with archive.open(name) as handle:
                        model_digest = sha256_stream(handle)
                    if model_digest == expected_model:
                        internal_matches.append(name)
        if zip_digest == expected_zip or internal_matches:
            print(
                f"{zip_digest}\t{path.stat().st_size}\t"
                f"{','.join(internal_matches) or '-'}\t{path}"
            )
    except (OSError, PermissionError, zipfile.BadZipFile) as exc:
        print(f"WARN\t{path}\t{exc}", file=sys.stderr)
PY
