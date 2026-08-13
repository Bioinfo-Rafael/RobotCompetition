#!/usr/bin/env python3
"""Build replan-only ZIP variants while preserving every other payload byte."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

EXPECTED_MODEL = "5baaa16441f379bdb7338d52bb6c51c773bc77778c69cf72219968c0af82134e"
VARIANTS = (("null", None), ("5", 5), ("10", 10), ("20", 20), ("50", 50))


def sha256_stream(handle) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def rewrite_replan(policy: bytes, value: int | None) -> bytes:
    text = policy.decode("utf-8")
    replacement = f"replan_interval: {'null' if value is None else value}"
    changed, count = re.subn(
        r"(?m)^(\s*)replan_interval:\s*[^#\r\n]+(\s*(?:#.*)?)$",
        lambda match: f"{match.group(1)}{replacement}{match.group(2)}",
        text,
        count=1,
    )
    if count != 1:
        raise ValueError("policy_config.yaml must contain exactly one replan_interval")
    return changed.encode("utf-8")


def locate(archive: zipfile.ZipFile, basename: str) -> str:
    matches = [name for name in archive.namelist() if name.rstrip("/").endswith(basename)]
    if len(matches) != 1:
        raise ValueError(f"expected one {basename}, found {matches}")
    return matches[0]


def build(source: Path, destination: Path, value: int | None) -> None:
    with zipfile.ZipFile(source) as baseline:
        policy_name = locate(baseline, "policy_config.yaml")
        model_name = locate(baseline, "model.safetensors")
        with baseline.open(model_name) as handle:
            source_model_sha = sha256_stream(handle)
        if source_model_sha != EXPECTED_MODEL:
            raise ValueError(f"baseline model SHA mismatch: {source_model_sha}")
        replacement = rewrite_replan(baseline.read(policy_name), value)
        with zipfile.ZipFile(destination, "w", allowZip64=True) as output:
            for info in baseline.infolist():
                with baseline.open(info) as handle:
                    payload = replacement if info.filename == policy_name else handle.read()
                output.writestr(info, payload)

    with zipfile.ZipFile(destination) as candidate:
        with candidate.open(model_name) as handle:
            candidate_model_sha = sha256_stream(handle)
        if candidate_model_sha != EXPECTED_MODEL:
            raise ValueError(f"candidate model SHA changed: {candidate_model_sha}")
        with zipfile.ZipFile(source) as baseline:
            for info in baseline.infolist():
                if info.filename != policy_name and baseline.read(info.filename) != candidate.read(info.filename):
                    raise ValueError(f"unexpected payload change: {info.filename}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_zip", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if not args.baseline_zip.is_file():
        parser.error(f"baseline ZIP not found: {args.baseline_zip}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, value in VARIANTS:
        destination = args.output_dir / f"replan_{label}.zip"
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        with tempfile.NamedTemporaryFile(dir=args.output_dir, suffix=".zip", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            build(args.baseline_zip, temporary, value)
            shutil.move(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        print(destination)


if __name__ == "__main__":
    main()
