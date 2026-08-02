from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any


REQUIRED_SOURCE_FILES = [
    "policy_server.py",
    "requirements.txt",
    "policy_config.yaml",
    "parc_policy/__init__.py",
]
EXCLUDED_NAMES = {
    ".DS_Store",
    ".git",
    ".gitkeep",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "checkpoints",
    "logs",
    "outputs",
    "training_state",
    "venv",
    ".venv",
}
EXCLUDED_SUFFIXES = {".log", ".pyc", ".pyo", ".tmp"}


class BuildError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_symlinks(root: Path) -> None:
    if root.is_symlink():
        raise BuildError(f"Symlink source is forbidden: {root}")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise BuildError(f"Symlink is forbidden: {path}")


def validate_source(source: Path) -> None:
    if not source.is_dir():
        raise BuildError(f"Submission source directory does not exist: {source}")
    reject_symlinks(source)
    missing = [name for name in REQUIRED_SOURCE_FILES if not (source / name).is_file()]
    if missing:
        raise BuildError(f"Submission source is missing: {', '.join(missing)}")


def should_exclude(relative: Path) -> bool:
    if any(part in EXCLUDED_NAMES for part in relative.parts):
        return True
    return relative.suffix.lower() in EXCLUDED_SUFFIXES


def copy_source(source: Path, destination: Path) -> None:
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not relative.parts or should_exclude(relative):
            continue
        # Model content is always supplied explicitly through --model-path.
        if relative.parts[0] == "model_weights":
            continue
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def configure_staging(staging: Path, *, mock: bool, model_relative: str | None) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise BuildError("PyYAML is required to build a submission") from exc
    config_path = staging / "policy_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["backend"] = "mock" if mock else "smolvla"
    if mock:
        config["model"]["path"] = None
        config["model"]["vlm_assets_path"] = None
    else:
        assert model_relative is not None
        config["model"]["path"] = model_relative
        config["model"]["vlm_assets_path"] = f"{model_relative}/vlm_assets"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def git_head(source: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build_manifest(staging: Path, source: Path, mock: bool) -> dict[str, Any]:
    model_root = staging / "model_weights"
    model_files = []
    if model_root.is_dir():
        for path in sorted(model_root.rglob("*")):
            if path.is_file():
                model_files.append(
                    {
                        "path": path.relative_to(staging).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
    aggregate = hashlib.sha256()
    for entry in model_files:
        aggregate.update(entry["path"].encode("utf-8"))
        aggregate.update(entry["sha256"].encode("ascii"))
    return {
        "schema_version": 1,
        "backend": "mock" if mock else "smolvla",
        "source_git_commit": git_head(source),
        "model": {
            "files": model_files,
            "total_bytes": sum(entry["bytes"] for entry in model_files),
            "aggregate_sha256": aggregate.hexdigest() if model_files else None,
        },
    }


def validate_staging(staging: Path, mock: bool) -> None:
    reject_symlinks(staging)
    missing = [name for name in REQUIRED_SOURCE_FILES if not (staging / name).is_file()]
    if missing:
        raise BuildError(f"Staging is missing: {', '.join(missing)}")
    model_files = [path for path in (staging / "model_weights").rglob("*") if path.is_file()]
    if mock and model_files:
        raise BuildError("Mock submission must not contain model weights")
    if not mock and not model_files:
        raise BuildError("Real submission contains no model files")


def write_zip(staging: Path, output: Path) -> None:
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(staging).as_posix())
    with zipfile.ZipFile(output, "r") as archive:
        names = archive.namelist()
        if "policy_server.py" not in names or "requirements.txt" not in names:
            raise BuildError("ZIP root structure is invalid")
        for info in archive.infolist():
            if info.filename.startswith("/") or ".." in Path(info.filename).parts:
                raise BuildError(f"Unsafe ZIP entry: {info.filename}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a safe PARC SmolVLA submission ZIP")
    parser.add_argument("--source", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Build a deterministic mock submission")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else None
    try:
        validate_source(source)
        model = Path(args.model_path).expanduser().resolve() if args.model_path else None
        if not args.mock and not args.dry_run:
            if model is None or not model.is_dir():
                raise BuildError("--model-path must be an exported model directory")
            reject_symlinks(model)
        plan = {
            "source": str(source),
            "model_path": str(model) if model else None,
            "output": str(output) if output else None,
            "backend": "mock" if args.mock else "smolvla",
            "excluded_names": sorted(EXCLUDED_NAMES),
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        if args.dry_run:
            print("DRY RUN OK: source validated; no files were copied and no ZIP was written.")
            return 0
        if output is None:
            raise BuildError("--output is required unless --dry-run is used")
        if output.exists() and not args.force:
            raise BuildError(f"Output already exists (use --force to replace it): {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="parc-submission-") as temporary:
            staging = Path(temporary) / "staging"
            staging.mkdir()
            copy_source(source, staging)
            model_relative = None
            if not args.mock:
                assert model is not None
                model_destination = staging / "model_weights" / "exported_model"
                shutil.copytree(model, model_destination, symlinks=False)
                model_relative = "model_weights/exported_model"
            else:
                (staging / "model_weights").mkdir(parents=True, exist_ok=True)
            configure_staging(staging, mock=args.mock, model_relative=model_relative)
            manifest = build_manifest(staging, source, args.mock)
            (staging / "build_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            validate_staging(staging, args.mock)
            temporary_output = Path(temporary) / "submission.zip"
            write_zip(staging, temporary_output)
            if output.exists():
                output.unlink()
            shutil.move(str(temporary_output), output)

        print(f"Built: {output}")
        print(f"ZIP bytes: {output.stat().st_size}")
        print(f"Model aggregate SHA256: {manifest['model']['aggregate_sha256']}")
        return 0
    except (BuildError, OSError, ValueError) as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
