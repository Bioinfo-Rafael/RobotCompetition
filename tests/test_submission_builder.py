from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_submission.py"
SOURCE = ROOT / "submissions" / "smolvla_baseline"


def run_builder(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BUILDER), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_dry_run_does_not_create_zip(tmp_path: Path) -> None:
    output = tmp_path / "submission.zip"
    result = run_builder("--source", str(SOURCE), "--output", str(output), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "DRY RUN OK" in result.stdout
    assert not output.exists()


def test_builds_mock_zip_with_root_layout_and_manifest(tmp_path: Path) -> None:
    output = tmp_path / "submission.zip"
    result = run_builder("--source", str(SOURCE), "--mock", "--output", str(output))
    assert result.returncode == 0, result.stderr
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert {"policy_server.py", "requirements.txt", "policy_config.yaml", "build_manifest.json"} <= names
        assert "parc_policy/action_queue.py" in names
        assert not any(name.startswith("model_weights/") and not name.endswith("/") for name in names)
        manifest = json.loads(archive.read("build_manifest.json"))
        assert manifest["backend"] == "mock"
        assert manifest["model"]["files"] == []
        config_text = archive.read("policy_config.yaml").decode("utf-8")
        assert "backend: mock" in config_text


def test_rejects_symlink(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for relative in ["policy_server.py", "requirements.txt", "policy_config.yaml"]:
        (source / relative).write_text("# test\n", encoding="utf-8")
    package = source / "parc_policy"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (source / "linked").symlink_to(source / "policy_server.py")
    result = run_builder("--source", str(source), "--dry-run")
    assert result.returncode == 2
    assert "Symlink" in result.stderr
