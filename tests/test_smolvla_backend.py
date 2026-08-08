from __future__ import annotations

import json
from pathlib import Path

from submissions.smolvla_baseline.parc_policy.smolvla_backend import _load_pretrained_config


class RecordingConfig:
    loaded: dict | None = None

    @classmethod
    def from_pretrained(cls, path: str | Path, **_kwargs):
        cls.loaded = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        return cls.loaded


def test_v044_config_migration_removes_only_revision(tmp_path: Path) -> None:
    original = {
        "type": "smolvla",
        "pretrained_revision": "source-revision",
        "chunk_size": 50,
        "n_action_steps": 50,
    }
    (tmp_path / "config.json").write_text(json.dumps(original), encoding="utf-8")

    migrated = _load_pretrained_config(
        RecordingConfig,
        tmp_path,
        lerobot_version="0.4.4",
        revision=None,
        local_files_only=True,
    )

    assert migrated == {"type": "smolvla", "chunk_size": 50, "n_action_steps": 50}
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == original
