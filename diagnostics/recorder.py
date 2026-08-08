from __future__ import annotations

import csv
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .trace_schema import SCHEMA_VERSION


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _array(values: list[Any], shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    if not values:
        return np.empty((0, *shape), dtype=dtype)
    return np.asarray(values, dtype=dtype).reshape((-1, *shape))


@dataclass
class EpisodeTrace:
    """In-memory trace. `privileged` is analysis-only and never policy input."""

    task: str
    instruction: str
    seed: int | None
    episode_id: int
    timestamp_s: list[float] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    joint_pos: list[np.ndarray] = field(default_factory=list)
    eef_pos: list[np.ndarray] = field(default_factory=list)
    eef_quat: list[np.ndarray] = field(default_factory=list)
    gripper_qpos: list[np.ndarray] = field(default_factory=list)
    front: list[np.ndarray] = field(default_factory=list)
    wrist: list[np.ndarray] = field(default_factory=list)
    front_adapter: list[np.ndarray] = field(default_factory=list)
    wrist_adapter: list[np.ndarray] = field(default_factory=list)
    latency_s: list[float] = field(default_factory=list)
    chunks: list[np.ndarray] = field(default_factory=list)
    chunk_steps: list[int] = field(default_factory=list)
    chunk_ids: list[int] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    privileged: dict[str, list[Any]] = field(default_factory=dict)

    def add_step(
        self, *, action: np.ndarray, observation: Mapping[str, Any], latency_s: float = float("nan"),
        timestamp_s: float | None = None, transformed_front: np.ndarray | None = None,
        transformed_wrist: np.ndarray | None = None, privileged: Mapping[str, Any] | None = None,
    ) -> None:
        """Append passive post-step state; `observation` is never mutated."""
        self.timestamp_s.append(float(time.monotonic() if timestamp_s is None else timestamp_s))
        self.actions.append(np.asarray(action, dtype=np.float32).reshape(7).copy())
        self.joint_pos.append(np.asarray(observation.get("robot0_joint_pos", np.zeros(7)), dtype=np.float32).reshape(7).copy())
        self.eef_pos.append(np.asarray(observation.get("robot0_eef_pos", np.zeros(3)), dtype=np.float32).reshape(3).copy())
        self.eef_quat.append(np.asarray(observation.get("robot0_eef_quat", [0, 0, 0, 1]), dtype=np.float32).reshape(4).copy())
        self.gripper_qpos.append(np.asarray(observation.get("robot0_gripper_qpos", np.zeros(2)), dtype=np.float32).reshape(2).copy())
        self.latency_s.append(float(latency_s))
        for key, target in (("agentview_image", self.front), ("robot0_eye_in_hand_image", self.wrist)):
            if key in observation:
                target.append(np.asarray(observation[key], dtype=np.uint8).copy())
        if transformed_front is not None:
            self.front_adapter.append(np.asarray(transformed_front, dtype=np.float32).copy())
        if transformed_wrist is not None:
            self.wrist_adapter.append(np.asarray(transformed_wrist, dtype=np.float32).copy())
        for key, value in (privileged or {}).items():
            self.privileged.setdefault(key, []).append(np.asarray(value).copy())

    def add_chunk(self, chunk: np.ndarray, *, step: int, chunk_id: int | None = None) -> None:
        value = np.asarray(chunk, dtype=np.float32)
        if value.ndim != 2 or value.shape[1] != 7:
            raise ValueError(f"action chunk must have shape [length,7], got {value.shape}")
        self.chunks.append(value.copy())
        self.chunk_steps.append(int(step))
        self.chunk_ids.append(len(self.chunks) - 1 if chunk_id is None else int(chunk_id))

    def event(self, kind: str, step: int, **details: Any) -> None:
        self.events.append({"type": kind, "step": int(step), **details})

    def arrays(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {
            "timestep": np.arange(len(self.actions), dtype=np.int64),
            "timestamp_s": np.asarray(self.timestamp_s, dtype=np.float64),
            "actions": _array(self.actions, (7,), np.float32),
            "joint_pos": _array(self.joint_pos, (7,), np.float32),
            "eef_pos": _array(self.eef_pos, (3,), np.float32),
            "eef_quat": _array(self.eef_quat, (4,), np.float32),
            "gripper_qpos": _array(self.gripper_qpos, (2,), np.float32),
            "latency_s": np.asarray(self.latency_s, dtype=np.float64),
            "chunk_step": np.asarray(self.chunk_steps, dtype=np.int64),
            "chunk_id": np.asarray(self.chunk_ids, dtype=np.int64),
        }
        if self.front: arrays["front"] = np.stack(self.front)
        if self.wrist: arrays["wrist"] = np.stack(self.wrist)
        if self.front_adapter: arrays["front_adapter"] = np.stack(self.front_adapter)
        if self.wrist_adapter: arrays["wrist_adapter"] = np.stack(self.wrist_adapter)
        if self.chunks and len({x.shape for x in self.chunks}) == 1: arrays["action_chunk"] = np.stack(self.chunks)
        for key, values in self.privileged.items():
            try:
                arrays[f"privileged__{key}"] = np.asarray(values)
            except ValueError:  # irregular state is retained as events/metadata instead
                pass
        return arrays

    def metadata(self, *, success: bool | None = None, collided: bool | None = None, **extra: Any) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "task": self.task, "instruction": self.instruction,
                "seed": self.seed, "episode_id": self.episode_id, "success": success,
                "collided": collided, "privileged_state": bool(self.privileged),
                "privileged_state_notice": "Privileged state is diagnostic-only and is never fed to the policy.", **extra}


class RunRecorder:
    """Writes one self-contained run directory. Existing output is never overwritten."""
    def __init__(self, output: str | Path, *, metadata: Mapping[str, Any] | None = None):
        self.root = Path(output)
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"diagnostic output is not empty: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.episodes: list[dict[str, Any]] = []
        run_meta = {"schema_version": SCHEMA_VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "platform": platform.platform(), "python": platform.python_version(), **dict(metadata or {})}
        (self.root / "run_metadata.json").write_text(json.dumps(run_meta, indent=2, default=_json_default) + "\n")

    def save_episode(self, trace: EpisodeTrace, *, success: bool | None, collided: bool | None, **extra: Any) -> Path:
        path = self.root / f"episode_{trace.episode_id:03d}"
        path.mkdir(parents=True, exist_ok=False)
        meta = trace.metadata(success=success, collided=collided, total_steps=len(trace.actions), **extra)
        (path / "metadata.json").write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
        np.savez_compressed(path / "trace.npz", **trace.arrays())
        with (path / "events.jsonl").open("w", encoding="utf-8") as handle:
            for event in trace.events:
                handle.write(json.dumps(event, default=_json_default) + "\n")
        self.episodes.append({"episode_id": trace.episode_id, "task": trace.task, "seed": trace.seed,
                              "success": success, "collided": collided, "steps": len(trace.actions),
                              "path": path.name, **extra})
        return path

    def close(self) -> None:
        keys = sorted({key for row in self.episodes for key in row})
        with (self.root / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader(); writer.writerows(self.episodes)


def load_episode(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    path = Path(path)
    try:
        meta = json.loads((path / "metadata.json").read_text())
        with np.load(path / "trace.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"corrupt diagnostic episode at {path}: {exc}") from exc
    events = []
    event_file = path / "events.jsonl"
    if event_file.exists():
        for line in event_file.read_text().splitlines():
            if line.strip(): events.append(json.loads(line))
    return meta, arrays, events
