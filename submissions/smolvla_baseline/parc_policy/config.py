from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PolicyConfigError(ValueError):
    """Raised when policy_config.yaml is invalid."""


@dataclass(frozen=True)
class PolicyConfig:
    config_path: Path
    backend: str
    model_path: Path | None
    model_id: str | None
    model_revision: str | None
    model_format: str
    device: str
    dtype: str
    offline: bool
    allow_hub_download: bool
    allow_legacy_lerobot: bool
    expected_lerobot_versions: tuple[str, ...]
    vlm_assets_path: Path | None
    chunk_length: int
    replan_interval: int | None
    source_image_shape: tuple[int, int, int]
    target_image_size: tuple[int, int]
    flip_images_180: bool
    front_model_key: str
    wrist_model_key: str
    state_model_key: str
    state_layout: str
    expected_state_dim: int
    state_layout_verified: bool

    def validate(self) -> None:
        if self.backend not in {"mock", "smolvla"}:
            raise PolicyConfigError("backend must be 'mock' or 'smolvla'")
        if self.model_format not in {"merged", "lora"}:
            raise PolicyConfigError("model.format must be 'merged' or 'lora'")
        if self.dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise PolicyConfigError("runtime.dtype must be auto, float32, float16, or bfloat16")
        if self.chunk_length <= 0:
            raise PolicyConfigError("action_queue.chunk_length must be positive")
        if self.replan_interval is not None and not 1 <= self.replan_interval <= self.chunk_length:
            raise PolicyConfigError("replan_interval must be between 1 and chunk_length")
        if self.source_image_shape != (128, 128, 3):
            raise PolicyConfigError("competition source image shape must be [128, 128, 3]")
        if min(self.target_image_size) <= 0:
            raise PolicyConfigError("target image size must be positive")
        if self.state_layout != "lerobot_v060_libero":
            raise PolicyConfigError("Only the source-backed lerobot_v060_libero state layout is implemented")
        if self.expected_state_dim != 8:
            raise PolicyConfigError("LeRobot v0.6.0 LIBERO state must have 8 elements")
        if self.backend == "smolvla" and self.model_format == "lora":
            raise PolicyConfigError(
                "Unmerged LoRA inference is intentionally unsupported in the submission; run training/export_model.py"
            )
        if self.backend == "smolvla" and not self.model_path and not self.model_id:
            raise PolicyConfigError("SmolVLA backend needs model.path or model.huggingface_id")
        if self.backend == "smolvla" and self.offline and not self.model_path:
            raise PolicyConfigError("Offline submission requires a local model.path")
        if self.backend == "smolvla" and not self.state_layout_verified:
            raise PolicyConfigError(
                "state_layout_verified is false; inspect the exported checkpoint and dataset on the remote host first"
            )


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PolicyConfigError(f"{name} must be a mapping")
    return value


def _tuple_of_ints(value: Any, length: int, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != length or not all(type(item) is int for item in value):
        raise PolicyConfigError(f"{name} must contain exactly {length} integers")
    return tuple(value)


def _resolve_optional(base: Path, value: Any) -> Path | None:
    if value in {None, ""}:
        return None
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_policy_config(
    path: str | Path,
    *,
    backend_override: str | None = None,
) -> PolicyConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise PolicyConfigError(f"Policy config does not exist: {config_path}")
    try:
        import yaml
    except ImportError as exc:
        raise PolicyConfigError("PyYAML is required to load policy_config.yaml") from exc
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _mapping(raw, "config root")
    model = _mapping(root.get("model"), "model")
    runtime = _mapping(root.get("runtime"), "runtime")
    queue = _mapping(root.get("action_queue"), "action_queue")
    adapter = _mapping(root.get("observation_adapter"), "observation_adapter")
    views = _mapping(adapter.get("view_mapping"), "observation_adapter.view_mapping")

    env_backend = os.environ.get("PARC_POLICY_BACKEND")
    backend = backend_override or env_backend or root.get("backend")
    base = config_path.parent
    replan = queue.get("replan_interval")
    expected_versions = runtime.get("expected_lerobot_versions", ["0.6.0", "0.4.4"])
    if not isinstance(expected_versions, list) or not all(isinstance(item, str) for item in expected_versions):
        raise PolicyConfigError("runtime.expected_lerobot_versions must be a list of strings")

    config = PolicyConfig(
        config_path=config_path,
        backend=str(backend),
        model_path=_resolve_optional(base, model.get("path")),
        model_id=str(model["huggingface_id"]) if model.get("huggingface_id") else None,
        model_revision=str(model["revision"]) if model.get("revision") else None,
        model_format=str(model.get("format", "merged")),
        device=str(runtime.get("device", "cuda")),
        dtype=str(runtime.get("dtype", "auto")),
        offline=bool(runtime.get("offline", True)),
        allow_hub_download=bool(runtime.get("allow_hub_download", False)),
        allow_legacy_lerobot=bool(runtime.get("allow_legacy_lerobot", False)),
        expected_lerobot_versions=tuple(expected_versions),
        vlm_assets_path=_resolve_optional(base, model.get("vlm_assets_path")),
        chunk_length=int(queue.get("chunk_length", 50)),
        replan_interval=int(replan) if replan is not None else None,
        source_image_shape=_tuple_of_ints(adapter.get("source_image_shape"), 3, "source_image_shape"),
        target_image_size=_tuple_of_ints(adapter.get("target_image_size"), 2, "target_image_size"),
        flip_images_180=bool(adapter.get("flip_images_180", True)),
        front_model_key=str(views.get("agentview_image")),
        wrist_model_key=str(views.get("robot0_eye_in_hand_image")),
        state_model_key=str(adapter.get("state_model_key", "observation.state")),
        state_layout=str(adapter.get("state_layout")),
        expected_state_dim=int(adapter.get("expected_state_dim", 8)),
        state_layout_verified=bool(adapter.get("state_layout_verified", False)),
    )
    config.validate()
    return config
