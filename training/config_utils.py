from __future__ import annotations

import importlib.metadata
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when the baseline configuration is incomplete or inconsistent."""


def load_yaml_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"Config file does not exist: {config_path}")
    try:
        import yaml
    except ImportError as exc:
        raise ConfigError("PyYAML is required: python -m pip install PyYAML") from exc

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError("Config root must be a YAML mapping")
    validate_config(raw)
    return raw, config_path


def get(config: dict[str, Any], dotted_key: str) -> Any:
    value: Any = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ConfigError(f"Missing required config field: {dotted_key}")
        value = value[part]
    return value


def validate_config(config: dict[str, Any]) -> None:
    required = [
        "schema_version",
        "runtime.python",
        "runtime.lerobot_version",
        "model.repo_id",
        "model.revision",
        "model.vlm_repo_id",
        "model.vlm_revision",
        "dataset.repo_id",
        "dataset.revision",
        "dataset.video_backend",
        "dataset.use_imagenet_stats",
        "dataset.tasks",
        "dataset.episodes_per_task",
        "dataset.selection",
        "dataset.keys.images",
        "dataset.keys.state",
        "dataset.keys.action",
        "dataset.keys.instruction",
        "dataset.expected",
        "training.steps",
        "training.batch_size",
        "training.gradient_accumulation_steps",
        "training.num_workers",
        "training.seed",
        "training.log_frequency",
        "training.save_frequency",
        "training.freeze_vision_encoder",
        "training.train_expert_only",
        "training.mixed_precision",
        "training.optimizer",
        "training.optimizer.learning_rate",
        "training.scheduler",
        "training.scheduler.final_learning_rate",
        "training.lora",
        "training.lora.rank",
        "training.lora.alpha",
        "policy.action_chunk_length",
        "policy.observation_steps",
        "policy.empty_cameras",
        "output.training_dir",
        "output.merged_model_dir",
        "output.dataset_report",
        "output.evaluation_dir",
        "evaluation",
    ]
    for key in required:
        get(config, key)

    if config["schema_version"] != 1:
        raise ConfigError("Only schema_version=1 is supported")
    tasks = get(config, "dataset.tasks")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(v, str) and v.strip() for v in tasks):
        raise ConfigError("dataset.tasks must be a non-empty list of strings")
    images = get(config, "dataset.keys.images")
    if not isinstance(images, list) or len(images) != 2:
        raise ConfigError("dataset.keys.images must contain the front and wrist keys")

    positive_ints = [
        "dataset.episodes_per_task",
        "training.steps",
        "training.batch_size",
        "training.gradient_accumulation_steps",
        "training.save_frequency",
        "policy.action_chunk_length",
        "policy.observation_steps",
    ]
    for key in positive_ints:
        value = get(config, key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"{key} must be a positive integer")
    if get(config, "training.gradient_accumulation_steps") != 1:
        raise ConfigError("LeRobot v0.6.0 notebook does not implement gradient accumulation; use 1")
    if get(config, "dataset.selection") != "evenly_spaced":
        raise ConfigError("Only the notebook's evenly_spaced episode selection is supported")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root() / path).resolve()


def normalize_task_name(value: str) -> str:
    value = value.lower().replace("_", " ")
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def task_name_from_cell(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        if len(value) > 0:
            return str(value[0])
    except TypeError:
        pass
    return str(value)


def choose_evenly_spaced(indices: list[int], count: int) -> list[int]:
    if count <= 0:
        raise ConfigError("Episode count must be positive")
    if len(indices) < count:
        raise ConfigError(f"Need {count} episodes, but only {len(indices)} are available")
    if count == 1:
        return [indices[0]]
    positions = [round(i * (len(indices) - 1) / (count - 1)) for i in range(count)]
    return [indices[position] for position in positions]


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def compatibility_report(config: dict[str, Any]) -> dict[str, Any]:
    torch_version = package_version("torch")
    lerobot_version = package_version("lerobot")
    cuda_available = False
    cuda_version = None
    bf16_supported = False
    if torch_version:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            cuda_version = torch.version.cuda
            bf16_supported = bool(cuda_available and torch.cuda.is_bf16_supported())
        except Exception:
            pass

    expected_lerobot = str(get(config, "runtime.lerobot_version"))
    python_compatible = (3, 12) <= sys.version_info[:2] < (3, 14)
    return {
        "python": sys.version.split()[0],
        "python_requirement": get(config, "runtime.python"),
        "python_compatible": python_compatible,
        "torch": torch_version,
        "cuda_available": cuda_available,
        "cuda_runtime": cuda_version,
        "bf16_supported": bf16_supported,
        "lerobot": lerobot_version,
        "lerobot_expected": expected_lerobot,
        "lerobot_compatible": lerobot_version == expected_lerobot,
    }


def pretty_command(command: list[str]) -> str:
    return shlex.join(command)


def print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
