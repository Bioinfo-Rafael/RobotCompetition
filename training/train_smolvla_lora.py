from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from config_utils import (
    ConfigError,
    choose_evenly_spaced,
    compatibility_report,
    get,
    load_yaml_config,
    normalize_task_name,
    pretty_command,
    print_json,
    resolve_project_path,
    task_name_from_cell,
)


def select_episodes(config: dict[str, Any], max_episodes: int | None) -> list[int]:
    try:
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    except ImportError as exc:
        raise RuntimeError("LeRobot v0.6.0 is required to inspect dataset metadata") from exc

    metadata = LeRobotDatasetMetadata(
        get(config, "dataset.repo_id"),
        revision=get(config, "dataset.revision"),
    )
    by_task: dict[str, list[int]] = defaultdict(list)
    for episode_index, task_cell in enumerate(metadata.episodes["tasks"]):
        by_task[task_name_from_cell(task_cell)].append(int(episode_index))
    normalized = {normalize_task_name(name): name for name in by_task}

    selected: list[int] = []
    count = get(config, "dataset.episodes_per_task")
    for requested in get(config, "dataset.tasks"):
        actual = normalized.get(normalize_task_name(requested))
        if actual is None:
            raise RuntimeError(f"Dataset task not found: {requested}")
        selected.extend(choose_evenly_spaced(by_task[actual], count))
    selected.sort()
    if max_episodes is not None:
        selected = selected[:max_episodes]
    if not selected:
        raise RuntimeError("Episode selection produced no episodes")
    return selected


def resolve_base_model(config: dict[str, Any]) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface-hub is required to download the pinned base model") from exc

    return Path(
        snapshot_download(
            repo_id=get(config, "model.repo_id"),
            revision=get(config, "model.revision"),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "train_config.json",
                "policy_preprocessor.json",
                "policy_preprocessor*.safetensors",
                "policy_postprocessor.json",
                "policy_postprocessor*.safetensors",
            ],
            ignore_patterns=["README.md", "eval/**"],
        )
    )


def build_command(
    config: dict[str, Any],
    model_path: str,
    episodes: str,
    *,
    steps: int,
    batch_size: int,
    save_frequency: int,
    output_dir: Path | None = None,
) -> list[str]:
    training = get(config, "training")
    optimizer = get(config, "training.optimizer")
    scheduler = get(config, "training.scheduler")
    lora = get(config, "training.lora")
    output_dir = output_dir or resolve_project_path(get(config, "output.training_dir"))
    return [
        "lerobot-train",
        f"--policy.path={model_path}",
        f"--policy.vlm_model_name={get(config, 'model.vlm_repo_id')}",
        "--policy.push_to_hub=false",
        "--policy.repo_id=null",
        "--policy.input_features=null",
        "--policy.output_features=null",
        f"--policy.empty_cameras={get(config, 'policy.empty_cameras')}",
        f"--policy.freeze_vision_encoder={str(training['freeze_vision_encoder']).lower()}",
        f"--policy.train_expert_only={str(training['train_expert_only']).lower()}",
        f"--policy.optimizer_lr={optimizer['learning_rate']}",
        f"--policy.scheduler_decay_lr={scheduler['final_learning_rate']}",
        f"--policy.scheduler_warmup_steps={scheduler['warmup_steps']}",
        f"--policy.scheduler_decay_steps={steps}",
        f"--dataset.repo_id={get(config, 'dataset.repo_id')}",
        f"--dataset.revision={get(config, 'dataset.revision')}",
        f"--dataset.episodes={episodes}",
        f"--dataset.use_imagenet_stats={str(get(config, 'dataset.use_imagenet_stats')).lower()}",
        f"--dataset.video_backend={get(config, 'dataset.video_backend')}",
        f"--output_dir={output_dir}",
        "--job_name=smolvla_libero_plus_spatial_lora",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--num_workers={training['num_workers']}",
        "--persistent_workers=false",
        "--env_eval_freq=0",
        "--eval_steps=0",
        f"--seed={training['seed']}",
        "--save_checkpoint=true",
        f"--save_freq={save_frequency}",
        "--save_checkpoint_to_hub=false",
        f"--log_freq={training['log_frequency']}",
        "--wandb.enable=false",
        f"--peft.method_type={lora['method']}",
        f"--peft.r={lora['rank']}",
        f"--peft.lora_alpha={lora['alpha']}",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the distributed SmolVLA LoRA notebook")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print without network access")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir", help="Override output.training_dir (useful for smoke runs)")
    parser.add_argument("--save-frequency", type=int, help="Checkpoint frequency; default preserves the notebook")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config, config_path = load_yaml_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    steps = args.max_steps if args.max_steps is not None else get(config, "training.steps")
    batch_size = args.batch_size if args.batch_size is not None else get(config, "training.batch_size")
    save_frequency = (
        args.save_frequency
        if args.save_frequency is not None
        else min(get(config, "training.save_frequency"), steps)
    )
    output_dir = resolve_project_path(args.output_dir or get(config, "output.training_dir"))
    if (
        steps <= 0
        or batch_size <= 0
        or save_frequency <= 0
        or (args.max_episodes is not None and args.max_episodes <= 0)
    ):
        print("Override values must be positive", file=sys.stderr)
        return 2

    report = compatibility_report(config)
    placeholder_command = build_command(
        config,
        "<PINNED_BASE_MODEL_SNAPSHOT>",
        "<EPISODE_INDICES_FROM_METADATA>",
        steps=steps,
        batch_size=batch_size,
        save_frequency=save_frequency,
        output_dir=output_dir,
    )
    summary = {
        "mode": "dry-run" if args.dry_run else "train",
        "config": str(config_path),
        "model": {"repo_id": get(config, "model.repo_id"), "revision": get(config, "model.revision")},
        "dataset": {
            "repo_id": get(config, "dataset.repo_id"),
            "revision": get(config, "dataset.revision"),
            "tasks": len(get(config, "dataset.tasks")),
            "episodes_per_task": get(config, "dataset.episodes_per_task"),
            "max_episodes_override": args.max_episodes,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "gradient_accumulation_steps": 1,
            "save_frequency": save_frequency,
            "mixed_precision": get(config, "training.mixed_precision"),
            "action_chunk_length": get(config, "policy.action_chunk_length"),
            "output_dir": str(output_dir),
        },
        "planned_outputs": {
            "checkpoint": str(output_dir / "checkpoints" / f"{steps:06d}" / "pretrained_model"),
            "training_state": str(output_dir / "checkpoints" / f"{steps:06d}" / "training_state"),
            "merged_model": str(resolve_project_path(get(config, "output.merged_model_dir"))),
        },
        "compatibility": report,
        "planned_command": pretty_command(placeholder_command),
    }
    print_json(summary)
    if args.dry_run:
        print("DRY RUN OK: no model or dataset was downloaded.")
        return 0

    if not report["python_compatible"]:
        print(f"Python {report['python']} does not satisfy {report['python_requirement']}", file=sys.stderr)
        return 2
    if not report["lerobot_compatible"]:
        print(
            f"LeRobot {report['lerobot']!r} does not match required {report['lerobot_expected']}",
            file=sys.stderr,
        )
        return 2
    if not report["cuda_available"]:
        print("CUDA is required for non-dry-run training", file=sys.stderr)
        return 2

    episodes = select_episodes(config, args.max_episodes)
    model_path = resolve_base_model(config)
    command = build_command(
        config,
        str(model_path),
        "[" + ",".join(str(value) for value in episodes) + "]",
        steps=steps,
        batch_size=batch_size,
        save_frequency=save_frequency,
        output_dir=output_dir,
    )
    if output_dir.exists():
        print(f"Refusing to use existing output directory: {output_dir}", file=sys.stderr)
        return 2
    env = os.environ.copy()
    try:
        import torch

        env["ACCELERATE_MIXED_PRECISION"] = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    except Exception:
        env["ACCELERATE_MIXED_PRECISION"] = "fp16"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # Avoid a stale user-level `lerobot-train` entrypoint selecting another
    # Python environment (and therefore another torch/CUDA installation).
    command = [sys.executable, "-m", "lerobot.scripts.lerobot_train", *command[1:]]
    print(pretty_command(command), flush=True)
    subprocess.run(command, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
