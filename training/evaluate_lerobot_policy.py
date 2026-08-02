from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from config_utils import ConfigError, get, load_yaml_config, pretty_command, resolve_project_path


def build_command(config: dict, model_path: Path, output_dir: Path, episodes: int) -> list[str]:
    evaluation = get(config, "evaluation")
    return [
        "lerobot-eval",
        f"--policy.path={model_path}",
        "--policy.device=cuda",
        "--policy.use_amp=false",
        "--env.type=libero",
        "--env.is_libero_plus=true",
        f"--env.task={evaluation['task']}",
        "--env.task_ids=" + json.dumps(evaluation["task_ids"], separators=(",", ":")),
        "--env.camera_name_mapping=" + json.dumps(evaluation["camera_name_mapping"], separators=(",", ":")),
        f"--env.observation_height={evaluation['image_size']}",
        f"--env.observation_width={evaluation['image_size']}",
        "--env.control_mode=relative",
        "--env.max_parallel_tasks=1",
        "--eval.batch_size=1",
        f"--eval.n_episodes={episodes}",
        "--eval.use_async_envs=false",
        "--eval.recording=false",
        f"--seed={evaluation['seed']}",
        f"--output_dir={output_dir}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the notebook-equivalent LeRobot LIBERO evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--output")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config, _ = load_yaml_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    model_path = resolve_project_path(args.model_path or get(config, "output.merged_model_dir"))
    output_dir = resolve_project_path(args.output or get(config, "output.evaluation_dir"))
    episodes = args.episodes if args.episodes is not None else get(config, "evaluation.episodes_per_task")
    if episodes <= 0:
        print("--episodes must be positive", file=sys.stderr)
        return 2
    command = build_command(config, model_path, output_dir, episodes)
    print(pretty_command(command))
    if args.dry_run:
        print("DRY RUN OK: no policy was loaded and no environment was started.")
        return 0
    if not model_path.is_dir():
        print(f"Model directory does not exist: {model_path}", file=sys.stderr)
        return 2
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    subprocess.run(command, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
