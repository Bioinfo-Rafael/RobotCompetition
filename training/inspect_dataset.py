from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from config_utils import ConfigError, get, load_yaml_config, print_json, resolve_project_path
from train_smolvla_lora import select_episodes


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def expected_schema(config: dict[str, Any]) -> dict[str, Any]:
    keys = get(config, "dataset.keys")
    expected = get(config, "dataset.expected")
    return {
        "repo_id": get(config, "dataset.repo_id"),
        "revision": get(config, "dataset.revision"),
        "keys": keys,
        "expected": expected,
        "action_chunk_shape": [get(config, "policy.action_chunk_length"), expected["action_shape"][0]],
        "note": "dry-run schema only; values and counts require remote dataset inspection",
    }


def inspect(config: dict[str, Any], sample_limit: int) -> dict[str, Any]:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("LeRobot v0.6.0 is required for dataset inspection") from exc

    episodes = select_episodes(config, None)
    chunk_length = get(config, "policy.action_chunk_length")
    fps = get(config, "dataset.fps")
    action_key = get(config, "dataset.keys.action")
    delta_timestamps = {action_key: [step / fps for step in range(chunk_length)]}
    dataset = LeRobotDataset(
        get(config, "dataset.repo_id"),
        revision=get(config, "dataset.revision"),
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        video_backend=get(config, "dataset.video_backend"),
    )

    total = len(dataset)
    scan_count = total if sample_limit == 0 else min(total, sample_limit)
    keys = get(config, "dataset.keys")
    required = [
        *keys["images"],
        keys["state"],
        keys["action"],
        keys["instruction"],
        keys["timestamp"],
        keys["episode_index"],
        keys["frame_index"],
    ]
    missing = {key: 0 for key in required}
    non_finite = {key: 0 for key in [keys["state"], keys["action"]]}
    image_details: dict[str, dict[str, Any]] = {}
    index_details: dict[str, dict[str, Any]] = {}
    first_shapes: dict[str, list[int]] = {}
    instruction_types: set[str] = set()
    action_values: list[np.ndarray] = []

    for index in range(scan_count):
        sample = dataset[index]
        for key in required:
            if key not in sample:
                missing[key] += 1
        for image_key in keys["images"]:
            if image_key not in sample:
                continue
            image = to_numpy(sample[image_key])
            details = image_details.setdefault(
                image_key,
                {
                    "shape": list(image.shape),
                    "dtype": str(image.dtype),
                    "min": math.inf,
                    "max": -math.inf,
                    "non_finite": 0,
                },
            )
            finite = np.isfinite(image)
            details["non_finite"] += int(np.size(image) - np.count_nonzero(finite))
            if finite.any():
                details["min"] = min(details["min"], float(np.min(image[finite])))
                details["max"] = max(details["max"], float(np.max(image[finite])))
        if keys["state"] in sample:
            state = to_numpy(sample[keys["state"]])
            first_shapes.setdefault(keys["state"], list(state.shape))
            non_finite[keys["state"]] += int(np.size(state) - np.count_nonzero(np.isfinite(state)))
        if action_key in sample:
            action = to_numpy(sample[action_key]).astype(np.float64, copy=False)
            first_shapes.setdefault(action_key, list(action.shape))
            non_finite[action_key] += int(np.size(action) - np.count_nonzero(np.isfinite(action)))
            action_values.append(action.reshape(-1, action.shape[-1]))
        if keys["instruction"] in sample:
            instruction_types.add(type(sample[keys["instruction"]]).__name__)
        for index_key in (keys["timestamp"], keys["episode_index"], keys["frame_index"]):
            if index_key not in sample:
                continue
            value = to_numpy(sample[index_key])
            details = index_details.setdefault(
                index_key,
                {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "min": math.inf,
                    "max": -math.inf,
                },
            )
            finite = np.isfinite(value)
            if finite.any():
                details["min"] = min(details["min"], float(np.min(value[finite])))
                details["max"] = max(details["max"], float(np.max(value[finite])))

    if action_values:
        actions = np.concatenate(action_values, axis=0)
        finite_by_dimension = [
            actions[:, index][np.isfinite(actions[:, index])] for index in range(actions.shape[1])
        ]

        def finite_stat(function: Any) -> list[float | None]:
            return [float(function(values)) if values.size else None for values in finite_by_dimension]

        action_stats = {
            "min": finite_stat(np.min),
            "max": finite_stat(np.max),
            "mean": finite_stat(np.mean),
            "std": finite_stat(np.std),
        }
    else:
        action_stats = None

    metadata = getattr(dataset, "meta", None)
    task_values: list[str] = []
    if metadata is not None and hasattr(metadata, "tasks"):
        tasks = metadata.tasks
        try:
            task_values = [str(value) for value in tasks.index.tolist()]
        except Exception:
            try:
                task_values = [str(value) for value in list(tasks)]
            except Exception:
                task_values = []

    for details in [*image_details.values(), *index_details.values()]:
        if details["min"] == math.inf:
            details["min"] = None
        if details["max"] == -math.inf:
            details["max"] = None

    return {
        "dataset": {
            "repo_id": get(config, "dataset.repo_id"),
            "revision": get(config, "dataset.revision"),
            "selected_episode_indices": episodes,
            "selected_episode_count": len(episodes),
            "selected_frame_count": total,
            "total_episode_count": int(metadata.total_episodes) if metadata is not None else None,
            "total_frame_count": int(metadata.total_frames) if metadata is not None else None,
            "scanned_frames": scan_count,
            "tasks": task_values,
        },
        "schema": {
            "images": image_details,
            "state": {"key": keys["state"], "shape": first_shapes.get(keys["state"])},
            "action": {"key": action_key, "shape": first_shapes.get(action_key)},
            "instruction": {"key": keys["instruction"], "types": sorted(instruction_types)},
            "timestamp": {"key": keys["timestamp"], **index_details.get(keys["timestamp"], {})},
            "episode_index": {
                "key": keys["episode_index"],
                **index_details.get(keys["episode_index"], {}),
            },
            "frame_index": {"key": keys["frame_index"], **index_details.get(keys["frame_index"], {})},
            "action_chunk_shape": first_shapes.get(action_key),
        },
        "action_statistics": action_stats,
        "missing_samples": missing,
        "non_finite_values": non_finite,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the pinned LeRobot dataset")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=0, help="0 scans all selected frames")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.sample_limit < 0:
        print("--sample-limit must be >= 0", file=sys.stderr)
        return 2
    try:
        config, _ = load_yaml_config(args.config)
        report = expected_schema(config) if args.dry_run else inspect(config, args.sample_limit)
    except (ConfigError, RuntimeError, ValueError) as exc:
        print(f"Dataset inspection failed: {exc}", file=sys.stderr)
        return 2

    print_json(report)
    if args.output:
        output = resolve_project_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report: {output}")
    if args.dry_run:
        print("DRY RUN OK: dataset metadata and frames were not downloaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
