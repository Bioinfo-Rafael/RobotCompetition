#!/usr/bin/env python3
"""Inventory the pinned LeRobot libero_plus cache without mutating it."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REVISION = "f3f49f426d75030177b18778374005bc12ccd588"
CACHE = Path(os.environ.get(
    "LEROBOT_DATASET_CACHE",
    Path.home() / ".cache/huggingface/hub/datasets--lerobot--libero_plus/snapshots" / REVISION,
))
FINAL = Path(os.environ.get("PARC_FINAL_ROOT", "/home/suzuki/PARC2026_FINAL"))
OUTPUTS = FINAL / "data_explore/outputs"
FIGURES = FINAL / "data_explore/figures"


def load_episodes() -> pd.DataFrame:
    files = sorted((CACHE / "meta/episodes").glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"cached episode metadata missing under {CACHE}")
    return pd.concat([pq.read_table(path).to_pandas() for path in files], ignore_index=True)


def task_name(value) -> str:
    if isinstance(value, (list, tuple, np.ndarray)) and len(value):
        return str(value[0])
    return str(value)


def add_task(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["task"] = df["tasks"].map(task_name)
    return df


def raw_data_files() -> list[Path]:
    return sorted((CACHE / "data").glob("**/*.parquet"))


def video_files() -> list[Path]:
    return sorted((CACHE / "videos").glob("**/*")) if (CACHE / "videos").exists() else []


def combine_stats(df: pd.DataFrame, prefix: str) -> dict[str, list[float] | int]:
    counts = np.stack(df[f"stats/{prefix}/count"].map(lambda x: np.asarray(x, dtype=float)))
    means = np.stack(df[f"stats/{prefix}/mean"].map(lambda x: np.asarray(x, dtype=float)))
    stds = np.stack(df[f"stats/{prefix}/std"].map(lambda x: np.asarray(x, dtype=float)))
    mins = np.stack(df[f"stats/{prefix}/min"].map(lambda x: np.asarray(x, dtype=float)))
    maxs = np.stack(df[f"stats/{prefix}/max"].map(lambda x: np.asarray(x, dtype=float)))
    if counts.shape[1] == 1 and means.shape[1] != 1:
        counts = np.repeat(counts, means.shape[1], axis=1)
    total = counts.sum(axis=0)
    mean = (counts * means).sum(axis=0) / total
    variance = (counts * (stds**2 + means**2)).sum(axis=0) / total - mean**2
    return {
        "count": int(total.max()),
        "min": mins.min(axis=0).tolist(),
        "max": maxs.max(axis=0).tolist(),
        "mean": mean.tolist(),
        "std": np.sqrt(np.maximum(variance, 0)).tolist(),
    }


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    df = add_task(load_episodes())
    fps = 20.0
    episodes = df[["episode_index", "task", "length", "dataset_from_index", "dataset_to_index"]].copy()
    episodes["duration_seconds"] = episodes["length"] / fps
    episodes["fps"] = fps
    episodes.to_csv(OUTPUTS / "episodes.csv", index=False)
    tasks = df.groupby("task", sort=True).agg(
        episode_count=("episode_index", "count"), frame_count=("length", "sum"),
        min_frames=("length", "min"), median_frames=("length", "median"), max_frames=("length", "max"),
    ).reset_index()
    tasks.to_csv(OUTPUTS / "tasks.csv", index=False)
    raw, videos = raw_data_files(), video_files()
    inventory = {
        "dataset": "lerobot/libero_plus", "revision": REVISION, "cache_path": str(CACHE),
        "task_count": int(tasks.shape[0]), "episode_count": int(df.shape[0]), "frame_count": int(df.length.sum()),
        "fps": fps, "image_keys": ["observation.images.front", "observation.images.wrist"],
        "image_shapes_expected": [[3, 128, 128], [3, 128, 128]], "state_shape": [8], "action_shape": [7],
        "episode_metadata_available": True, "raw_frame_parquet_available": bool(raw),
        "video_files_available": bool(videos), "missing_values": int(df[["episode_index", "length"]].isna().sum().sum()),
        "nan_inf_raw_frames": "not measurable: raw frame parquet is not cached" if not raw else "run raw scan",
    }
    write_json(OUTPUTS / "dataset_inventory.json", inventory)
    print(inventory)


if __name__ == "__main__":
    main()
