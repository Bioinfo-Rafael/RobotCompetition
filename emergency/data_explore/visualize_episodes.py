#!/usr/bin/env python3
from __future__ import annotations

from inventory_dataset import FIGURES, OUTPUTS, add_task, load_episodes, raw_data_files, video_files


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = add_task(load_episodes())
    candidates = df.groupby("task", sort=True).head(1).head(10)[["episode_index", "task", "length"]]
    candidates.to_csv(OUTPUTS / "visualization_episode_plan.csv", index=False)
    raw, videos = raw_data_files(), video_files()
    if not raw and not videos:
        note = """# Image Visualization Blocked

The pinned dataset cache contains episode metadata only. Neither raw frame parquet nor front/wrist MP4 payloads are present, so first/25%/50%/75%/last frames and RAW-vs-180-degree-adapter contact sheets cannot be rendered without downloading dataset content. No image-transform conclusion was guessed.

`visualization_episode_plan.csv` records deterministic candidate episodes for the next connected run.
"""
        (FIGURES / "IMAGE_DATA_REQUIRED.md").write_text(note, encoding="utf-8")
        print(note)
        return
    raise NotImplementedError("Raw payload discovered; install the pinned LeRobot decoder and rerun the full renderer")


if __name__ == "__main__":
    main()
