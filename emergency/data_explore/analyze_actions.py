#!/usr/bin/env python3
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inventory_dataset import FIGURES, OUTPUTS, add_task, combine_stats, load_episodes, raw_data_files, write_json

DIMS = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]


def rows_for(group: pd.DataFrame, scope: str, label: str) -> list[dict]:
    stats = combine_stats(group, "action")
    rows = []
    for index, dimension in enumerate(DIMS):
        row = {"scope": scope, "label": label, "dimension": dimension, "min": stats["min"][index], "mean": stats["mean"][index], "std": stats["std"][index], "max": stats["max"][index]}
        for quantile in ["p01", "p05", "p25", "median", "p75", "p95", "p99"]:
            row[quantile] = np.nan
        rows.append(row)
    return rows


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = add_task(load_episodes())
    global_rows = rows_for(df, "global", "all")
    pd.DataFrame(global_rows).to_csv(OUTPUTS / "action_stats_global.csv", index=False)
    task_rows = []
    for task, group in df.groupby("task", sort=True):
        task_rows.extend(rows_for(group, "task", task))
    pd.DataFrame(task_rows).to_csv(OUTPUTS / "action_stats_by_task.csv", index=False)
    episode_rows = []
    for _, row in df.iterrows():
        for index, dimension in enumerate(DIMS):
            episode_rows.append({"episode_index": row.episode_index, "task": row.task, "dimension": dimension, "min": row["stats/action/min"][index], "mean": row["stats/action/mean"][index], "std": row["stats/action/std"][index], "max": row["stats/action/max"][index]})
    pd.DataFrame(episode_rows).to_csv(OUTPUTS / "action_stats_by_episode.csv", index=False)
    global_frame = pd.DataFrame(global_rows)
    plt.figure(figsize=(10, 5))
    plt.errorbar(global_frame.dimension, global_frame["mean"], yerr=global_frame["std"], fmt="o", capsize=4)
    plt.axhline(0, color="black", lw=.7)
    plt.title("LIBERO-plus action mean ± std (episode metadata)")
    plt.tight_layout()
    plt.savefig(FIGURES / "action_mean_std.png", dpi=160)
    plt.close()
    blocked = not bool(raw_data_files())
    write_json(OUTPUTS / "action_analysis_status.json", {
        "aggregate_min_mean_std_max": "complete",
        "quantiles": "blocked: raw frame parquet not cached" if blocked else "raw scan required",
        "translation_rotation_l2": "blocked: joint raw actions required",
        "gripper_saturation_sign_flip_count": "blocked: raw time series required",
        "warning": "No quantile or temporal metric was inferred from aggregate metadata.",
    })
    print(json.dumps({"global": global_rows, "raw_metrics_blocked": blocked}, indent=2))


if __name__ == "__main__":
    main()
