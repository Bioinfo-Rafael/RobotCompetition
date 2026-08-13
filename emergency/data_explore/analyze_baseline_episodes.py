#!/usr/bin/env python3
from __future__ import annotations

from inventory_dataset import OUTPUTS, add_task, load_episodes, write_json

SELECTED = [2,4,6,12,17,31,36,72,94,161,3101,3273,3311,3570,3599,3613,3697,3832,3891,4198,6483,6712,6812,6823,7001,7063,7239,7484,7585,7688,10090,10160,10391,10461,10604,10629,10699,10973,11125,11141,14255,14276,14283,14322,14323,14331,14340,14342,14343,14346]


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    all_df = add_task(load_episodes()).set_index("episode_index", drop=False)
    missing = [index for index in SELECTED if index not in all_df.index]
    df = all_df.loc[[index for index in SELECTED if index in all_df.index]].copy()
    output = df[["episode_index", "task", "length"]].copy()
    for key in ["min", "mean", "std", "max"]:
        for dimension, name in enumerate(["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]):
            output[f"action_{name}_{key}"] = df[f"stats/action/{key}"].map(lambda value, dim=dimension: value[dim])
    output["initial_state"] = "unavailable_without_raw_frames"
    output["final_state"] = "unavailable_without_raw_frames"
    output["gripper_timing"] = "unavailable_without_raw_frames"
    output["translation_path"] = "unavailable_without_raw_frames"
    output.to_csv(OUTPUTS / "baseline_episodes.csv", index=False)
    write_json(OUTPUTS / "baseline_episode_summary.json", {"requested": 50, "found": int(len(df)), "missing": missing, "frame_count": int(df.length.sum()), "task_count": int(df.task.nunique()), "episodes_per_task": df.task.value_counts().sort_index().to_dict()})
    print(f"found={len(df)} frames={df.length.sum()} tasks={df.task.nunique()} missing={missing}")


if __name__ == "__main__":
    main()
