#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import re

import pandas as pd

from inventory_dataset import OUTPUTS, add_task, load_episodes

DEFAULT_T1 = Path(__file__).resolve().parents[2] / "compe/t1/T1_TASKS.csv"
T1 = Path(os.environ.get("TRACK1_TASKS_CSV", DEFAULT_T1))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("_", " "))).strip()


def overlap(a: str, b: str) -> float:
    left, right = set(norm(a).split()), set(norm(b).split())
    return len(left & right) / max(len(left | right), 1)


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    episodes = add_task(load_episodes())
    counts = episodes.task.value_counts().to_dict()
    tasks = sorted(counts)
    rows = []
    for _, competition in pd.read_csv(T1).iterrows():
        instruction = str(competition.instruction)
        exact = [task for task in tasks if norm(task) == norm(instruction)]
        substrings = [task for task in tasks if norm(instruction) in norm(task) or norm(task) in norm(instruction)]
        ranked = sorted(((overlap(instruction, task), task) for task in tasks), reverse=True)[:5]
        best_score, best_task = ranked[0]
        rows.append({
            "competition_task": competition.task_id, "instruction": instruction,
            "exact_dataset_match": " | ".join(exact), "substring_matches": " | ".join(substrings[:5]),
            "nearby_dataset_tasks": " | ".join(f"{score:.3f}:{task}" for score, task in ranked),
            "exact_episode_count": sum(counts[task] for task in exact),
            "best_nearby_match": best_task, "best_nearby_episode_count": counts[best_task],
            "suite": competition.suite, "libero_plus_id": competition.libero_plus_id,
            "best_token_overlap": best_score,
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUTS / "track1_task_mapping.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
