#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path
import struct

import numpy as np
import pandas as pd

from analyze_baseline_episodes import SELECTED
from inventory_dataset import FINAL, OUTPUTS, add_task, combine_stats, load_episodes

NORMALIZER = Path(os.environ.get(
    "BASELINE_NORMALIZER",
    FINAL / "baseline_locked/model/policy_preprocessor_step_5_normalizer_processor.safetensors",
))


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
        data = handle.read()
    result = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if spec["dtype"] != "F32":
            raise ValueError(f"unsupported dtype {spec['dtype']}")
        start, end = spec["data_offsets"]
        result[name] = np.frombuffer(data[start:end], dtype="<f4").reshape(spec["shape"]).copy().reshape(-1)
    return result


def comparison(scope: str, prefix: str, measured: dict, stored: dict[str, np.ndarray], labels: list[str]) -> list[dict]:
    rows = []
    for stat in ["mean", "std"]:
        expected = stored[f"{prefix}.{stat}"]
        for index, label in enumerate(labels):
            observed = measured[stat][index]
            difference = observed - float(expected[index])
            rows.append({"scope": scope, "feature": prefix, "dimension": label, "stat": stat, "dataset_value": observed, "stored_value": float(expected[index]), "difference": difference, "relative_difference": difference / max(abs(float(expected[index])), 1e-12)})
    return rows


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    df = add_task(load_episodes())
    selected = df[df.episode_index.isin(SELECTED)]
    stored = read_safetensors(NORMALIZER)
    rows = []
    for scope, frame in [("all_14347_episodes", df), ("baseline_selected_50", selected)]:
        rows += comparison(scope, "observation.state", combine_stats(frame, "observation.state"), stored, [f"state_{index}" for index in range(8)])
        rows += comparison(scope, "action", combine_stats(frame, "action"), stored, ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"])
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUTS / "normalizer_comparison.csv", index=False)
    all_max_abs = float(result[result.scope == "all_14347_episodes"].difference.abs().max())
    selected_max_abs = float(result[result.scope == "baseline_selected_50"].difference.abs().max())
    exact = all_max_abs < 1e-5
    markdown = f"""# Normalizer Audit

- Stored normalizer: `{NORMALIZER}`
- Stored count (action/state): `{float(stored['action.count'][0]):.0f}` / `{float(stored['observation.state.count'][0]):.0f}`
- Cached metadata covers 14,347 episodes; selected baseline set covers {len(selected)} episodes and {int(selected.length.sum())} frames.
- Maximum absolute mean/std difference for all 14,347 episodes: `{all_max_abs:.9g}`.
- Maximum absolute mean/std difference for the selected 50 episodes: `{selected_max_abs:.9g}`.
- Result: **{'PASS: stored statistics match full-dataset metadata' if exact else 'REVIEW: stored statistics do not match full-dataset metadata'}**.

The stored count is the full 2,238,036-frame dataset count, not the 6,159-frame training subset count. Thus the selected-50 mismatch is expected: training episode selection did not replace the base dataset normalization statistics. Episode aggregate moments were combined with count weighting; no raw-frame values were invented.
"""
    (OUTPUTS / "NORMALIZER_AUDIT.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
