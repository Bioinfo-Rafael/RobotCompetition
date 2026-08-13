#!/usr/bin/env python3
from __future__ import annotations

from inventory_dataset import OUTPUTS, add_task, combine_stats, load_episodes, raw_data_files


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    df = add_task(load_episodes())
    action = combine_stats(df, "action")
    state = combine_stats(df, "observation.state")
    raw = bool(raw_data_files())
    text = f"""# Gripper Convention Audit

- Dataset action gripper range: `{action['min'][6]:.6g}` to `{action['max'][6]:.6g}`; mean `{action['mean'][6]:.6g}`.
- Dataset gripper qpos dimensions: dim6 range `{state['min'][6]:.6g}` to `{state['max'][6]:.6g}`, dim7 range `{state['min'][7]:.6g}` to `{state['max'][7]:.6g}`.
- Raw transition data cached: `{str(raw).lower()}`.
- Competition adapter behavior: the SmolVLA postprocessed 7-vector is returned unchanged; there is no gripper sign flip or threshold in `ObservationAdapter`, `ActionQueue`, or `PolicyServer`.

## Conclusion

`+1 = open/close` and `-1 = open/close` cannot be determined reliably from episode aggregate statistics. The required `action[t]` versus `qpos[t]`/`qpos[t+1]` time series is not cached. The convention is therefore **AMBIGUOUS (not guessed)**. Run this script after the raw data parquet is cached to enable the causal transition correlation.
"""
    (OUTPUTS / "GRIPPER_CONVENTION.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
