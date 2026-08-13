# Dataset exploration

These scripts are adapted from the preserved recovery workspace's `data_explore/scripts` and keep its pinned lineage and conservative handling of unavailable raw data.

## Inputs

- Dataset: `lerobot/libero_plus`
- Pinned revision: `f3f49f426d75030177b18778374005bc12ccd588`
- Default cache: `~/.cache/huggingface/hub/datasets--lerobot--libero_plus/snapshots/<revision>`
- Default outputs: `/home/suzuki/PARC2026_FINAL/data_explore/{outputs,figures}`
- Default normalizer: `/home/suzuki/PARC2026_FINAL/baseline_locked/model/policy_preprocessor_step_5_normalizer_processor.safetensors`

Override paths with `LEROBOT_DATASET_CACHE`, `PARC_FINAL_ROOT`, `BASELINE_NORMALIZER`, and `TRACK1_TASKS_CSV`. The scripts read the dataset cache and baseline normalizer but write only generated reports under `PARC_FINAL_ROOT/data_explore`.

Install `numpy`, `pandas`, `pyarrow`, and `matplotlib`, then run from this directory so sibling imports resolve:

```bash
cd emergency/data_explore
python3 inventory_dataset.py
python3 analyze_actions.py
python3 analyze_baseline_episodes.py
python3 analyze_gripper.py
python3 compare_normalizer.py
python3 visualize_episodes.py
python3 map_track1_tasks.py
```

Aggregate episode metadata cannot prove raw-frame quantiles, temporal action flips, gripper sign semantics, or image orientation. The scripts report those limitations instead of guessing. `visualize_episodes.py` intentionally stops for implementation when raw payload is present; it never silently claims a completed visualization.
