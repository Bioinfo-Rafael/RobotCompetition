# PARC2026 emergency final diagnostics

This directory contains only code, configuration identity, and documentation needed to reproduce emergency baseline discovery and diagnostics on the Remote GPU host. It intentionally contains no model weights, submission ZIPs, datasets, caches, logs, generated figures, or evaluation outputs.

## Known-good identity

- Model SHA256: `5baaa16441f379bdb7338d52bb6c51c773bc77778c69cf72219968c0af82134e`
- Expected ZIP: `smolvla_submission_ready_d2b725b.zip`
- ZIP SHA256: `f3a3ba02af651783b8a221c10c6c2b8b0a4f7f1683135397e30c1307eeab6490`
- Runtime commit: `d2b725b53482e216575308bf0e7e86f05e0aae90`
- Baseline `replan_interval`: `null`

The machine-readable record is in `manifests/known_good_baseline.json`.

## Remote sequence

```bash
bash emergency/remote_setup/prepare_remote_workspace.sh
bash emergency/remote_setup/find_baseline_remote.sh | tee /home/suzuki/PARC2026_FINAL/logs/find_baseline.txt
bash emergency/remote_setup/verify_remote_baseline.sh /path/to/model.safetensors /path/to/submission.zip
python3 emergency/replan/build_replan_candidates.py /path/to/submission.zip /home/suzuki/PARC2026_FINAL/candidates
bash emergency/replan/run_replan_sweep.sh /home/suzuki/PARC2026_FINAL/candidates
```

`find_baseline_remote.sh` and `verify_remote_baseline.sh` are read-only. The candidate builder writes new ZIPs under the explicitly supplied output directory and refuses to overwrite existing candidates. `run_replan_sweep.sh` only prints commands; it does not launch Track1 evaluation.

Dataset diagnostics and their pinned assumptions are documented under `data_explore/`.
