# Replan-only candidate workflow

This workflow creates five candidates from one discovered baseline ZIP: `null`, `5`, `10`, `20`, and `50`. The builder refuses a source whose internal `model.safetensors` is not SHA256 `5baaa16441f379bdb7338d52bb6c51c773bc77778c69cf72219968c0af82134e`, changes only `policy_config.yaml`'s `replan_interval`, and verifies that every other uncompressed ZIP member is byte-identical.

```bash
python3 emergency/replan/build_replan_candidates.py \
  /absolute/path/smolvla_submission_ready_d2b725b.zip \
  /home/suzuki/PARC2026_FINAL/candidates
```

The sweep script does not evaluate anything. It only prints the sequential Track1 commands for review or redirection to a command file:

```bash
bash emergency/replan/run_replan_sweep.sh \
  /home/suzuki/PARC2026_FINAL/candidates \
  > /home/suzuki/PARC2026_FINAL/experiments/replan_sweep/commands.sh
```

Override `TRACK1_EVALUATOR` and `TRACK1_OUTPUT_ROOT` if the runtime checkout or result directory differs. Review the generated commands before executing them on the authorized GPU evaluator.
