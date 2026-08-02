# Remote Linux/NVIDIA runbook

This runbook starts after the local branch has been pushed. None of these
commands were executed on a remote machine during local implementation.

## 1. Clone and select the branch

```bash
git clone https://github.com/Bioinfo-Rafael/RobotCompetition.git
cd RobotCompetition
git switch feat/smolvla-baseline
git rev-parse --short HEAD
```

## 2. Verify GPU and system

```bash
nvidia-smi
uname -a
python3.12 --version
```

Use an NVIDIA L4 with a driver compatible with the selected PyTorch CUDA
runtime. Stop if `nvidia-smi` fails or Python is below 3.12.

## 3. Create the isolated training environment

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r training/requirements-train.txt
python - <<'PY'
import importlib.metadata
import torch

print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("bf16", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
print("lerobot", importlib.metadata.version("lerobot"))
PY
```

Do not install these packages into the PARC evaluation `venv/`.

## 4. Configure Hugging Face caches

```bash
mkdir -p .remote-cache/huggingface .remote-cache/lerobot
export HF_HOME="$PWD/.remote-cache/huggingface"
export HF_LEROBOT_HOME="$PWD/.remote-cache/lerobot"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
```

If the public repositories are rate-limited, authenticate through the normal
Hugging Face CLI flow. Never store a token in this repository or a `.env` file.

## 5. Inspect the pinned dataset

```bash
source .venv-train/bin/activate
python training/inspect_dataset.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output outputs/dataset_report.json
```

Review the report before training:

```bash
python -m json.tool outputs/dataset_report.json | less
```

Confirm two 256×256 views, state `(8,)`, action chunk `(50,7)`, finite values,
the expected task list, and zero missing required keys.

## 6. Two-step GPU smoke training

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --max-steps 2 \
  --max-episodes 1 \
  --batch-size 1 \
  --output-dir outputs/smolvla_smoke \
  2>&1 | tee outputs/smolvla_smoke.log
```

Expected checkpoint:

```bash
find outputs/smolvla_smoke/checkpoints -maxdepth 3 -type f | sort
```

## 7. Full LoRA training

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output-dir outputs/smolvla_libero_plus_spatial_lora \
  --save-frequency 500 \
  2>&1 | tee outputs/smolvla_full.log
```

This uses 3,000 steps, batch size 1, ten tasks × five evenly spaced episodes,
LoRA rank/alpha 16, and the scheduler defined in YAML. Saving every 500 steps
changes only checkpoint cadence; omit that override for the Notebook's single
final checkpoint.

## 8. Resume an interrupted full run

Locate the most recent checkpoint:

```bash
find outputs/smolvla_libero_plus_spatial_lora/checkpoints \
  -path '*/pretrained_model/train_config.json' -print | sort
```

LeRobot v0.6.0 resumes from a checkpoint's `train_config.json`. Replace the
example path with the latest completed step:

```bash
lerobot-train \
  --config_path=outputs/smolvla_libero_plus_spatial_lora/checkpoints/002500/pretrained_model/train_config.json \
  --resume=true \
  2>&1 | tee -a outputs/smolvla_full.log
```

If no completed checkpoint exists, restart the full command. Do not point
resume at a partially written directory.

## 9. Export and bundle offline assets

Resolve the pinned base snapshot without guessing its cache path:

```bash
BASE_MODEL_DIR=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    repo_id="lerobot/smolvla_libero_plus",
    revision="7bb70aa5bc92b82c9239142775d3a173103567ff",
    allow_patterns=[
        "config.json",
        "model.safetensors",
        "train_config.json",
        "policy_preprocessor.json",
        "policy_preprocessor*.safetensors",
        "policy_postprocessor.json",
        "policy_postprocessor*.safetensors",
    ],
))
PY
)

python training/export_model.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --base-model "$BASE_MODEL_DIR"
```

The output must contain `model.safetensors`, both processor pipelines and
normalizer states, plus `vlm_assets/`. Record checksums:

```bash
find outputs/smolvla_libero_plus_spatial_lora_merged -type f -print0 \
  | sort -z \
  | xargs -0 shasum -a 256 \
  > outputs/merged_model.sha256
```

## 10. Evaluate with LeRobot

First print the exact command:

```bash
python training/evaluate_lerobot_policy.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --dry-run
```

Then run the notebook-equivalent LIBERO Spatial evaluation:

```bash
MUJOCO_GL=egl python training/evaluate_lerobot_policy.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --model-path outputs/smolvla_libero_plus_spatial_lora_merged \
  --output outputs/lerobot_eval \
  2>&1 | tee outputs/lerobot_eval.log
```

This is a development comparison, not the PARC Track 1 score.

## 11. Test the Python 3.10 inference candidate

Create a separate environment. Do not modify `.venv-train` or the competition
`venv/`:

```bash
python3.10 -m venv .venv-inference310
source .venv-inference310/bin/activate
python -m pip install --upgrade pip
python -m pip install -r submissions/smolvla_baseline/requirements.txt
```

Before enabling v0.4.4, compare a saved synthetic/real observation through
v0.6.0 and v0.4.4 and record load errors, missing keys, chunk shape, numerical
difference, peak CUDA memory, and latency. Only after that evidence:

```bash
sed -i 's/allow_legacy_lerobot: false/allow_legacy_lerobot: true/' \
  submissions/smolvla_baseline/policy_config.yaml
sed -i 's/state_layout_verified: false/state_layout_verified: true/' \
  submissions/smolvla_baseline/policy_config.yaml
```

Those edits should be reviewed and committed separately; do not enable them
merely to bypass the safety errors.

## 12. Build the real submission

```bash
source .venv-inference310/bin/activate
python scripts/build_submission.py \
  --source submissions/smolvla_baseline \
  --model-path outputs/smolvla_libero_plus_spatial_lora_merged \
  --output dist/smolvla_baseline.zip
```

The builder rejects symlinks, excludes caches/logs/training state, copies the
export under `model_weights/exported_model`, writes `build_manifest.json`, and
prints the aggregate model SHA256 and ZIP size.

## 13. Empty-cache/offline validation

```bash
EMPTY_HF_CACHE=$(mktemp -d)
export HF_HOME="$EMPTY_HF_CACHE"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python validate_submission.py dist/smolvla_baseline.zip
```

Network isolation must also be applied by the remote platform or container.
Passing with a populated global cache is not sufficient evidence.

## 14. Short PARC Track 1 evaluation

Terminal 1:

```bash
python submissions/smolvla_baseline/policy_server.py \
  --host 127.0.0.1 --port 8000
```

Terminal 2, using the competition evaluation environment:

```bash
source env.sh
python -m pipeline \
  --server-url http://127.0.0.1:8000 \
  --track track1 \
  --n-episodes 1 \
  --max-steps 1 \
  --max-tasks 1 \
  --output-dir evaluation_results/smolvla_smoke
```

Do not run the full Track 1 evaluation until cold/warm `/act` latency is below
ten seconds and the one-step smoke completes without interface errors.

## 15. Logs and result preservation

Keep generated files outside Git:

```text
outputs/dataset_report.json
outputs/smolvla_smoke.log
outputs/smolvla_full.log
outputs/lerobot_eval.log
outputs/merged_model.sha256
evaluation_results/smolvla_smoke/
dist/smolvla_baseline.zip
```

Copy them to remote durable storage according to the machine's policy. Never
commit checkpoints, datasets, caches, ZIPs, tokens, or `.env` files.

## Error checklist

- `nvidia-smi`, driver version, CUDA availability, BF16 support;
- Python exactly 3.12+ for training and the isolated 3.10 candidate for PARC;
- LeRobot version and the v0.6.0 tag commit;
- pinned model/dataset/VLM revisions;
- free disk space for dataset, cache, checkpoint, and ZIP;
- all processor normalizer files present;
- `vlm_assets/` complete and no VLM weight accidentally bundled;
- final config state `(8,)`, action `(7,)`, front/wrist views;
- no NaN/Inf in data or actions;
- empty-cache offline startup;
- cold/warm latency and peak VRAM;
- no symlink, cache, training state, token, or credentials in the ZIP.
