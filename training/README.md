# SmolVLA LoRA training CLI

This directory reproduces the distributed
`examples/smolvla_libero_spatial_lora.ipynb` baseline without requiring Colab.
The training environment is intentionally separate from the PARC evaluation
environment.

Local validation does not download a model or dataset:

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --dry-run

python training/inspect_dataset.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --dry-run
```

On a Linux/NVIDIA host with Python 3.12:

```bash
python -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip
python -m pip install -r training/requirements-train.txt

python training/inspect_dataset.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output outputs/dataset_report.json

python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --max-steps 2 --max-episodes 1 --batch-size 1 \
  --output-dir outputs/smolvla_smoke
```

Run the full baseline by removing the smoke-test overrides. For recoverable
remote runs, `--save-frequency 500` may be added; the Notebook-equivalent
default remains one final checkpoint at step 3,000. Exporting a
checkpoint requires both the final adapter directory and the exact pinned base
model snapshot:

```bash
python training/export_model.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --base-model "$HF_HOME/hub/models--lerobot--smolvla_libero_plus/snapshots/7bb70aa5bc92b82c9239142775d3a173103567ff"
```

The merged model is not yet a proven offline PARC submission. See
`docs/SMOLVLA_COMPATIBILITY.md` for the Python 3.10 conflict and the additional
tokenizer/processor assets that must be validated remotely.
