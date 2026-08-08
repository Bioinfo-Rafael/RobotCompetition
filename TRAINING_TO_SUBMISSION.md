# 学習開始から提出まで

`feat/smolvla-baseline` をcloneしたLinux/NVIDIA計算機で、学習から提出ZIP作成までを
同じ順番で実行するための手順です。学習（Python 3.12 / LeRobot 0.6.0）と提出推論
（Python 3.10 / vendored LeRobot 0.4.4）は別環境にします。モデル、dataset、cache、
checkpoint、ZIPはGitへ追加しません。

## 1. cloneと学習環境

```bash
git clone --branch feat/smolvla-baseline --single-branch \
  https://github.com/Bioinfo-Rafael/RobotCompetition.git
cd RobotCompetition
git rev-parse --short HEAD
nvidia-smi
uname -a
```

Python 3.12がある場合はvenvを作ります。

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
```

`python3.12` がない場合は、上の2行の代わりにcondaを使います。

```bash
conda create -n smolvla-train python=3.12 -y
conda activate smolvla-train
```

以後は学習環境を有効化した同じシェルで実行します。シェルプロンプト（`(base)`など）
はコマンドに含めません。

```bash
python --version
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r training/requirements-train.txt
python - <<'PY'
import importlib.metadata as metadata
import torch
print("torch:", metadata.version("torch"))
print("torch_cuda:", torch.version.cuda)
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("bf16:", torch.cuda.is_bf16_supported())
print("lerobot:", metadata.version("lerobot"))
PY
```

`cuda_available: True` でない場合は学習を開始しません。ドライバを更新できない場合は、
利用可能なCUDA対応PyTorchに合わせてrequirementsを調整し、CUDA互換性を再確認します。

## 2. cacheとdataset検査

```bash
mkdir -p .remote-cache/huggingface .remote-cache/lerobot outputs dist
export HF_HOME="$PWD/.remote-cache/huggingface"
export HF_LEROBOT_HOME="$PWD/.remote-cache/lerobot"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

python training/inspect_dataset.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output outputs/dataset_report.json \
  2>&1 | tee outputs/dataset_inspect.log
```

レポートでfront/wrist画像、state `(8,)`、action `(50,7)`、missing key、NaN、Inf、
10タスク×5 episodeを確認します。

## 3. smoke後にfull training

まず2-stepだけ実行します。

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --max-steps 2 --max-episodes 1 --batch-size 1 \
  --output-dir outputs/smolvla_smoke \
  2>&1 | tee outputs/smolvla_smoke.log
```

成功後にfull trainingを実行します。

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output-dir outputs/smolvla_libero_plus_spatial_lora \
  --save-frequency 500 \
  2>&1 | tee outputs/smolvla_full.log
```

バックグラウンドで行う場合:

```bash
nohup python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output-dir outputs/smolvla_libero_plus_spatial_lora \
  --save-frequency 500 > outputs/smolvla_full.log 2>&1 &
echo $! > outputs/smolvla_full.pid
ps -p "$(cat outputs/smolvla_full.pid)" -f
tail -f outputs/smolvla_full.log
```

出力ディレクトリが既に存在するとCLIは停止します。中断後は完全なcheckpointを選び、
`REMOTE_TRAINING.md` のresume手順を使います。

## 4. merge/export

```bash
BASE_MODEL_DIR=$(python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download(
    repo_id="lerobot/smolvla_libero_plus",
    revision="7bb70aa5bc92b82c9239142775d3a173103567ff",
    allow_patterns=["config.json", "model.safetensors", "train_config.json",
                    "policy_preprocessor.json", "policy_preprocessor*.safetensors",
                    "policy_postprocessor.json", "policy_postprocessor*.safetensors"],
))
PY
)
python training/export_model.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --base-model "$BASE_MODEL_DIR"
find outputs/smolvla_libero_plus_spatial_lora_merged -maxdepth 2 -type f | sort
```

`model.safetensors`、processor JSON／normalizer、`vlm_assets/`が揃っている必要があります。

## 5. 提出ZIP作成と検証

提出推論環境を別に作り、requirementsを検査します。

```bash
python3.10 -m venv .venv-inference310
source .venv-inference310/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r submissions/smolvla_baseline/requirements.txt
python -m pip check

python scripts/build_submission.py \
  --source submissions/smolvla_baseline \
  --model-path outputs/smolvla_libero_plus_spatial_lora_merged \
  --output dist/smolvla_baseline.zip

python validate_submission.py dist/smolvla_baseline.zip --static
EMPTY_HF_CACHE=$(mktemp -d)
export HF_HOME="$EMPTY_HF_CACHE"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python validate_submission.py dist/smolvla_baseline.zip
```

`PASS (errors=0, warnings=...)`、`/health`、`/reset`、`/act`、有限な`float32 (7,)`、
10秒以内のactionを確認します。flow-matchingの非決定性warningは想定内です。

## 6. Track 1の最終smoke

ターミナル1:

```bash
python submissions/smolvla_baseline/policy_server.py \
  --host 127.0.0.1 --port 8000
```

ターミナル2:

```bash
source env.sh
python -m pipeline --server-url http://127.0.0.1:8000 \
  --track track1 --n-episodes 1 --max-steps 1 --max-tasks 1 \
  --output-dir evaluation_results/smolvla_smoke
```

これが通ったZIPが提出候補です。full評価前にGPUのcold/warm latencyとpeak VRAMを記録します。

## 提出前チェック

- dataset schema、2-step smoke、full step 3000、exportを確認
- 推論環境の`pip check`とempty-cache/offline validatorが成功
- 短いTrack 1 smokeが成功
- ZIPにtoken、dataset、cache、checkpoint、評価結果を含めていない
