# 開発・評価メモ

## 運用方針

- ローカル環境は、コード編集、提出インターフェースの確認、静的検証、短いスモークテストに使用する。
- リモートの Linux / GPU 環境は、モデル学習、重みを用いた推論、全タスク・全エピソードの本評価に使用する。
- 元の競技コード、評価コード、提出インターフェースは変更せず、ローカル向けの設定と作業記録だけを追加する。
- データセット、モデル重み、チェックポイント、評価結果、提出 zip、秘密情報は Git へ追加しない。

## リポジトリとリモート

元リポジトリの履歴を維持したまま clone し、元リポジトリを `upstream`、個人リポジトリを `origin` とした。

```text
origin   https://github.com/Bioinfo-Rafael/RobotCompetition.git
upstream https://github.com/matsuolab/PARC2026_pre
```

## ローカル環境

- OS: macOS 26.5 (Build 25F71), Darwin 25.5.0
- CPU / ホストアーキテクチャ: Apple M4 / arm64
- ホスト Python: Homebrew Python 3.14.5、Miniconda Python 3.13.13（Python 3.10 は未導入）
- Docker: Docker 29.4.3、Docker Desktop 4.74.0、Linux engine 29.4.3
- Docker engine: linux/arm64、10 CPU、約 8.3 GB memory

`setup.sh` は Ubuntu / Linux のパッケージ構成と GNU `sed` を前提とし、Python 3.10 の仮想環境を作成する。そのため macOS ホストでは直接実行せず、既存のグローバル Python 環境にもインストールしていない。代わりに、リポジトリの Dockerfile を使用した。

## ローカルで実施したセットアップ

```bash
docker build -t parc2026 .
docker image inspect parc2026
docker run --rm parc2026 python --version
```

ビルドは成功した。生成されたイメージは Ubuntu 22.04 ベースの `linux/arm64`、約 8.19 GB で、コンテナ内は Python 3.10.12、PyTorch 2.11.0+cpu、MuJoCo 3.7.0、robosuite 1.4.0 である。`setup.sh` による LIBERO / LIBERO-plus の取得、パッチ適用、競技アセット（ダウンロードサイズ約 6.4 GB）の展開、スイート登録まで完了した。

## 動作確認

### 自動テスト

```bash
docker run --rm parc2026 pytest -q
```

結果: `50 passed, 1 skipped, 3 warnings`。skip と warning は失敗ではない。warning は robosuite の private macro 未設定に関するものだった。

### 提出テンプレートの検証

ディレクトリを静的検証した。

```bash
docker run --rm parc2026 \
  python validate_submission.py submission_template/ --static
```

結果: `PASS (errors=0, warnings=0)`。

続いて、提出テンプレートから一時 zip をコンテナ内に作成し、動的検証した。コンテナ終了時に zip は破棄され、ホストの作業ツリーには生成物を残していない。

```bash
docker run --rm parc2026 bash -lc '
  set -euo pipefail
  cd submission_template
  zip -q /tmp/submission_template.zip policy_server.py requirements.txt
  cd /workspace
  python validate_submission.py /tmp/submission_template.zip
'
```

結果: `PASS (errors=0, warnings=1)`。ランダムポリシーサーバーが起動し、`/health`、`/reset`、`/act` はすべて正常に応答した。`/act` は有限な `float32` の7次元 action を3回返し、平均レイテンシは約 0.002 秒だった。warning は同じ seed / observation に対する action が非決定的という内容で、ランダムポリシーでは想定どおりである。

### example タスクの統合スモークテスト

ランダムポリシーサーバーを起動し、Track 1 の先頭タスクを1エピソード、最大1ステップだけ実環境で評価した。

```bash
docker run --rm parc2026 bash -lc '
  set -euo pipefail
  python submission_template/policy_server.py \
    --host 127.0.0.1 --port 8000 >/tmp/policy_server.log 2>&1 &
  server_pid=$!
  trap "kill $server_pid 2>/dev/null || true" EXIT
  for i in {1..30}; do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null; then break; fi
    sleep 1
  done
  curl -fsS http://127.0.0.1:8000/health
  python -m pipeline \
    --server-url http://127.0.0.1:8000 \
    --track track1 \
    --n-episodes 1 \
    --max-steps 1 \
    --max-tasks 1 \
    --output-dir /tmp/smoke-results
'
```

結果: 成功。`libero_t1` からタスクを読み込み、環境初期化、`/reset`、観測付き `/act`、1ステップのロールアウト、結果 JSON の保存まで完了した。ランダムポリシーかつ最大1ステップのため成功率 0% は想定内であり、ここでは実行経路の疎通だけを確認した。

## 現時点の問題・制約

- macOS ホストには要求される Python 3.10 がなく、`setup.sh` も Linux 前提のため、ネイティブ環境の構築は未実施。Dockerで代替した。
- Dockerイメージはローカルホストに合わせた `linux/arm64` かつ CPU 版 PyTorch である。一般的なリモート Linux / NVIDIA GPU 環境の `linux/amd64` / CUDA 動作はリモート側で確認する必要がある。
- GPUを使うモデル学習、モデル重みを用いた推論、全4タスク・規定エピソード数・規定ステップ数による本評価は未実施。ローカルでは軽量検証に限定した。
- `examples/` の SmolVLA LoRA 学習ノートブックは Google Colab / GPU 向けのためローカルでは実行していない。
- Gym の保守終了メッセージ、robosuite private macro の warning、スコア設定ファイルがない場合の内蔵デフォルト使用 warning が表示されたが、今回のテストとスモーク評価は正常終了した。

## リモート Linux / GPU 環境で実行予定のコマンド

このローカル作業では、リモート計算機上の clone は実行していない。次はリモート計算機で以下を実行する。

```bash
git clone https://github.com/Bioinfo-Rafael/RobotCompetition.git
cd RobotCompetition
bash setup.sh
source env.sh
python -m pytest -q
python validate_submission.py submission_template/
```

`setup.sh` が最初に実行すべきセットアップコマンドである。セットアップ後は新しいシェルごとに `source env.sh` を実行する。Dockerを使用する場合は、代わりに次を実行する。

```bash
docker build -t parc2026 .
```

提出サーバーと評価パイプラインの疎通確認例:

```bash
# terminal 1
source env.sh
python submission_template/policy_server.py --host 0.0.0.0 --port 8000

# terminal 2
source env.sh
python -m pipeline \
  --server-url http://127.0.0.1:8000 \
  --track track1 \
  --n-episodes 1 \
  --max-steps 1 \
  --max-tasks 1
```

GPU学習環境は使用するモデルの公式手順に従って別途構築し、競技評価環境の依存関係を不用意に上書きしないこと。本評価の前に、提出zipを作成して `validate_submission.py` を実行する。
