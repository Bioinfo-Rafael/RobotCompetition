# PARC 2026 — 予選配布環境

PARC 2026予選のための配布環境である。
本リポジトリを用いることで、参加者が実装したポリシーを example タスク上で
実行し、提出前にローカル環境で採点および動作確認を行うことができる。

本環境で実施できる作業は次のとおりである。
- 自身のポリシーを HTTP サーバーとして起動し、Track 1 の example タスクで評価する
- 提出物（zip）を、本番と同一の手順でエンドツーエンドに検証する
- 提出物の妥当性および動作を、提出前に自動チェックする
  （必須ファイルの有無、サーバーが起動して所定の応答を返すこと、
  各リクエストが制限時間内に完了することを確認する）

最初に参照すべきファイルは次のとおりである。
- 提出物の作成方法・動作する最小実装: [submission_template/](submission_template/)
  （`policy_server.py` の `MyPolicy` は編集前でもそのまま動作する）
- 提出前チェック: [validate_submission.py](validate_submission.py)
- 学習の参考例: [examples/](examples/)（提出には必須ではない）

評価パイプラインおよび提出物チェックスクリプトは、本番採点のTrack 1と同じ評価処理・制約を
再現する。ただし、本番評価とは以下の点で異なる。

- 同梱されているのは公開されている example タスクのみである。本番の採点は、
  **公開されていないタスクを含む別のタスクセット**で実施される
- 出力されるのは成功率および軌道メトリクスの生値である。リーダーボードの順位を決定する
  スコア算出設定は含まれない
- 推論タイムアウト（[下記](#タイムアウト仕様)）および成功判定（[下記](#成功判定)）は
  本番と同一である

## 1. セットアップ

Python 3.10、git、unzip が必要である。[setup.sh](setup.sh) は本番の採点環境と同一の構築
（venv、ピン止めした依存、LIBERO-plus の取得とパッチ、アセットのダウンロードと配線）を
一括して実行する。setup.sh が取得・インストールする第三者製ソフトウェアとその
ライセンスは [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) を参照すること。

```bash
bash setup.sh     # 初回のみ（アセット取得を含めて 10〜20 分）
source env.sh     # 評価を実行するシェルで毎回実行する
```

> setup.sh は `~/.libero/config.yaml` を上書きする（既存の設定は `.bak` に退避される）。
> 既に LIBERO を使用しており元の設定に戻す場合は、`~/.libero/config.yaml.bak`
> を書き戻すこと。

### Docker を使用する場合（既存環境への影響を避ける場合はこちらを推奨する）

```bash
docker build -t parc2026 .
docker run -it --rm parc2026                     # 対話シェル（以降のコマンドをそのまま実行できる）
docker run --rm -v $PWD/my_submission.zip:/sub.zip parc2026 \
    python evaluate.py /sub.zip --n-episodes 2   # 提出 zip の一括評価
```

本番の採点コンテナと同一のベース（ubuntu 22.04 + osmesa レンダリング）を使用し、環境構築は
ローカルと同一の [setup.sh](setup.sh) がビルド時に実行される。

## 2. 評価を回す

```bash
# 1) 自身のポリシーサーバーを起動する（別ターミナル。テンプレートは編集前でも
#    ランダム action を返すので、まずそのまま起動して疎通確認できる）
python submission_template/policy_server.py --port 8000

# 2) 評価を実行する
python -m pipeline --server-url http://localhost:8000 --track track1 --n-episodes 2 --max-steps 600

# タスクを指定して評価する（example タスク名を指定する。存在しない名前は候補一覧つきでエラーとなる）
python -m pipeline --server-url http://localhost:8000 --track track1 --tasks <task_id>

# 提出 zip をエンドツーエンドで検証する（zip 展開 → 依存インストール → 評価まで自動実行）
python evaluate.py my_submission.zip --n-episodes 2
```

結果は `results/<submission_id>.json` に出力される。成功率、ステップ数、軌道メトリクス
（経路長、jerk、SPARC 等）の詳細が含まれる。

## 3. 提出前のチェック

提出物の妥当性（必須ファイル、zip 構造、エンドポイント）と、実際に起動して
動作すること（/health→/reset→/act が正常に応答し、応答が制限時間内であること）を検査する。

```bash
python validate_submission.py my_submission.zip            # 静的検査 + 起動スモークテスト
python validate_submission.py my_submission.zip --static   # 静的検査のみ（起動しない）
```

---

## 提出フォーマット

提出物は **HTTP ポリシーサーバー一式の zip** である。サーバーは次の 3 エンドポイントを
実装する（[テンプレート](submission_template/)を編集することで自動的に満たされる）。

| エンドポイント | 役割 |
|---|---|
| `GET /health` | 起動確認（200 を返すまで評価側がポーリングする） |
| `POST /reset` | エピソード開始（`instruction`, `seed` を JSON で受け取る） |
| `POST /act` | 観測（msgpack）→ action を返す。**float32 shape (7,)** `[dx, dy, dz, droll, dpitch, dyaw, gripper]` |

## 成功判定

本番の採点と同一の基準である。エピソードが成功と扱われるのは、**タスクのゴール条件を
満たし、かつ衝突が発生していない**場合のみである。

衝突は「操作対象以外の物体を動かしたか」で判定する。タスクが操作対象とする物体
（BDDL の `:obj_of_interest`）を除く全物体について、初期位置からの変位（xyz 各軸の
絶対値の和）を各ステップで監視し、その最大値が **1 mm** を超えた物体が 1 つでもあれば、
そのエピソードは失敗となる。

- 対象物体を掴んで動かすことは当然に許容される。判定対象は「それ以外の物体」である
- 変位は環境が落ち着いた時点（エピソード開始直前）の位置を基準とする
- 動かしてしまった物体を元の位置へ戻しても、変位の最大値で判定するため失敗のままである

## タイムアウト仕様

本番のTrack 1採点と同一の制約である。

**`/act`・`/reset` の 1 リクエストが 10 秒を超えた場合、そのトラックは失敗（error 扱い）
となり 0 点となる。** これは平均でも累積でもなく、1 回でも超過するとそのトラック全体が
失敗となる制約である。モデルの推論が 10 秒以内に収まることを必ず確認すること。

| 対象 | 上限 | 超えると |
|---|---|---|
| 推論: `/act`（および `/reset`）1 リクエスト | **10 秒** | そのトラックは error 扱いの 0 点 |
| サーバー起動（モデルロードを含む） | 既定 **120 秒**（`SERVER_TIMEOUT` で変更可） | 評価不能として終了 |

- タイムアウトは **HTTP リクエスト単位**である。平均・累積・エピソード単位の制限はない。
- アクションチャンクをサーバー内にキャッシュするモデルの場合、推論が実行される「重い」
  リクエストのみが上限の対象となる（実質的な制約は「チャンク 1 回分の推論 ≤ 10 秒」である）。
- [validate_submission.py](validate_submission.py) のスモークテストは、同一の 10 秒基準で
  レイテンシを警告する。提出前に必ず一度実行することを推奨する。

## ディレクトリ構成

| パス | 役割 |
|---|---|
| [pipeline/](pipeline/) | Track 1 評価パイプライン |
| [compe/t1/](compe/t1/) | Track 1 の example タスク定義 |
| [submission_template/](submission_template/) | 提出テンプレート（`policy_server.py` の `MyPolicy` のみ編集。編集前でも動作する） |
| [evaluate.py](evaluate.py) | Track 1 の zip 一括評価 |
| [validate_submission.py](validate_submission.py) | 提出物チェックスクリプト |
| [examples/](examples/) | 学習の参考例（SmolVLA の LoRA 追加学習ノートブック）。提出には必須ではない |
| [tests/](tests/) | ハーネスの単体テスト |
| [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) | setup.sh が取得する第三者製ソフトのライセンス表記 |
| [TRAINING_TO_SUBMISSION.md](TRAINING_TO_SUBMISSION.md) | clone直後から学習・export・提出ZIP作成までの手順 |

## SmolVLA LoRAベースライン開発

配布Notebookを再現する学習CLIと、mockで検証可能な提出候補を別環境として追加している。
学習条件と互換性は [設計書](docs/SMOLVLA_BASELINE_DESIGN.md) と
[互換性メモ](docs/SMOLVLA_COMPATIBILITY.md)、一連の実行順は
[TRAINING_TO_SUBMISSION.md](TRAINING_TO_SUBMISSION.md)、詳細なリモート手順は
[REMOTE_TRAINING.md](REMOTE_TRAINING.md) を参照すること。競技評価環境へ学習依存を
直接インストールしないこと。



------
完了しました。`feat/smolvla-baseline`をGitHubへpush済みです。`main`は変更・mergeしておらず、リモート計算機へのSSH、clone、学習実行も行っていません。

## 実装内容

- [training/](/Users/cls-lab/Git/RobotCompetition/training)
  - Notebook条件を移植した学習CLI、dataset inspection、評価、LoRA merge/export
  - モデル・dataset・VLM revisionを固定したYAML
  - `--dry-run`、2-step smoke用override、checkpoint頻度・出力先指定
- [SmolVLA提出候補](/Users/cls-lab/Git/RobotCompetition/submissions/smolvla_baseline)
  - observation変換、Action Queue、決定論的mock backend
  - lazy-loadの実SmolVLA backend
  - `/health`、`/reset`、`/act`対応Policy Server
  - 検証済みのPython 3.10 / LeRobot 0.4.4互換経路（mock/randomへfallbackしない）
- [build_submission.py](/Users/cls-lab/Git/RobotCompetition/scripts/build_submission.py)
  - symlink拒否、不要物除外、モデルSHA256、manifest生成、ZIP構造検査
- [tests/](/Users/cls-lab/Git/RobotCompetition/tests)
  - 指定された5種類のSmolVLAテストを追加
- 文書
  - [設計書](/Users/cls-lab/Git/RobotCompetition/docs/SMOLVLA_BASELINE_DESIGN.md)
  - [互換性調査](/Users/cls-lab/Git/RobotCompetition/docs/SMOLVLA_COMPATIBILITY.md)
  - [リモート実行手順](/Users/cls-lab/Git/RobotCompetition/REMOTE_TRAINING.md)
  - [DEVELOPMENT.md](/Users/cls-lab/Git/RobotCompetition/DEVELOPMENT.md)
- [README.md](/Users/cls-lab/Git/RobotCompetition/README.md)末尾の重複作業報告を整理
- [.gitignore](/Users/cls-lab/Git/RobotCompetition/.gitignore)へcache、dataset、checkpoint、重み、結果、ZIP等を追加

## Notebookから移植した主要条件

- LeRobot: `0.6.0`
- Python: `>=3.12,<3.14`
- モデル: `lerobot/smolvla_libero_plus@7bb70aa5...`
- Dataset: `lerobot/libero_plus@f3f49f42...`
- 対象: LIBERO Spatial 10タスク、各5 episodeを等間隔選択、計50 episode
- 入力: front/wrist画像、state `(8,)`、`task` instruction
- 出力: Action Chunk `(50,7)`、observation historyなし
- LoRA: rank 16、alpha 16、dropoutはPEFT既定の0.0
- 対象module: action expertのQ/V projectionとstate/action/time projection
- 3,000 steps、batch size 1、gradient accumulationなし
- AdamW、LR `3e-4`、betas `(0.9,0.95)`、weight decay `1e-10`、clip norm `10`
- cosine warmup 100 steps、final LR `3e-5`
- BF16対応GPUではBF16、それ以外はNotebook上FP16
- mergeは`PeftModel.merge_and_unload(safe_merge=True)`を使用

APIと観測変換はLeRobot公式の[SmolVLA実装](https://github.com/huggingface/lerobot/blob/v0.6.0/src/lerobot/policies/smolvla/modeling_smolvla.py)と[LIBERO processor](https://github.com/huggingface/lerobot/blob/v0.6.0/src/lerobot/processor/env_processor.py)を根拠にしています。

## ローカル環境と検証結果

- macOS 26.5、Apple M4、arm64
- ホストPython 3.14.5
- Docker 29.4.3、Linux/arm64
- 評価コンテナ: Python 3.10.12、PyTorch 2.11.0+cpu、CUDA・LeRobotなし

成功した確認:

- `pytest -q`: `71 passed`
- training、dataset inspection、export、LeRobot評価、submission builderの全dry-run成功
- dry-run中のモデル・dataset downloadなし
- 静的validator: `PASS (errors=0, warnings=0)`
- mock ZIP動的validator: `PASS (errors=0, warnings=0)`
- `/health`、`/reset`、`/act`正常
- Actionは有限な`float32 shape (7,)`
- mock出力の決定性確認
- mock `/act`: mean約0.006秒、max約0.009秒
- Track 1を1タスク・1 episode・最大1 stepで完走
- mockの成功率0%は想定どおり

主な実行コマンドは、Docker内での`pytest -q`、各`--dry-run`、mock ZIP作成、`validate_submission.py`、短時間pipeline評価、`git commit`、`git push`、`git ls-remote`、GitHub APIによるSHA照合です。

## 未確認事項

LeRobot v0.6.0はPython 3.12以上を要求するため、競技Python 3.10へ直接導入できません。[v0.6.0 pyproject](https://github.com/huggingface/lerobot/blob/v0.6.0/pyproject.toml)

Python 3.10ではLeRobot v0.4.4を使用し、v0.6.0で生成したmerged checkpointのオフラインロードと実推論まで確認済みです。v0.6.0との数値一致は未計測です。[v0.4.4 pyproject](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml)

以下もリモートでの確認が必要です。

- 最終NVIDIA環境でのCUDAサーバー起動
- GPUのVRAM、cold/warm latency
- 実モデルによる短いTrack 1評価
- v0.6.0とv0.4.4の数値比較（品質診断）

L4は公式仕様上24GB・BF16対応ですが、今回のcheckpointでは未計測です。[NVIDIA L4仕様](https://www.nvidia.com/ja-jp/data-center/l4/)

## Commitとpush

コミット:

- `d8fc13a21a6683fe36a98336c8b65dda90207091` — Add reproducible SmolVLA LoRA training pipeline
- `09095867877756f58986ff264b912dec815f6c24` — Add SmolVLA submission policy with mock dry run
- `8ce263f6467b7ea3e489262faad8be4787235dde` — Document remote training and compatibility checks

push先:

- [feat/smolvla-baseline](https://github.com/Bioinfo-Rafael/RobotCompetition/tree/feat/smolvla-baseline)
- local、`git ls-remote`、GitHub APIのSHAがすべて`8ce263f6467b7ea3e489262faad8be4787235dde`で一致
- `main`は`caf1b055215e7c4da9de098d3088b80d6d796b23`のまま
- PR作成・mergeは未実施

`git remote -v`:

```text
origin   https://github.com/Bioinfo-Rafael/RobotCompetition.git (fetch)
origin   https://github.com/Bioinfo-Rafael/RobotCompetition.git (push)
upstream https://github.com/matsuolab/PARC2026_pre (fetch)
upstream https://github.com/matsuolab/PARC2026_pre (push)
```

## リモートで次に実行するコマンド

```bash
git clone --branch feat/smolvla-baseline --single-branch \
  https://github.com/Bioinfo-Rafael/RobotCompetition.git
cd RobotCompetition

nvidia-smi
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r training/requirements-train.txt
```

Full training:

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml \
  --output-dir outputs/smolvla_libero_plus_spatial_lora \
  --save-frequency 500
```

Submission作成:

```bash
python scripts/build_submission.py \
  --source submissions/smolvla_baseline \
  --model-path outputs/smolvla_libero_plus_spatial_lora_merged \
  --output dist/smolvla_baseline.zip
```

競技評価環境は学習環境と分離し、必要になった段階で`bash setup.sh`、`source env.sh`を実行してください。次の優先確認は、最終NVIDIA環境でのCUDAサーバー起動、cold/warm latency・VRAM計測、短いTrack 1ロールアウトです。

## 再現可能なrollout diagnostics環境

macOSを含むローカル環境では、policy serverとevaluatorを分離したLinux container smokeを
1コマンドで実行できる。evaluatorはprivate prefixに構築したMesa 24.3.4 OSMesaを使用し、
hostのMesa/NVIDIAライブラリや学習環境を変更しない。

```bash
make diagnostics-local-smoke
```

rendererのみの確認、native Linuxでの専用`.parc-eval`構築、実SmolVLA serverへの接続、
container build/runの詳細は
[ローカル評価環境ガイド](docs/LOCAL_EVALUATION.md)を参照すること。
