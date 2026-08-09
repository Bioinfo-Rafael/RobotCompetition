#!/usr/bin/env bash
# 自己評価キットの環境構築（本番採点イメージと同じ手順をローカルに再現する）
#
#   bash setup.sh          # このディレクトリ（キットのルート）で実行
#   source env.sh          # 以後、評価を回すシェルで毎回 source する
#
# やること:
#   1. venv 作成 + 依存インストール（本番と同じピン止めバージョン）
#   2. LIBERO-plus（評価環境）と LIBERO（base assets）の取得
#   3. LIBERO-plus への既知パッチ（__init__.py 追加 / torch.load weights_only）
#   4. タスクアセットのダウンロードと配線（HF assets.zip）
#   5. ~/.libero/config.yaml の生成（既存があれば .bak に退避）
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$PWD"

PY="${PYTHON:-python3.10}"
VENV_DIR="${PARC_EVAL_VENV:-$ROOT/venv}"
EVAL_HOME="${PARC_EVAL_HOME:-$HOME}"
ENV_FILE="${PARC_ENV_FILE:-$ROOT/env.sh}"
LIBERO_PLUS_REVISION="${LIBERO_PLUS_REVISION:-4976dc30028e805ff8094b55501d532c48fec182}"
LIBERO_REVISION="${LIBERO_REVISION:-8f1084e3132a39270c3a13ebe37270a43ece2a01}"
LIBERO_ASSETS_REVISION="${LIBERO_ASSETS_REVISION:-dd2bd61b7d9a6fef1abc52d606e983b41886a149}"

clone_at_revision() {
    local url="$1"
    local destination="$2"
    local revision="$3"

    if [ ! -d "$destination" ]; then
        git init -q "$destination"
        git -C "$destination" remote add origin "$url"
        git -C "$destination" fetch -q --depth 1 origin "$revision"
        git -C "$destination" checkout -q --detach FETCH_HEAD
    fi

    if [ ! -d "$destination/.git" ]; then
        echo "[setup] ERROR: $destination exists but is not a Git checkout" >&2
        exit 1
    fi

    local actual
    actual="$(git -C "$destination" rev-parse HEAD)"
    if [ "$actual" != "$revision" ]; then
        echo "[setup] ERROR: $destination is at $actual; expected $revision" >&2
        echo "[setup] Preserve the checkout and select the expected revision explicitly." >&2
        exit 1
    fi
}

echo "[setup] 1/5 venv + 依存"
if [ ! -d "$VENV_DIR" ]; then
    "$PY" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install -q \
    pip==26.2.1 \
    setuptools==81.0.0 \
    wheel==0.47.0
pip install -q --timeout 120 --retries 10 -r requirements/evaluation-dev.txt

echo "[setup] 2/5 LIBERO-plus / LIBERO の取得"
clone_at_revision \
    https://github.com/sylvestf/LIBERO-plus \
    LIBERO-plus \
    "$LIBERO_PLUS_REVISION"
clone_at_revision \
    https://github.com/Lifelong-Robot-Learning/LIBERO \
    LIBERO \
    "$LIBERO_REVISION"

echo "[setup] 3/5 LIBERO-plus パッチ"
touch LIBERO-plus/libero/__init__.py LIBERO-plus/libero/libero/__init__.py
sed -i 's/torch.load(init_states_path)/torch.load(init_states_path, weights_only=False)/' \
    LIBERO-plus/libero/libero/benchmark/__init__.py || true

echo "[setup] 4/5 アセット"
ASSETS="LIBERO-plus/libero/libero/assets"
if [ "$(ls "$ASSETS"/textures 2>/dev/null | wc -l)" -lt 100 ]; then
    ASSET_ARCHIVE="$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Sylvest/LIBERO-plus','assets.zip',repo_type='dataset',revision='$LIBERO_ASSETS_REVISION'))")"
    unzip -q "$ASSET_ARCHIVE" -d LIBERO-plus/libero/libero
    # assets.zip は作者環境の深いネストパスごと展開されることがあるため対応する
    if [ "$(ls "$ASSETS"/textures 2>/dev/null | wc -l)" -lt 100 ]; then
        rm -rf "$ASSETS"
        NESTED="$(find LIBERO-plus/libero/libero -type d -path '*/assets' -name assets | grep -v '^LIBERO-plus/libero/libero/assets$' | head -1)"
        test -n "$NESTED" && ln -sfn "$(realpath "$NESTED")" "$ASSETS"
    fi
fi
test -e "$ASSETS/scenes/libero_floor_base_style.xml"
echo "[setup]   textures=$(ls "$ASSETS"/textures | wc -l)"

echo "[setup] 5/5 libero 設定"
mkdir -p "$EVAL_HOME/.libero"
if [ -f "$EVAL_HOME/.libero/config.yaml" ]; then
    cp "$EVAL_HOME/.libero/config.yaml" "$EVAL_HOME/.libero/config.yaml.bak"
    echo "[setup]   既存の ~/.libero/config.yaml を config.yaml.bak に退避しました"
fi
cat > "$EVAL_HOME/.libero/config.yaml" <<EOF
benchmark_root: $ROOT/LIBERO-plus/libero/libero
bddl_files: $ROOT/LIBERO-plus/libero/libero/bddl_files
init_states: $ROOT/LIBERO-plus/libero/libero/init_files
datasets: $ROOT/LIBERO-plus/libero/libero/datasets
assets: $ROOT/LIBERO/libero/libero/assets
EOF

cat > "$ENV_FILE" <<EOF
source "$VENV_DIR/bin/activate"
export HOME="$EVAL_HOME"
export PYTHONPATH="$ROOT/LIBERO-plus:$ROOT:$ROOT/compe"
export LIBERO_ROOT="$ROOT/LIBERO-plus"
export PARC_EVAL_PYTHON="$VENV_DIR/bin/python"
EOF

echo "[setup] 動作確認（suite 登録）"
HOME="$EVAL_HOME" PYTHONPATH="$ROOT/LIBERO-plus:$ROOT:$ROOT/compe" \
    python -c "import libero.libero.benchmark; from compe.t1 import register_t1; register_t1(); print('suite 登録 OK')"

echo
echo "セットアップ完了。評価を回すシェルで次を実行してください:"
echo "  source $ENV_FILE"
