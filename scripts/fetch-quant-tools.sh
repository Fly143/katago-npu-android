#!/usr/bin/env bash
# 拉取模型转换与量化工具。
#
# 两条路线的产出工具都是官方公开的，不需要账号：
#   .tflite (int8)  -> AI Edge Quantizer (PyPI, Apache-2.0, 纯 Python)
#   .dlc            -> QAIRT 的 snpe-tflite-to-dlc / snpe-dlc-quantize (仅 Linux x86_64)
#
# 单独用：
#   scripts/fetch-quant-tools.sh quantizer       # 只装 Python 量化器
#   scripts/fetch-quant-tools.sh qairt           # 只下 QAIRT
#   scripts/fetch-quant-tools.sh qairt 2.46.0.251104
#
# QAIRT 版本要和你手上 .tflite 的 flatbuffer 对齐（`Context binary SDK version`），
# 版本不一致运行期会告警甚至编译失败。默认 2.47.0，与 v2.47.0 导出的模型匹配。

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

# 匿名直链。HEAD 会被 S3 拒(403)，用 GET 下，不要改成 -I 探测。
QAIRT_BASE="https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All"
QAIRT_VERSION="${2:-2.47.0.260601}"
DEST="${QAIRT_DIR:-$ROOT/third_party}"

usage() {
  cat <<'EOF'
用法: scripts/fetch-quant-tools.sh <目标> [QAIRT 版本]
  quantizer   装 AI Edge Quantizer 到 $VENV_DIR(默认 third_party/venv-quant)
  qairt       下 QAIRT SDK 到 $DEST
  all         两个都做(默认)
环境变量: VENV_DIR, QAIRT_DIR, QAIRT_VERSION
EOF
}

fetch_quantizer() {
  local venv="${VENV_DIR:-$DEST/venv-quant}"
  local py="${PYTHON:-}"
  if [ -z "$py" ]; then
    for c in python3.11 python3.12 python3; do
      if command -v "$c" >/dev/null 2>&1; then py="$c"; break; fi
    done
  fi
  [ -n "$py" ] || { echo "找不到 python3.11/3.12/3" >&2; return 1; }

  # ai-edge-quantizer 拉 ai-edge-litert，轮子较大；已装好就直接跳过。
  if [ ! -x "$venv/bin/python" ] && [ ! -x "$venv/Scripts/python.exe" ]; then
    echo "==> 建 venv: $venv ($py)"
    "$py" -m venv "$venv"
  fi
  local vpy="$venv/bin/python"
  [ -x "$vpy" ] || vpy="$venv/Scripts/python.exe"

  if "$vpy" -c 'import ai_edge_quantizer' >/dev/null 2>&1; then
    echo "==> ai-edge-quantizer 已装好: $vpy"
  else
    echo "==> 安装 ai-edge-quantizer"
    "$vpy" -m pip install --upgrade pip -i "${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
    "$vpy" -m pip install ai-edge-quantizer -i "${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  fi
  "$vpy" -c 'import ai_edge_quantizer as q; print("ai_edge_quantizer", getattr(q, "__version__", "?"))'
}

fetch_qairt() {
  mkdir -p "$DEST"
  local zip="$DEST/qairt-$QAIRT_VERSION.zip"
  local url="$QAIRT_BASE/$QAIRT_VERSION/v$QAIRT_VERSION.zip"

  if [ -d "$DEST/qairt-$QAIRT_VERSION" ]; then
    echo "==> 已解压: $DEST/qairt-$QAIRT_VERSION"
  else
    if [ ! -s "$zip" ]; then
      echo "==> 下载 $url"
      # -C - 断点续传；不带 -I，HEAD 会被拒。
      curl -fL --retry 3 -C - -o "$zip" "$url"
    fi
    echo "==> 解压 $zip"
    local tmp="$DEST/.qairt-unpack"
    rm -rf "$tmp"; mkdir -p "$tmp"
    case "$zip" in
      *.zip) unzip -q "$zip" -d "$tmp" ;;
      *.tar.gz) tar -xzf "$zip" -C "$tmp" ;;
    esac
    local inner
    inner="$(find "$tmp" -maxdepth 1 -mindepth 1 -type d | head -1)"
    mv "$inner" "$DEST/qairt-$QAIRT_VERSION"
    rm -rf "$tmp"
  fi

  echo "==> 转换器位置"
  find "$DEST/qairt-$QAIRT_VERSION" -maxdepth 3 -name 'snpe-tflite-to-dlc*' \
    -o -maxdepth 3 -name 'snpe-dlc-quantize*' -o -maxdepth 3 -name 'qnn-onnx-converter*' \
    | sed 's/^/    /'
  echo
  echo "提示: 这些是 Linux x86_64 程序。Windows 上用 WSL，或走 QIDK 的 qairt_docker。"
}

case "${1:-all}" in
  quantizer) fetch_quantizer ;;
  qairt) fetch_qairt ;;
  all) fetch_quantizer; echo; fetch_qairt ;;
  -h|--help|help) usage ;;
  *) echo "未知目标: $1" >&2; usage; exit 1 ;;
esac