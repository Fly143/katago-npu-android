#!/system/bin/sh
# collect_calib.sh -- 在真机上 dump 真实局面，生成量化校准集。
#
# 引擎在 KATAGO_DUMP_INPUTS=<dir> 时会把**实际喂给加速器的字节**逐行落盘
# （cpp/neuralnet/snpebackend.cpp）。每个 eval 一行：
#   spatial_XXXX.raw  [board,board,inCh] float32，NHWC
#   mask_XXXX.raw     [board,board]      float32（1 = 棋盘内）
#   global_XXXX.raw   [19]               float32（完整图模式的原始 global）
#   gembed_XXXX.raw   [cTrunk]           float32（tap 模式的 ginputresult，引擎自动多写一列）
#
# 注意：`dumpCounter` 有上限，单次运行的局面数有限（19 路约 14 组）。
# 要凑够 60 组就换 seed 多跑几轮，再合并目录。
#
# 必须用 root 跑 —— app uid 无法 exec 引擎二进制
# （见 docs/Pitfalls.md「最耗时的一个假象」）。
#
# 用法
# ----
#   sh collect_calib.sh <engine> <model.bin.gz> <replay.gtp> <outdir>
#
#   MODEL_DIR / MODEL_NAME 两种传法等价，后者更省事：
#   MODEL_DIR=/data/local/tmp/mm2 MODEL_NAME=M2-b28c512nbt-...d164645490 \
#       sh collect_calib.sh /data/local/tmp/libkatago_large_boards.so calib50.gtp /data/local/tmp/dump
#
# 可选环境变量：
#   KATAGO_APP        app 数据目录（含 gtp.cfg / hexagon），如
#                     /data/data/com.wenqiugo.app/files/app
#   KATAGO_CFG        katago 配置文件（默认找 $KATAGO_APP/gtp.cfg，再没有就生成最小配置）
#   KATAGO_CFG_EXTRA  追加的配置行
#   NN_MAX=1          50 路 DLC 必须开（等价于 gtpForceMaxNNSize = true）。
#                     不开会报 "SNPE input 'InputMask' expects 2500 elements,
#                     engine has 361"。对 19 路 DLC 不要开。
#   ADSP_DIRS         DSP 搜索路径（默认含 /system 与 /vendor 的 rfsa/adsp）
#   TIMEOUT           秒，默认 1800
#
# 例子（50 路 / M2）
# ----------------
#   adb push calib50.gtp /data/local/tmp/
#   adb shell su -c 'KATAGO_APP=/data/data/com.wenqiugo.app/files/app \
#       MODEL_DIR=/data/local/tmp/mm2 \
#       MODEL_NAME=M2-b28c512nbt-s40190750-d164645490 NN_MAX=1 \
#       sh /data/local/tmp/collect_calib.sh \
#       /data/local/tmp/libkatago_large_boards.so /data/local/tmp/calib50.gtp \
#       /data/local/tmp/dump'
#   adb pull /data/local/tmp/dump ./calib50real
#
# replay 脚本由 scripts/make_calib_gtp.py 生成。
# 采到之后：tap 模式直接可用；完整图模式要先把 global 换成 gembed
# （scripts/make_gembed_calib.py）。

APP="${KATAGO_APP:-}"
ADSP_DIRS="${ADSP_DIRS:-/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp}"
TMO="${TIMEOUT:-1800}"

# 两种调用方式：
#   (A) collect_calib.sh <engine> <model.bin.gz> <gtp> <outdir>
#   (B) MODEL_DIR=.. MODEL_NAME=.. collect_calib.sh <engine> <gtp> <outdir>
if [ -n "$MODEL_NAME" ] && [ $# -eq 3 ]; then
  EX="$1"; GTP="$2"; OUT="$3"; MD="$MODEL_DIR/$MODEL_NAME.bin.gz"
elif [ $# -eq 4 ]; then
  EX="$1"; MD="$2"; GTP="$3"; OUT="$4"
else
  echo "用法: sh collect_calib.sh <engine> [<model.bin.gz>] <replay.gtp> <outdir>" >&2
  exit 2
fi

if [ -z "$MD" ] || [ ! -f "$MD" ]; then
  echo "找不到模型文件: $MD" >&2
  exit 2
fi

rm -rf "$OUT"; mkdir -p "$OUT" || exit 1

# --- 配置文件 -------------------------------------------------------------
# KataGo 必须有 -config。优先用调用方给的；否则找 app 的 gtp.cfg；都没有就
# 生成一份最小配置（全默认值，够跑 gtp 用）。
CFG="${KATAGO_CFG:-}"
if [ -z "$CFG" ] && [ -n "$APP" ] && [ -f "$APP/gtp.cfg" ]; then
  CFG="$APP/gtp.cfg"
fi
if [ -z "$CFG" ]; then
  CFG="$OUT.calib.cfg"
  {
    echo "# 由 collect_calib.sh 生成的最小配置"
    echo "numNNServerThreadsPerModel = 1"
  } > "$CFG"
  echo "（未找到 gtp.cfg，已生成最小配置 $CFG）"
fi

# KATAGO_CFG_EXTRA: 追加的额外配置行
# NN_MAX=1: 等价于 KATAGO_CFG_EXTRA="gtpForceMaxNNSize = true"
#   50 路 DLC **必须**打开：DLC 的 InputMask 是 2500 元素，不打开时引擎按
#   nnXLen=19 喂 361 元素，立刻报
#       SNPE input 'InputMask' expects 2500 elements, engine has 361
#   注意它对 19 路 DLC 是反效果（会把 nnXLen 顶成 50），所以按需开。
if [ -z "$KATAGO_CFG_EXTRA" ] && [ -n "$NN_MAX" ]; then
  KATAGO_CFG_EXTRA="gtpForceMaxNNSize = true"
fi
if [ -n "$KATAGO_CFG_EXTRA" ]; then
  T="${CFG}.extra"
  cp "$CFG" "$T" 2>/dev/null || exit 1
  printf '%s\n' "$KATAGO_CFG_EXTRA" >> "$T"
  CFG="$T"
fi

# --- DSP 库路径 -----------------------------------------------------------
# root 直接跑引擎时，QNN 的 HTP 后端库只在 app 的 native lib 目录里，
# 不加进去 DlContainer_OpenBuffer 会 FAIL（表现为回退 Eigen 然后报找不到 CPU 模型）。
LD="/vendor/lib64:/system/lib64"
if [ -n "$APP" ]; then
  [ -d "$APP/hexagon" ] && LD="$APP/hexagon:$LD"
  PKG=$(echo "$APP" | sed -n 's#^/data/data/\([^/]*\)/.*#\1#p')
  if [ -n "$PKG" ]; then
    APK=$(pm path "$PKG" 2>/dev/null | head -1 | sed 's/package://')
    if [ -n "$APK" ]; then
      LIBDIR=$(dirname "$APK")/lib/arm64
      [ -d "$LIBDIR" ] && LD="$LIBDIR:$LD"
    fi
  fi
  export KATAGO_HEXAGON_DIR="$APP/hexagon"
  export HOME="$APP"
fi

echo "engine : $EX"
echo "model  : $MD"
echo "gtp    : $GTP"
echo "outdir : $OUT"
echo "config : $CFG"

cd "$(dirname "$MD")" || exit 1

LD_LIBRARY_PATH="$LD" ADSP_LIBRARY_PATH="$ADSP_DIRS" \
  KATAGO_DUMP_INPUTS="$OUT" timeout "$TMO" "$EX" gtp -model "$MD" -config "$CFG" < "$GTP"

echo "RC=$?"
echo "spatial files: $(ls "$OUT"/spatial_*.raw 2>/dev/null | wc -l)"
echo "gembed  files: $(ls "$OUT"/gembed_*.raw 2>/dev/null | wc -l)"
