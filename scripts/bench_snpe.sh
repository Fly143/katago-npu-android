#!/system/bin/sh
# bench_snpe.sh -- 在 SM8550/SM8850 上跑 DLC 基准（已踩平所有坑的版本）
#
# 【调试工具，非量化方案】—— 用于验证 DLC 能否加载、测 nnEvals/s。
# 量化产物用 scripts/build_full18.py 生成。
#
# 用法：
#   su 0 sh bench_snpe.sh <model.bin.gz> [visits] [threads]
#
# 关键点（详见 docs/Pitfalls.md 的「SNPE 版本不匹配」一节）：
#   1. SNPE 库必须用 kata7/snpe251（27MB）。bench/snpe 那个 18MB 的是 2.39，
#      DlContainer_OpenBuffer 直接 FAIL。
#   2. hexagon skel 用 bench/hexagon（符号链接到 App 的 hexagon）。
#   3. 引擎的 ADSP_LIBRARY_PATH 会被覆盖成 ;/system/lib/rfsa/adsp;...;/dsp，
#      但 bench/hexagon 里有全套 skel，所以仍然能起来。

B=/data/local/tmp/bench
MODEL=${1:-t8p.bin.gz}
VISITS=${2:-200}
THREADS=${3:-4}

cd "$B" || exit 1
export LD_LIBRARY_PATH=/data/local/tmp/kata7/snpe251:$B/hexagon:/system/lib64:/vendor/lib64
export ADSP_LIBRARY_PATH=$B/hexagon:/vendor/lib/rfsa/adsp:/vendor/dsp/cdsp

./eng8 benchmark -model "$MODEL" -config g.cfg -v "$VISITS" -t "$THREADS" 2>&1 \
  | grep -aE "nnEvals/s = |Build ->|DlContainer_OpenBuffer|No backend|policy tensor|rror"
