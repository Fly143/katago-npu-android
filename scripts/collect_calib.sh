#!/system/bin/sh
# collect_calib.sh -- dump real board positions from the device for calibration.
#
# The engine writes the exact bytes it feeds the accelerator when
# KATAGO_DUMP_INPUTS=<dir> is set (see cpp/neuralnet/snpebackend.cpp):
#   spatial_XXXX.raw  [19,19,22] float32, NHWC
#   gembed_XXXX.raw   [1,384,1,1] float32  (b18 global embedding)
#   mask_XXXX.raw     [1,19,19] float32
# Index 0 is the warmup position; real positions start at 0001.
#
# MUST run as root -- the app uid cannot exec the engine binary
# (see docs/Pitfalls.md, "最耗时的一个假象").
#
# Usage (on device):
#   sh collect_calib.sh <engine> <model.bin.gz> <replay.gtp> <outdir>
# Example:
#   sh collect_calib.sh /data/local/tmp/libkatago.so \
#       /data/local/tmp/b18.bin.gz /sdcard/ktcli/calib.gtp /sdcard/calib
#
# Then: adb pull /sdcard/calib ./calib
#
# The replay script is produced by scripts/make_calib_gtp.py from SGF records.

APP=/data/data/net.kir.baduk_ai/files/app
LIB=$(ls -d /data/app/*/net.kir.baduk_ai*/lib/arm64 | head -1)
EX="$1"; MD="$2"; GTP="$3"; OUT="$4"
rm -rf "$OUT"; mkdir -p "$OUT"

# ADSP_LIBRARY_PATH needs the system skel dirs; after a reboot the app's own
# hexagon dir may not match the firmware (see docs/Pitfalls.md).
ADSP="$APP/hexagon;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
LD="$LIB:$APP/hexagon:/vendor/lib64"

cd "$APP" && LD_LIBRARY_PATH="$LD" ADSP_LIBRARY_PATH="$ADSP" \
  KATAGO_DUMP_INPUTS="$OUT" timeout 1800 "$EX" gtp -model "$MD" \
  -config "$APP/gtp.cfg" < "$GTP"

echo "RC=$?"
echo "spatial files: $(ls "$OUT"/spatial_*.raw 2>/dev/null | wc -l)"
