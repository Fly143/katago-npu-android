#!/system/bin/sh
# vhp2.sh -- same probe as verify_human_profile.sh, but against an explicitly
# chosen engine binary. Used to isolate "does the profile reach the net" from
# "is the APK's binary up to date".
#
#   KATAGO_BIN   engine executable (default: /data/local/tmp/libkatago_v2.so)
#   HUMAN_STUB   human-SL stub (.bin.gz) whose sibling .dlc is next to it
#
# Output: one "symmetry 0" block per (profile, command); the policy lines under
# each are compared to see whether rank changes the raw distribution.

APP=/data/data/com.wenqiugo.app/files/app
APK=$(pm path com.wenqiugo.app | head -1 | sed 's/package://')
LIBC=$(dirname "$APK")/lib/arm64
BIN="${KATAGO_BIN:-/data/local/tmp/libkatago_v2.so}"
HSTUB="${HUMAN_STUB:-/data/local/tmp/hv0_v2.bin.gz}"
cd "$APP" || exit 1
export LD_LIBRARY_PATH="$LIBC:$LIBC:/system/lib64:/system/vendor/lib64:/vendor/lib64"
export ADSP_LIBRARY_PATH="$LIBC;$LIBC;$APP/hexagon;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
export KATAGO_HEXAGON_DIR="$APP/hexagon"
export HOME="$APP"

{
  echo "version"
  echo "kata-set-rules chinese"
  echo "play b D4"
  echo "play w Q16"
  echo "play b K16"
  echo "play w D16"
  echo "play b Q4"
  echo "play w K4"

  echo "kata-set-param humanSLProfile rank_9d"
  echo "kata-raw-human-nn 0"
  echo "kata-raw-nn 0"

  echo "kata-set-param humanSLProfile rank_5k"
  echo "kata-raw-human-nn 0"

  echo "kata-set-param humanSLProfile rank_15k"
  echo "kata-raw-human-nn 0"

  echo "kata-set-param humanSLProfile rank_5k"
  echo "kata-raw-nn 0"

  echo "quit"
} | "$BIN" gtp \
  -model models/npu.bin.gz \
  -human-model "$HSTUB" \
  -config gtp.cfg 2>&1
echo "=== EXIT $? ==="
