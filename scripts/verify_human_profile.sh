#!/system/bin/sh
# verify_human_profile.sh -- does humanSLProfile actually change the policy?
#
# Mechanism under test: the human-SL net takes SGF metadata as input (InputMeta,
# 192 channels). NNEvaluator::fillRowBufs encodes the profile's ranks into that
# buffer, so rank_9d and rank_15k present the SAME board with DIFFERENT input
# activations -> different raw policy. kata-raw-human-nn dumps that policy with
# no search involved, so any difference is the profile and nothing else.
#
# Control: kata-raw-nn (normal net) must be identical across profiles, proving
# the profile is not leaking into the normal evaluator.

APP=/data/data/com.wenqiugo.app/files/app
# Resolve from the package itself: the /data/app/~~HASH== directory changes on
# every reinstall, so a hardcoded path breaks as soon as the APK is updated.
APK=$(pm path com.wenqiugo.app | head -1 | sed 's/package://')
LIB=$(dirname "$APK")/lib/arm64
cd "$APP" || exit 1
export LD_LIBRARY_PATH="$LIB:/system/lib64:/system/vendor/lib64:/vendor/lib64"
export ADSP_LIBRARY_PATH="$LIB;$LIB;$APP/hexagon;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
export KATAGO_HEXAGON_DIR="$APP/hexagon"
export HOME="$APP"

{
  echo "version"
  echo "kata-set-rules chinese"
  # A real fuseki, so rank-dependent opening preferences have room to differ.
  echo "play b D4"
  echo "play w Q16"
  echo "play b K16"
  echo "play w D16"
  echo "play b Q4"
  echo "play w K4"

  echo "kata-set-param humanSLProfile rank_9d"
  echo "kata-raw-human-nn all"
  echo "kata-raw-nn all"

  echo "kata-set-param humanSLProfile rank_5k"
  echo "kata-raw-human-nn all"

  echo "kata-set-param humanSLProfile rank_15k"
  echo "kata-raw-human-nn all"

  echo "quit"
} | "$LIB/libkatago.so" gtp \
  -model models/npu.bin.gz \
  -human-model /data/local/tmp/hv0_v2.bin.gz \
  -config gtp.cfg 2>&1
echo "=== EXIT $? ==="
