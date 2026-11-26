#!/bin/sh
# Self-contained clean measurement: stage whatever sibling pair exists
# (.dlc for SNPE, .tflite for litert/QNN), guarantee no shadowing hexagon
# dir, run, parse the log THIS run produced.
LIB=$(ls -d /data/app/*/net.kir.baduk_ai*/lib/arm64 | head -1)
APP=/data/data/net.kir.baduk_ai/files/app
D=$APP/snpetest
mkdir -p $D
cp /data/local/tmp/our_dlc_src/20b.bin.gz $D/20b.bin.gz
# stage whichever accelerator sibling was provided; drop the other so the
# dispatch cannot pick a stale one from a previous run
if [ -f /data/local/tmp/our_dlc_src/20b.dlc ]; then
  cp /data/local/tmp/our_dlc_src/20b.dlc $D/20b.dlc
  rm -f $D/20b.tflite
else
  rm -f $D/20b.dlc
fi
if [ -f /data/local/tmp/our_dlc_src/20b.tflite ]; then
  cp /data/local/tmp/our_dlc_src/20b.tflite $D/20b.tflite
  rm -f $D/20b.dlc
else
  rm -f $D/20b.tflite
fi
chmod 644 $D/20b.bin.gz $D/20b.dlc $D/20b.tflite 2>/dev/null
chown u0_a389:u0_a389 $D/20b.bin.gz $D/20b.dlc $D/20b.tflite 2>/dev/null
rm -rf $D/hexagon          # never let a foreign skel shadow the app's
ls -la $D
cd $APP
cat > /data/local/tmp/gtp_time.txt << 'EOF'
protocol_version
name t
boardsize 19
time_settings 0 2 1
genmove b
genmove w
genmove b
genmove w
genmove b
genmove w
genmove b
genmove w
genmove b
genmove w
quit
EOF
t0=$(date +%s)
KATAGO_SNPE_TIME=1 LD_LIBRARY_PATH=$LIB ADSP_LIBRARY_PATH=$APP/hexagon \
  timeout 400 $LIB/libkatago.so gtp -model $D/20b.bin.gz -config $APP/gtp.cfg \
  < /data/local/tmp/gtp_time.txt > /data/local/tmp/clean_out.txt 2>&1
t1=$(date +%s)
echo "wall: $((t1-t0))s moves: $(grep -cE '^= [A-Z][0-9]' /data/local/tmp/clean_out.txt)"
echo "transport_err: $(grep -c 'Failed to create transport' /data/local/tmp/clean_out.txt)"
echo "timing_lines: $(grep -c 'SNPE time:' /data/local/tmp/clean_out.txt)"
grep 'SNPE time:' /data/local/tmp/clean_out.txt | tail -2
LOG=$(ls -t $APP/gtp_logs/*.log | head -1)
echo "log: $LOG  age: $(( $(date +%s) - $(stat -c %Y "$LOG") ))s"
cp "$LOG" /data/local/tmp/clean_log.txt
chmod 644 /data/local/tmp/clean_log.txt
echo "log visits: $(grep -c 'Root visits:' /data/local/tmp/clean_log.txt)"
echo "log rows: $(grep -c 'NN rows:' /data/local/tmp/clean_log.txt)"