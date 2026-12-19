#!/bin/bash
# Usage: bash logsync.sh [DRIVE_LOG_DIR]   (default: ghana_f5/logs/twi_v2_session4)
# Copy the run's logs to Drive every 5 min so a dead session can still be diagnosed (session 3's
# train.log and keepalive.log were lost with its VM). Launch in the background, e.g. over ssh:
# setsid nohup bash logsync.sh &   or from a notebook with subprocess.Popen(..., start_new_session=True).
D=${1:-/content/drive/MyDrive/ghana_f5/logs/twi_v2_session4}
mkdir -p $D
while true; do
  tail -c 20000 /content/train.log > $D/train_tail.log
  for f in /content/keepalive.log /content/smi.csv /content/setup.log /content/ckpt_check.log; do
    [ -f $f ] && cp $f $D/
  done
  date -u +%T > $D/logsync_last.txt
  sleep 300
done
