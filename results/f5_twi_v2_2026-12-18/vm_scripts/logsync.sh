#!/bin/bash
# Copy the run's logs to Drive every 5 min so a dead session can still be diagnosed (session 3's
# train.log and keepalive.log were lost with its VM). Launch over ssh: setsid nohup bash logsync.sh &
D=/content/drive/MyDrive/ghana_f5/logs/twi_v2_session4
mkdir -p $D
while true; do
  tail -c 20000 /content/train.log > $D/train_tail.log
  cp /content/keepalive.log /content/smi.csv $D/
  date -u +%T > $D/logsync_last.txt
  sleep 300
done
