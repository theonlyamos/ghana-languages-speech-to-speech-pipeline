#!/bin/bash
# Copies VM-only logs to Drive every 5 min so a reclaimed session still leaves them. setsid nohup bash logsync.sh &
D=/content/drive/MyDrive/ghana_sts/mt/vm_logs; mkdir -p $D
while true; do
  for f in /content/mt_probe.out /content/mt_full.out /content/keepalive.log /content/smi.csv /content/setup.log; do
    [ -f $f ] && tail -c 200000 $f > $D/$(basename $f)
  done
  date -u +%T > $D/logsync_last.txt
  sleep 300
done
