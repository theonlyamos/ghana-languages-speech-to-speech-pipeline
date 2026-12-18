#!/bin/bash
# Run on the VM: speed 0.85 (required), then 0.70 only if it can start before LATEST_START (epoch s),
# which keeps the session under the CU cap. Usage: bash queue_speeds.sh LATEST_START_EPOCH
cd /content/f5fix
LATEST=$1
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1
for SP in 0.85 0.70; do
  NOW=$(date +%s)
  if [ "$SP" = "0.70" ] && [ "$NOW" -gt "$LATEST" ]; then
    echo "SKIP $SP now=$NOW latest=$LATEST" >> queue.log; continue
  fi
  echo "START $SP $NOW" >> queue.log
  python intelligibility.py /content/f5fix/out_speed/s$SP/intel 220 2.73 $SP > /content/f5fix/out_speed/intel_s$SP.log 2>&1
  echo "EXIT $SP $? $(date +%s)" >> queue.log
done
echo ALLDONE $(date +%s) >> queue.log
