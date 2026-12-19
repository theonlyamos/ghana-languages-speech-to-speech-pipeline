#!/bin/bash
# Usage (on the VM, after setup_vm.sh and the Drive mount): bash run_vm.sh baseline|probe|full [CU_CAP] [SOURCES]
#   baseline  unmodified mms-1b-all + aka adapter on the WAXAL aka test split
#   probe     100 updates, then probe_projection.json (GPU hours, CU)
#   full      resumes from the probe checkpoint and trains to the end, then the final test eval
# Launch detached so an ssh drop does not kill it:  setsid nohup bash run_vm.sh full 40 > /dev/null 2>&1 &
# Log: /content/asr_aka/stdout.log (+ train.log, events.jsonl, smi.csv), synced to Drive every 5 min.
MODE=$1; CAP=${2:-40}; SOURCES=${3:-waxal}
OUT=/content/asr_aka; SYNC=/content/drive/MyDrive/ghana_asr/aka_v1
mkdir -p $OUT; cd /content/ghana
[ -d /content/drive/MyDrive ] || { echo "Drive is not mounted" | tee -a $OUT/stdout.log; exit 1; }
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
case "$GPU" in *A100*) RATE=9.6 ;; *L4*) RATE=2.73 ;; *) RATE=0 ;; esac
# CU already spent in this session (setup, baseline, probe): VM uptime x rate.
SPENT=$(awk -v r=$RATE '{printf "%.2f", $1 / 3600 * r}' /proc/uptime)
echo "RUN_START $MODE $(date +%s) gpu=$GPU rate=$RATE spent_before=$SPENT cap=$CAP" >> $OUT/stdout.log
C="--out $OUT --sync-dir $SYNC --cache /content/asr_cache"
T="--sources $SOURCES --cu-cap $CAP --cu-spent-before $SPENT"
case $MODE in
  baseline) python scripts/train_asr_mms.py eval $C >> $OUT/stdout.log 2>&1 ;;
  probe)    python scripts/train_asr_mms.py train $C $T --probe >> $OUT/stdout.log 2>&1 ;;
  full)     python scripts/train_asr_mms.py train $C $T --resume >> $OUT/stdout.log 2>&1 ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
RC=$?
cp $OUT/stdout.log $SYNC/logs/stdout.log 2>/dev/null
echo "RUN_EXIT $MODE $RC $(date +%s)" | tee -a $OUT/stdout.log
