#!/bin/bash
# Usage on the VM: setsid nohup bash run_mt.sh probe|full [extra trainer args] > /dev/null 2>&1 &
# Output: /content/mt_<mode>.out ; the trainer mirrors train.log/status.json to Drive itself.
MODE=$1; shift
D=/content/drive/MyDrive/ghana_sts/mt
[ -d /content/drive/MyDrive ] || { echo "Drive is not mounted" >> /content/mt_$MODE.out; exit 1; }
cd /content/ghana; export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
echo "RUN_START $MODE $(date -u +%T) extra=$*" >> /content/mt_$MODE.out
case $MODE in
  probe) python scripts/train_mt_nllb.py --mode probe --data $D/data --out $D/probe --cu-cap 6 --backup-minutes 30 "$@" >> /content/mt_probe.out 2>&1 ;;
  full)  python scripts/train_mt_nllb.py --mode full --data $D/data --out $D/run1 --cu-cap 45 --baseline-eval --backup-minutes 30 "$@" >> /content/mt_full.out 2>&1 ;;
  *) echo "unknown mode"; exit 2 ;;
esac
RC=$?
echo "TRAIN_EXIT $MODE $RC $(date -u +%T)" >> /content/mt_$MODE.out
cp /content/mt_$MODE.out $D/vm_logs/ 2>/dev/null
