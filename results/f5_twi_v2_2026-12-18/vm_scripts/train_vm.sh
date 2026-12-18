#!/bin/bash
# Usage: bash train_vm.sh EPOCHS BATCH_FRAMES LR EMA_BETA   (log: /content/train.log, GPU log: /content/smi.csv)
cd /content/ghana
export PYTHONUNBUFFERED=1 TQDM_MININTERVAL=60
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv -l 60 > /content/smi.csv &
echo "START $(date +%s) $*"
python scripts/train_tts_f5.py train --name twi_v2 --data /content/data/f5_twi_v2 \
  --epochs $1 --batch-frames $2 --grad-accum 1 --lr $3 --warmup 300 --ema-beta $4 \
  --init-from /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt \
  --backup-dir /content/drive/MyDrive/ghana_f5/models/tts_f5/twi_v2 --backup-every 30 \
  --save-every 1000 --keep-checkpoints 0 --workers 8
echo "TRAIN_EXIT $? $(date +%s)"
