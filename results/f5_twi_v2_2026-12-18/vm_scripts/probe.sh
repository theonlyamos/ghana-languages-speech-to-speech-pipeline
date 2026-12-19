#!/bin/bash
# Usage: bash probe.sh BATCH_FRAMES GRAD_ACCUM SECONDS  Throughput probe: trains twi_v2 into /content/probe_BF
# (no Drive backup), logs tqdm every 20 s, then stops. Log: /content/probe_BF.log
cd /content/ghana
export PYTHONUNBUFFERED=1 TQDM_MININTERVAL=20
O=/content/probe_$1; rm -rf $O
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > $O.smi.csv &
SMI=$!
timeout $3 python scripts/train_tts_f5.py train --name twi_v2 --data /content/data/f5_twi_v2 --out $O \
  --epochs 1 --batch-frames $1 --grad-accum $2 --lr 1e-5 --warmup 300 --ema-beta 0.999 \
  --init-from /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt \
  --save-every 1000000 --keep-checkpoints 0 --workers 8
echo "PROBE_EXIT $? $(date +%s)"; kill $SMI
