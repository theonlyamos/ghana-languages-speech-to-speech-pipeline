#!/bin/bash
# Usage: bash eval_vm.sh SPEED [SPEED...]  Scores /content/ghana/models/tts_f5/twi_v2/model_last.pt with the
# fixed twi ref.wav/ref.txt and the old (identical) vocab. Log: /content/eval.log
set -x
E=/content/twi_v2_eval; mkdir -p $E
T=/content/drive/MyDrive/ghana_f5/models/tts_f5/twi
cp $T/vocab.txt $T/ref.wav $T/ref.txt $E/
ln -f /content/ghana/models/tts_f5/twi_v2/model_last.pt $E/model_last.pt
cd /content/f5fix && mkdir -p /content/f5fix/out_v2
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1
for SP in "$@"; do
  echo "START $SP $(date +%s)"
  python intelligibility.py /content/f5fix/out_v2/s$SP/intel 220 ${CU:-2.73} $SP $E model_last.pt > /content/f5fix/out_v2/intel_s$SP.log 2>&1
  echo "EXIT $SP $? $(date +%s)"
done
echo ALLDONE $(date +%s)
