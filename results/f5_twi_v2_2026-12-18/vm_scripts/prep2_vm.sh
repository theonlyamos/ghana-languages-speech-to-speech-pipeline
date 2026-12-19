#!/bin/bash
# Rerun of prep_vm.sh from the tests stage with the fixed restore rule (BibleTTS audio already resampled).
cd /content/ghana
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
st() { echo "STAGE $1 $(date +%s)"; }
st tests; python tests/test_train_tts_f5.py; echo TESTS_EXIT $?
st prepare; python scripts/train_tts_f5.py prepare --name twi_v2 --input /content/src \
  --bibletts-text-from /content/vpl/twiasante_vpl.txt --bibletts-unmatched drop --copy-folder-audio \
  --vocab-from /content/old_vocab.txt --source waxal_twi --source loud_lounge --source twi_multispeaker \
  --out /content/data/f5_twi_v2; echo PREPARE_EXIT $?
st prune; python /content/vm/prune.py /content/data/f5_twi_v2; echo PRUNE_EXIT $?
st tar; mkdir -p /content/drive/MyDrive/ghana_f5/data && tar -cf /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar.tmp -C /content/data f5_twi_v2 \
  && mv /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar.tmp /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar; echo TAR_EXIT $?
ls -la /content/drive/MyDrive/ghana_f5/data/
st done
