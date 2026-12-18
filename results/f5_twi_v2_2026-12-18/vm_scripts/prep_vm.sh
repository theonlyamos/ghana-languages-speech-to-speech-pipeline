#!/bin/bash
# CPU session: BibleTTS download + text restore + HF sources -> /content/data/f5_twi_v2 -> tar on Drive.
# Logs to /content/prep.log; each stage prints STAGE <name> <epoch s>.
cd /content/ghana
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
st() { echo "STAGE $1 $(date +%s)"; }
st pip; python -m pip -q install f5-tts; echo PIP_EXIT $?
st tests; python tests/test_train_tts_f5.py; echo TESTS_EXIT $?
st vpl; mkdir -p /content/vpl && curl -sSL -o /content/vpl/v.zip https://ebible.org/Scriptures/twiasante_vpl.zip \
  && python -c "import zipfile; zipfile.ZipFile('/content/vpl/v.zip').extract('twiasante_vpl.txt', '/content/vpl')"; echo VPL_EXIT $?
st bible; mkdir -p /content/src && curl -sSL --retry 5 https://openslr.elda.org/resources/129/asante-twi.tgz | tar -xz -C /content/src; echo BIBLE_EXIT ${PIPESTATUS[0]} ${PIPESTATUS[1]}
find /content/src -name '*.txt' | wc -l; find /content/src -name '*.flac' | wc -l; du -sh /content/src
st prepass; python /content/vm/prepass.py /content/src /content/data/f5_twi_v2/wavs/bibletts 7; echo PREPASS_EXIT $?
st wait_drive; while [ ! -f /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/vocab.txt ]; do sleep 20; done
st inspect; python /content/vm/inspect_old.py; echo INSPECT_EXIT $?
cp /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/vocab.txt /content/old_vocab.txt
st prepare; python scripts/train_tts_f5.py prepare --name twi_v2 --input /content/src \
  --bibletts-text-from /content/vpl/twiasante_vpl.txt --bibletts-unmatched drop --copy-folder-audio \
  --vocab-from /content/old_vocab.txt --source waxal_twi --source loud_lounge --source twi_multispeaker \
  --out /content/data/f5_twi_v2; echo PREPARE_EXIT $?
st prune; python /content/vm/prune.py /content/data/f5_twi_v2; echo PRUNE_EXIT $?
st tar; mkdir -p /content/drive/MyDrive/ghana_f5/data && tar -cf /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar.tmp -C /content/data f5_twi_v2 \
  && mv /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar.tmp /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar; echo TAR_EXIT $?
ls -la /content/drive/MyDrive/ghana_f5/data/
st done
