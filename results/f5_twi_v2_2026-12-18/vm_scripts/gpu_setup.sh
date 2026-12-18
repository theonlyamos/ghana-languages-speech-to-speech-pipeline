#!/bin/bash
# GPU session setup: deps, tests, dataset from Drive, eval prerequisites. Log: /content/setup.log
cd /content/ghana
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
st() { echo "STAGE $1 $(date +%s)"; }
st pip; python -m pip -q install f5-tts jiwer; echo PIP_EXIT $?
st tests; python tests/test_train_tts_f5.py; echo TESTS_EXIT $?
st wait_drive; while [ ! -f /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar ]; do sleep 20; done
st data; mkdir -p /content/data && tar -xf /content/drive/MyDrive/ghana_f5/data/f5_twi_v2.tar -C /content/data; echo DATA_EXIT $?
du -sh /content/data/f5_twi_v2; ls /content/data/f5_twi_v2
st evalprep; mkdir -p /content/f5fix && ln -sfn /content/ghana/scripts /content/f5fix/scripts && cp /content/vm/intelligibility.py /content/f5fix/
python - <<'PY'
import sys; sys.path.insert(0, "/content/f5fix/scripts")
import phase0_checks as p0
from huggingface_hub import snapshot_download
print(p0.waxal_parquet()); print(snapshot_download("Qlerqly/griot-nano-1"))
PY
echo EVALPREP_EXIT $?
nvidia-smi --query-gpu=name,memory.total --format=csv
st done
