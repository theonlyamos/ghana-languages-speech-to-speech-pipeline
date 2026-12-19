#!/bin/bash
# Usage (on the VM): bash setup_vm.sh [BRANCH]   Log: /content/setup.log (STAGE lines with epoch seconds)
# Clones the repo, installs jiwer, runs the unit tests and pre-downloads the model + WAXAL aka parquet
# files, so the GPU is not idle while Drive is being mounted.
exec >> /content/setup.log 2>&1
BRANCH=${1:-interp-asr-prep}
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
st() { echo "STAGE $1 $(date +%s)"; }
st clone; [ -d /content/ghana/.git ] || git clone --depth 1 --branch "$BRANCH" \
  https://github.com/theonlyamos/ghana-languages-speech-to-speech-pipeline /content/ghana; echo CLONE_EXIT $?
cd /content/ghana
st pip; python -m pip -q install jiwer; echo PIP_EXIT $?
st tests; python -m pytest -q tests/test_train_asr_mms.py; echo TESTS_EXIT $?
st download; python - <<'PY'
import sys; sys.path.insert(0, "scripts")
import train_asr_mms as T
from huggingface_hub import snapshot_download
snapshot_download(T.MODEL_ID, allow_patterns=["*.json", "model.safetensors*", "adapter.aka.safetensors", "adapter.eng.safetensors"])
for split, files in T.WAXAL_FILES.items():
    print(split, T.fetch(T.WAXAL, files))
PY
echo DOWNLOAD_EXIT $?
nvidia-smi --query-gpu=name,memory.total --format=csv
st done
