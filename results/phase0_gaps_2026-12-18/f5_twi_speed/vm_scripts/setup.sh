#!/bin/bash
# Run on the VM after uploading scripts/: same install and pre-downloads as the 18 Dec runs.
set -x
cd /content/f5fix
python -m pip -q install f5-tts jiwer
echo PIP_EXIT $?
python - <<'PY'
import sys; sys.path.insert(0, "/content/f5fix/scripts")
import phase0_checks as p0
from huggingface_hub import snapshot_download
print(p0.waxal_parquet()); print(snapshot_download("Qlerqly/griot-nano-1"))
PY
python -c "import f5_tts, torch, torchaudio; print('f5 ok', torch.__version__, torchaudio.__version__)"
mkdir -p /content/f5fix/out_speed
echo SETUP_DONE
