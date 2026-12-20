#!/bin/bash
# On the VM (via ssh, while Drive is being mounted): unpack the code, install deps, run the unit tests and
# pre-download the public models and the first WAXAL aka train file. Log: /content/setup.log
exec >> /content/setup.log 2>&1
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
st() { echo "STAGE $1 $(date -u +%T)"; }
nohup nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 60 >> /content/smi.csv 2>/dev/null &
st unpack; mkdir -p /content/ghana && cd /content/ghana && tar -xf /content/up/code.tar; echo UNPACK $?
st apt; apt-get -qq install -y espeak-ng > /dev/null; echo APT $?
# Colab is Python 3.13 (20 Dec 2026): kokoro/misaki declare <3.13 and misaki[en] pulls a spacy that will not build.
st pip; python -m pip -q install --only-binary=:all: spacy && \
  python -m pip -q install --no-deps --ignore-requires-python "kokoro>=0.9.4" "misaki>=0.9.4" && \
  python -m pip -q install --prefer-binary num2words phonemizer-fork espeakng-loader loguru addict regex sacrebleu jiwer pyarrow soundfile pytest f5-tts && \
  python -m pip -q install --no-deps spacy-curated-transformers curated-transformers curated-tokenizers; echo PIP $?
st tests; python -m pytest -q tests/test_synth_pairs.py 2>&1 | tail -5
st download; python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download("facebook/mms-1b-all", allow_patterns=["*.json", "model.safetensors*", "adapter.aka.safetensors"])
snapshot_download("facebook/wav2vec2-large-960h-lv60-self", allow_patterns=["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"])
snapshot_download("hexgrad/Kokoro-82M")
print(hf_hub_download("google/WaxalNLP", "data/ASR/aka/aka-train-00000.parquet", repo_type="dataset"))
PY
echo DOWNLOAD $?
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
st done
