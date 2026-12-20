#!/bin/bash
# On the VM, before/while Drive is mounted: unpack code (commit 1fd7110), install deps, cache NLLB-1.3B,
# build the MT data locally and check its sha256 against the committed manifest. Log: /content/setup.log
exec >> /content/setup.log 2>&1
st() { echo "STAGE $1 $(date -u +%T)"; }
st unpack; mkdir -p /content/ghana && cd /content/ghana && tar -xf /content/up/code.tar; echo UNPACK $?
nohup nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 60 >> /content/smi.csv 2>/dev/null &
st pip; python -m pip -q install sacrebleu==2.4.3 sentencepiece pyarrow; echo PIP $?
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
st model; python -c "
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
AutoTokenizer.from_pretrained('facebook/nllb-200-1.3B'); AutoModelForSeq2SeqLM.from_pretrained('facebook/nllb-200-1.3B'); print('model cached')"; echo MODEL $?
st data; python scripts/mt_data.py build --cache /content/mt_dl --out /content/mt_data; echo DATA $?
python - <<'PY'
import json, hashlib
c = json.load(open("/content/ghana/results/mt_prep_2026-12-19/manifest.json"))
for s in ("train", "val"):
    h = hashlib.sha256(open(f"/content/mt_data/{s}.tsv", "rb").read()).hexdigest()
    print(f"SHA {s} built={h} committed={c[s + '_sha256']} match={h == c[s + '_sha256']}")
PY
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
st done
