#!/usr/bin/env bash
# CosyVoice 3 streaming speed sweep on a Colab GPU VM (run from the repo root on the VM).
#   bash run_bench.sh setup_a      # torch 2.3.1 venv (the notebook's recipe) + model + English ref
#   bash run_bench.sh setup_b      # torch 2.8 + vLLM 0.11.0 venv (CosyVoice README "vLLM Usage")
#   bash run_bench.sh run OUT TAG VENV [script flags...]
set -euo pipefail
W=${CV_WORK:-/content}
REPO=$W/CosyVoice; MODEL=$W/Fun-CosyVoice3-0.5B-2512; REF=$W/basic_ref_en.wav
CV_COMMIT=${CV_COMMIT:-06becc8476ae40d1cb9afe8143e7311e650a301c}
CU121=https://download.pytorch.org/whl/cu121
UV="python3 -m uv"
common() {
  apt-get -qq install -y sox libsox-dev > /dev/null || true
  python3 -m pip -q install uv
  if [ ! -d "$REPO" ]; then git clone -q --recursive https://github.com/FunAudioLLM/CosyVoice "$REPO"; fi
  git -C "$REPO" checkout -q "$CV_COMMIT" && git -C "$REPO" submodule update -q --init --recursive
  echo "setuptools<81" > $W/cv3_build_constraints.txt
  [ -s "$REF" ] || curl -sfL -o "$REF" https://raw.githubusercontent.com/SWivid/F5-TTS/main/src/f5_tts/infer/examples/basic/basic_ref_en.wav
}
case "$1" in
setup_a)
  common
  [ -x $W/cv3venv/bin/python ] || $UV venv -q -p 3.10 $W/cv3venv
  $UV pip install -q -p $W/cv3venv/bin/python torch==2.3.1 torchaudio==2.3.1 --index-url $CU121
  echo "wetext==0.2.1" > $W/cv3_overrides.txt
  $UV pip install -q -p $W/cv3venv/bin/python --index-strategy unsafe-best-match --extra-index-url $CU121 \
    -b $W/cv3_build_constraints.txt --override $W/cv3_overrides.txt -r $REPO/requirements.txt \
    transformers==4.51.3 onnxruntime-gpu==1.18.0 torch==2.3.1 torchaudio==2.3.1 soundfile huggingface_hub 'setuptools<81'
  [ -f $MODEL/cosyvoice3.yaml ] || $W/cv3venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='$MODEL')"
  ;;
setup_b)
  common
  [ -x $W/cv3vllm/bin/python ] || $UV venv -q -p 3.10 $W/cv3vllm
  # CosyVoice's requirements minus serving/training extras whose pins clash with vLLM 0.11 (torch 2.8).
  grep -Ev '^(deepspeed|gradio|fastapi|fastapi-cli|uvicorn|grpcio|grpcio-tools|tensorboard|pydantic|protobuf|torch|torchaudio|transformers|onnxruntime|onnxruntime-gpu|wetext|numpy|lightning)==' \
    $REPO/requirements.txt | grep -v '^--' > $W/cv3vllm_reqs.txt
  printf 'wetext==0.2.1\ntriton==3.4.0\nnumpy==1.26.4\n' > $W/cv3vllm_overrides.txt
  $UV pip install -q -p $W/cv3vllm/bin/python -b $W/cv3_build_constraints.txt --override $W/cv3vllm_overrides.txt \
    -r $W/cv3vllm_reqs.txt vllm==0.11.0 transformers==4.57.1 numpy==1.26.4 onnxruntime-gpu==1.22.0 soundfile huggingface_hub 'setuptools<81'
  ;;
run)
  OUT=$2; TAG=$3; PY=$W/$4/bin/python; shift 4
  $PY scripts/phase0_cosyvoice3.py --cosyvoice-repo $REPO --model-dir $MODEL --out "$OUT" --exact-out --force \
    --require-cuda --en-ref $REF --en-ref-text "Some call me nature, others call me mother nature." --tag "$TAG" "$@" \
    2>&1 | grep -v -E 'it/s\]|s/it\]' | tail -40
  ;;
esac
