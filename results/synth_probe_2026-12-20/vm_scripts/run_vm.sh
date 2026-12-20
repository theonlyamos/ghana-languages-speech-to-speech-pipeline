#!/bin/bash
# On the VM after setup_vm.sh and the Drive mount:  setsid nohup bash run_vm.sh [N_ITEMS] > /dev/null 2>&1 &
# Stage 5 probe (tw2en) with the fine-tuned NLLB-1.3B and the stage-1 Twi adapter, then a small English
# tts-bench. Models are copied from Drive to local disk first. Output /content/synth_run.out; results are
# copied to MyDrive/ghana_sts/synth/probe/.
N=${1:-150}
D=/content/drive/MyDrive; P=$D/ghana_sts/synth/probe
O=/content/synth_run.out
[ -d $D ] || { echo "Drive is not mounted" >> $O; exit 1; }
cd /content/ghana; export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p $P /content/models
echo "RUN_START $(date -u +%T) uptime=$(cut -d' ' -f1 /proc/uptime)" >> $O
cp -r $D/ghana_sts/mt/run1/final_bf16 /content/models/nllb13b_ft >> $O 2>&1
cp -r $D/ghana_asr/aka_v1/best_adapter /content/models/aka_adapter >> $O 2>&1
ls -la /content/models/* >> $O
echo "PROBE_START $(date -u +%T) uptime=$(cut -d' ' -f1 /proc/uptime)" >> $O
python scripts/synth_pairs.py run --direction tw2en --out /content/synth/tw2en_probe \
  --mt-model /content/models/nllb13b_ft --tw-ctc-adapter-dir /content/models/aka_adapter \
  --voices af_heart am_michael bf_emma bm_george --voices-per-item 3 --match-gender \
  --max-source-files 1 --probe $N >> $O 2>&1
echo "PROBE_EXIT $? $(date -u +%T) uptime=$(cut -d' ' -f1 /proc/uptime)" >> $O
cp -r /content/synth/tw2en_probe/probe-$N $P/ >> $O 2>&1
cp -r /content/synth/tw2en_probe/logs $P/probe_logs >> $O 2>&1
echo "BENCH_START $(date -u +%T)" >> $O
timeout 900 python scripts/synth_pairs.py tts-bench --out /content/synth/tts_bench --engines kokoro f5 \
  --voices af_heart af_bella am_michael am_fenrir bf_emma bm_george --n 8 --save-audio >> $O 2>&1
echo "BENCH_EXIT $? $(date -u +%T) uptime=$(cut -d' ' -f1 /proc/uptime)" >> $O
cp -r /content/synth/tts_bench $P/ >> $O 2>&1
cp $O $P/ 2>/dev/null
echo "RUN_DONE $(date -u +%T)" >> $O
cp $O $P/ 2>/dev/null
