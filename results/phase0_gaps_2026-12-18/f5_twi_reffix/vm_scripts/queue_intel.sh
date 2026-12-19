cd /content/f5fix
A=out_codecs/codecs/nvidia__nemo-nano-codec-22khz-0.6kbps-12.5fps/result.json
B=out_codecs_nemo-nano-codec-22khz-1.89kbps-21.5fps/codecs/nvidia__nemo-nano-codec-22khz-1.89kbps-21.5fps/result.json
C=out_codecs_mimi/codecs/kyutai__mimi/result.json
while [ ! -f $A ] || [ ! -f $B ] || [ ! -f $C ]; do sleep 10; done
sleep 5
echo START $(date +%s) > intel.log
PYTHONUNBUFFERED=1 TQDM_DISABLE=1 python intelligibility.py /content/f5fix/out_reffix/intel 220 2.73 >> intel.log 2>&1
echo INTEL_EXIT $? $(date +%s) >> intel.log
