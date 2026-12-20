#!/bin/bash
# Usage (local, Colab CLI): bash provision_a100_first.sh [SESSION]   (default session name: synth)
# A100 first; two retries 90 s apart; then L4. Records the choice and reason in gpu_choice.log.
# Before running: check `colab sessions` and the project Board, since agents share one Colab login.
C=/home/cognitrix/.local/share/uv/tools/google-colab-cli/bin/colab
S=${1:-synth}
LOG=$(dirname "$0")/../gpu_choice.log
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
for try in 1 2 3; do
  if $C new -s "$S" --gpu A100; then note "session $S: A100 (try $try)"; exit 0; fi
  note "A100 refused (try $try)"; $C stop -s "$S" >/dev/null 2>&1; [ $try != 3 ] && sleep 90
done
# A 503 on A100 can leave a stray CPU assignment (0.26 CU/h): stop it before asking for the L4.
$C sessions; $C stop -s "$S" 2>/dev/null
if $C new -s "$S" --gpu L4; then note "session $S: L4 (A100 refused 3 times)"; exit 0; fi
note "L4 refused too; no session"; exit 1
