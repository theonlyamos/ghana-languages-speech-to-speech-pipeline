"""F5 batching sweep on a Colab VM: old (input-order) and new (length-bucketed) batching,
with nvidia-smi clock/power logging. Usage: python runner.py LABEL CU_PER_HOUR [N]"""
import subprocess, sys, time, os
label, cu = sys.argv[1], sys.argv[2]
n = sys.argv[3] if len(sys.argv) > 3 else "64"
W = "/content/f5fix"
out = f"{W}/out_{label}"
os.makedirs(out, exist_ok=True)
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active",
                        "--format=csv", "-lms", "500"], stdout=open(f"{out}/smi.csv", "w"), stderr=subprocess.STDOUT)
log = open(f"{out}/run.log", "a")
base = [sys.executable, f"{W}/scripts/phase0_checks.py", "f5", "--out", out, "--exact-out",
        "--f5-batch-sizes", "1", "2", "4", "8", "16", "--f5-sweep-n", n, "--f5-clone-n", "1", "--cu-per-hour", cu, "--f5-ckpts", "pretrained"]
for extra in (["--f5-no-bucket"], []):
    p = subprocess.Popen(base + extra, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1"})
    for line in p.stdout:
        log.write(f"{time.time():.1f} {line}"); log.flush()
    log.write(f"{time.time():.1f} EXIT {p.wait()} {extra}\n"); log.flush()
smi.terminate()
log.write(f"{time.time():.1f} ALLDONE\n"); log.flush()
