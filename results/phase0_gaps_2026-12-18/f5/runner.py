"""F5 batching sweep on a Colab VM with nvidia-smi clock/power logging.

Usage: python runner.py LABEL CU_PER_HOUR N CKPT MODE [MODE ...]
  CKPT  pretrained | twi
  MODE  bucketed | nobucket   (run in the order given)
Writes /content/f5fix/out_LABEL/{f5/...json, smi.csv, run.log} and, when all modes finish,
out_LABEL.tar.gz (one file, because `colab download` cannot fetch a folder)."""
import os, subprocess, sys, time

label, cu, n, ckpt, modes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
W = "/content/f5fix"
out = f"{W}/out_{label}"
os.makedirs(out, exist_ok=True)
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw,power.limit,temperature.gpu,"
                        "utilization.gpu,clocks_throttle_reasons.active", "--format=csv", "-lms", "500"],
                       stdout=open(f"{out}/smi.csv", "a"), stderr=subprocess.STDOUT)
log = open(f"{out}/run.log", "a")
base = [sys.executable, f"{W}/scripts/phase0_checks.py", "f5", "--out", out, "--exact-out",
        "--f5-batch-sizes", "1", "2", "4", "8", "16", "--f5-sweep-n", n, "--f5-clone-n", "1",
        "--cu-per-hour", cu, "--f5-ckpts", ckpt]
for mode in modes:
    extra = ["--f5-no-bucket"] if mode == "nobucket" else []
    log.write(f"{time.time():.1f} START {ckpt} {mode}\n"); log.flush()
    p = subprocess.Popen(base + extra, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1"})
    for line in p.stdout:
        log.write(f"{time.time():.1f} {line}"); log.flush()
    log.write(f"{time.time():.1f} EXIT {p.wait()} {ckpt} {mode}\n"); log.flush()
smi.terminate()
log.write(f"{time.time():.1f} ALLDONE {ckpt}\n"); log.flush()
subprocess.run(["tar", "--exclude=*.wav", "-czf", f"{W}/out_{label}.tar.gz", "-C", W, f"out_{label}"], check=False)
