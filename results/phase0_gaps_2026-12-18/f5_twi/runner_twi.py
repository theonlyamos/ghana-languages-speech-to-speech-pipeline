"""Twi F5 bucketed sweep (B 1 2 4 8, nfe 32, 64 WAXAL sentences) then the intelligibility run,
with nvidia-smi logging. Copy of ../f5/runner.py with the Twi-only settings of this run.

Usage: python runner_twi.py TWI_DIR CU_PER_HOUR N_SWEEP N_INTEL
START lines read "START twi bucketed" so ../f5/analyze.py can window smi.csv (this run logged
"START sweep twi bucketed"; rewrite that line before running analyze.py on its run.log).
Writes /content/f5fix/out_L4twi/{f5/...json, intel/..., smi.csv, run.log} and out_L4twi.tar.gz."""
import os, subprocess, sys, time

twi_dir, cu, n, n_intel = sys.argv[1:5]
W = "/content/f5fix"
out = f"{W}/out_L4twi"
os.makedirs(out, exist_ok=True)
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw,power.limit,temperature.gpu,"
                        "utilization.gpu,clocks_throttle_reasons.active", "--format=csv", "-lms", "500"],
                       stdout=open(f"{out}/smi.csv", "a"), stderr=subprocess.STDOUT)
log = open(f"{out}/run.log", "a")
env = {**os.environ, "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1"}
steps = [("twi bucketed", [sys.executable, f"{W}/scripts/phase0_checks.py", "f5", "--out", out, "--exact-out",
                                 "--f5-batch-sizes", "1", "2", "4", "8", "--f5-sweep-n", n, "--f5-clone-n", "1",
                                 "--cu-per-hour", cu, "--f5-ckpts", "twi", "--f5-twi-dir", twi_dir]),
         ("intel twi", [sys.executable, f"{W}/intelligibility.py", f"{out}/intel", n_intel, cu])]
for name, cmd in steps:
    log.write(f"{time.time():.1f} START {name}\n"); log.flush()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        log.write(f"{time.time():.1f} {line}"); log.flush()
    log.write(f"{time.time():.1f} EXIT {p.wait()} {name}\n"); log.flush()
smi.terminate()
log.write(f"{time.time():.1f} ALLDONE\n"); log.flush()
subprocess.run(["tar", "-czf", f"{W}/out_L4twi.tar.gz", "-C", W, "--exclude=out_L4twi/f5/en_to_twi/*.wav", "out_L4twi"],
               check=False)
