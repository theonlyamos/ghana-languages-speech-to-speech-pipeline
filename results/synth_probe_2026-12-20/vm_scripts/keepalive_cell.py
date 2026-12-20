# Kernel keep-alive while the probe runs over ssh. Run with `colab exec -s synth -f keepalive_cell.py --timeout 20`.
# Heartbeat every 5 min to /content/keepalive.log. Exits when /content/keepalive.stop exists, 30 min after
# /content/synth_run.out shows RUN_DONE, or after 3 h.
import os, time
LOG, STOP, RUN = "/content/keepalive.log", "/content/keepalive.stop", "/content/synth_run.out"
print("keepalive started", flush=True)
t0, done_at = time.time(), None
while time.time() - t0 < 3 * 3600 and not os.path.exists(STOP):
    if done_at is None and os.path.exists(RUN) and "RUN_DONE" in open(RUN, errors="ignore").read()[-4000:]:
        done_at = time.time()
    if done_at and time.time() - done_at > 30 * 60:
        break
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S", time.gmtime()) + (" run_done" if done_at else "") + "\n")
    time.sleep(300)
with open(LOG, "a") as f:
    f.write(time.strftime("%H:%M:%S", time.gmtime()) + " keepalive exit\n")
