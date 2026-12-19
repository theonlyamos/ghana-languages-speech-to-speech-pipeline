# Kernel keep-alive for ssh-launched runs: `colab exec -s asr -f keepalive_cell.py --timeout 20`.
# (From the F5 v2 runs: sessions with an idle kernel died; a busy kernel did not prevent every death,
# so Drive backups + log sync remain the real protection.) Heartbeat every 5 min to
# /content/keepalive.log; exits on /content/keepalive.stop, 30 min after "RUN_EXIT full", or after 12 h.
import os, time
LOG, STOP, RUN = "/content/keepalive.log", "/content/keepalive.stop", "/content/asr_aka/stdout.log"
t0, done_at = time.time(), None
while time.time() - t0 < 12 * 3600 and not os.path.exists(STOP):
    if done_at is None and os.path.exists(RUN) and "RUN_EXIT full" in open(RUN, errors="ignore").read()[-4000:]:
        done_at = time.time()
    if done_at and time.time() - done_at > 30 * 60:
        break
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S", time.gmtime()) + (" run_done" if done_at else "") + "\n")
    time.sleep(300)
