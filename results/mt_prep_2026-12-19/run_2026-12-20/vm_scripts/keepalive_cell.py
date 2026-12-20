# Kernel keep-alive for long ssh-launched jobs. Run with `colab exec -s train -f keepalive_cell.py --timeout 20`:
# the local client gives up after 20 s, but the cell keeps running and the kernel stays BUSY. Two L4
# sessions died with an IDLE kernel (training ran via ssh) 35-60 min after the last kernel contact.
# Heartbeat every 5 min to /content/keepalive.log. Exits when /content/keepalive.stop exists, or
# 90 min after train.log shows TRAIN_EXIT (time to run eval_vm.sh), or after 12 h.
import os, time
LOG, STOP, TRAIN = "/content/keepalive.log", "/content/keepalive.stop", "/content/train.log"
print("keepalive started", flush=True)
t0, done_at = time.time(), None
while time.time() - t0 < 12 * 3600 and not os.path.exists(STOP):
    if done_at is None and os.path.exists(TRAIN) and "TRAIN_EXIT" in open(TRAIN, errors="ignore").read()[-4000:]:
        done_at = time.time()
    if done_at and time.time() - done_at > 90 * 60:
        break
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S", time.gmtime()) + (" train_done" if done_at else "") + "\n")
    time.sleep(300)
with open(LOG, "a") as f:
    f.write(time.strftime("%H:%M:%S", time.gmtime()) + " keepalive exit\n")
