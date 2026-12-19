"""CPU session, read-only: what the old Twi voice was trained to, and whether F5 can start from it.
Prints the checkpoint's update count and embedding size, vocab coverage of the eBible text's letters,
F5's load_checkpoint source (pretrained_*.pt handling) and Drive free space."""
import inspect, json, os, shutil, sys, unicodedata
from pathlib import Path
import torch
TWI = Path("/content/drive/MyDrive/ghana_f5/models/tts_f5/twi")
for n in ("model_backup_a.pt", "model_backup_b.pt"):
    p = TWI / n
    if p.exists():
        print(n, round(p.stat().st_size / 1e9, 2), "GB", "mtime", p.stat().st_mtime)
ck = torch.load(TWI / "model_backup_b.pt", map_location="cpu", weights_only=True)
print("keys", list(ck))
print("update", ck.get("update"), "step", ck.get("step"))
ema = ck["ema_model_state_dict"]
emb = ema["ema_model.transformer.text_embed.text_embed.weight"]
print("embed", tuple(emb.shape), emb.dtype, "ema step", ema.get("step"))
sch = ck.get("scheduler_state_dict") or {}
print("scheduler", {k: v for k, v in sch.items() if k in ("_milestones", "last_epoch")})
for i, s in enumerate(sch.get("_schedulers", [])):
    print(" sched", i, {k: s.get(k) for k in ("total_iters", "last_epoch")})
vocab = [l[:-1] for l in open(TWI / "vocab.txt", encoding="utf-8")]
print("vocab size", len(vocab), "first", repr(vocab[0]))
for c in "ɛɔƐƆãõ—'\"-();:!?":
    print(" in vocab", repr(c), c in vocab)
print("sources.json", (TWI / "sources.json").read_text(encoding="utf-8"))
import f5_tts.model.trainer as tr
src = inspect.getsource(tr.Trainer.load_checkpoint)
print("load_checkpoint:\n" + src[:3500])
print("f5_tts", __import__("importlib.metadata").metadata.version("f5-tts"))
print("drive", shutil.disk_usage("/content/drive/MyDrive"))
