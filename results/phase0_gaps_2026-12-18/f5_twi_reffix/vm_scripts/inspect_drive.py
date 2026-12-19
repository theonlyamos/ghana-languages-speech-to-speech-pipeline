"""Part A read-only inspection of the Twi F5 voice folder and its training data on Drive."""
import json, os, re, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/ghana_f5")
TWI = ROOT / "models/tts_f5/twi"
OPEN = set("ɛɔƐƆ")

print("== tree (depth 4, no wavs)")
for dp, dns, fns in os.walk(ROOT):
    d = Path(dp)
    depth = len(d.relative_to(ROOT).parts)
    if depth > 4:
        dns[:] = []; continue
    dns[:] = [x for x in dns if x not in ("wavs",)]
    small = [f for f in fns if not f.endswith((".flac", ".wav"))][:25]
    nwav = sum(f.endswith((".flac", ".wav")) for f in fns)
    print(f"{d} : {small} (+{nwav} audio)" if nwav else f"{d} : {small}")

print("== sources.json"); print((TWI / "sources.json").read_text(encoding="utf-8"))
rt = (TWI / "ref.txt").read_bytes()
print("== ref.txt bytes", len(rt), repr(rt.decode("utf-8")))
print("non-ascii:", sorted({f"U+{ord(c):04X}" for c in rt.decode('utf-8') if ord(c) > 127}))
import soundfile as sf
info = sf.info(str(TWI / "ref.wav")); print("ref.wav", info.samplerate, info.frames / info.samplerate, "s")
v = (TWI / "vocab.txt").read_text(encoding="utf-8").split("\n")
print("vocab has", [c for c in "ɛɔƐƆ" if c in v])
