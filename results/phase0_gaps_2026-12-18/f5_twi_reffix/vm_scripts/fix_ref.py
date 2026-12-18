import re, shutil, unicodedata
from pathlib import Path
d = Path("/content/drive/MyDrive/ghana_f5/models/tts_f5/twi")
old = (d / "ref.txt").read_text(encoding="utf-8")
verse = "Ɔfrɛɛ Israel nyinaa, asahene ne asraadɔm ntuanofoɔ, atemmufoɔ, amanyɛ ne mmusua ntuanofoɔ nyinaa."
new = unicodedata.normalize("NFC", " ".join(re.sub(r"[^\w\s]", " ", verse).split()))
bibletts_rule = " ".join(re.sub(r"[^A-Za-z0-9 ]", " ", new).split())
deleted = "".join(c for c in new if c not in "ɛɔƐƆ")
print("old     :", repr(old)); print("new     :", repr(new))
print("rule ok :", bibletts_rule == old, "| plain-delete ok:", deleted == old, repr(deleted))
assert bibletts_rule == old
bk = d / "ref.txt.stripped_2026-12-18"
if not bk.exists(): shutil.copyfile(d / "ref.txt", bk)
assert bk.read_text(encoding="utf-8") == old
tmp = d / "ref.txt.tmp"; tmp.write_bytes(new.encode("utf-8")); tmp.replace(d / "ref.txt")
print("written :", repr((d / "ref.txt").read_text(encoding="utf-8")), "| backup:", repr(bk.read_text(encoding="utf-8")))
