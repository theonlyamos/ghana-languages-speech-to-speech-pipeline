"""Validate how BibleTTS Asante Twi text was derived from Biblica's Open Asante Twi Contemporary Bible
(eBible twiasante VPL) and recover ref.txt. argv: vpl_path ref_txt_path out_json"""
import json, re, sys, unicodedata
from collections import Counter
from pathlib import Path
vpl, ref_path, out = sys.argv[1:4]
verses = {}
for line in open(vpl, encoding="utf-8"):
    m = re.match(r"^(\S+) (\d+):(\d+) (.*)$", line.rstrip("\n"))
    if m: verses[(m[1], int(m[2]), int(m[3]))] = m[4]
OPEN = "ɛɔƐƆ"
def nfc(s): return unicodedata.normalize("NFC", s)
def rule_space(t):  # every char that is not ASCII letter/digit/apostrophe? -> test variants
    return " ".join(re.sub(r"[^A-Za-z0-9 ]", " ", nfc(t)).split())
def rule_delete_open(t):
    return "".join(c for c in nfc(t) if c not in OPEN)
def tts_norm(t): return " ".join(nfc(t).split())
files = sorted(Path("/content/bible").rglob("*.txt"))
res = Counter(); mism = []
for p in files:
    m = re.match(r"(\w+)_(\d+)_Verse_(\d+)$", p.stem)
    if not m: res["bad_name"] += 1; continue
    key = (m[1], int(m[2]), int(m[3]))
    if key not in verses: res["no_verse"] += 1; continue
    bt = tts_norm(p.read_text(encoding="utf-8"))
    v = verses[key]
    res["n"] += 1
    if rule_space(v) == bt: res["match_nonascii_to_space"] += 1
    else:
        mism.append((p.stem, bt[:150], rule_space(v)[:150], v[:150]))
    if " ".join(rule_delete_open(v).split()) == bt: res["match_delete_open_only"] += 1
ref = Path(ref_path).read_text(encoding="utf-8")
hits = [(k, v) for k, v in verses.items() if rule_space(v) == ref.strip()]
bt_hits = [str(p) for p in files if tts_norm(p.read_text(encoding="utf-8")) == ref.strip()]
nonascii = Counter(c for v in verses.values() for c in nfc(v) if ord(c) > 127)
r = {"counts": dict(res), "mismatch_examples": mism[:8], "ref_txt": ref, "vpl_hits": [(" ".join(map(str, k)), v) for k, v in hits],
     "bibletts_files_with_ref_text": bt_hits, "nonascii_chars_in_bible": nonascii.most_common(30)}
json.dump(r, open(out, "w"), ensure_ascii=False, indent=1)
print(json.dumps(r, ensure_ascii=False, indent=1))
