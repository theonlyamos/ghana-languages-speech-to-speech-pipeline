"""Delete pre-pass FLACs that prepare did not keep, and print the restore summary + 10 restored rows
next to their BibleTTS text. argv: dataset_dir"""
import csv, json, random, sys
from pathlib import Path
d = Path(sys.argv[1])
kept = {l.split("|", 1)[0] for l in open(d / "metadata.csv", encoding="utf-8").read().splitlines()[1:]}
n = 0
for p in (d / "wavs" / "bibletts").glob("*.flac"):
    if p.resolve().as_posix() not in kept:
        p.unlink(); n += 1
print("pruned", n, "unused BibleTTS flacs")
print(json.dumps(json.loads((d / "sources.json").read_text(encoding="utf-8")), indent=1, ensure_ascii=False))
rows = [l.split("|", 1) for l in open(d / "metadata.csv", encoding="utf-8").read().splitlines()[1:] if "/bibletts/" in l]
src = {p.stem: p for p in Path("/content/src").rglob("*.txt")}
random.seed(0)
for a, t in random.sample(rows, min(10, len(rows))):
    stem = Path(a).stem
    print(stem, "\n  BT :", src[stem].read_text(encoding="utf-8").strip()[:160], "\n  NEW:", t[:160])
