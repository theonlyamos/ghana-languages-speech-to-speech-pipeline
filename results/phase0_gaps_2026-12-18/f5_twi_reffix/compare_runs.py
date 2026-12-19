"""Old (stripped ref.txt) vs new (fixed ref.txt) Twi F5 intelligibility: corpus WER/CER overall and by
length bucket, paired per-sentence differences, RTF and duration.

Usage: python compare_runs.py OLD_INTEL_DIR NEW_INTEL_DIR > comparison.md"""
import csv, json, sys
from pathlib import Path
import jiwer

old_d, new_d = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda d: {r["k"]: r for r in csv.DictReader(open(d / "per_sentence.csv", encoding="utf-8"))}
old, new = load(old_d), load(new_d)
so, sn = (json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in (old_d, new_d))
assert old.keys() == new.keys(), "different sentence sets"
assert all(old[k]["text"] == new[k]["text"] for k in old), "texts differ"
ok = [k for k in old if old[k]["status"] == "ok" and new[k]["status"] == "ok" and old[k]["ref_n"]]


def corpus(rows, kind):
    refs = [r["ref_n"] for r in rows]
    hyps = [r[f"hyp_{kind}_n"] for r in rows]
    return 100 * jiwer.wer(refs, hyps), 100 * jiwer.cer(refs, hyps)


print(f"ref_text old: {so['ref_text']!r}\nref_text new: {sn['ref_text']!r}\n")
print(f"ckpt old {so['ckpt_loaded']} | new {sn['ckpt_loaded']}; n paired = {len(ok)}; seed {sn['seed']}, NFE {sn['nfe']}, B {sn['batch_size']}\n")
print("| set | n | old WER | new WER | old CER | new CER | real WER | real CER |\n|---|---|---|---|---|---|---|---|")
buckets = [("all", 0, 10**9), ("80-140 chars", 80, 140), (">=140 chars", 140, 10**9)]
for name, lo, hi in buckets:
    ks = [k for k in ok if lo <= int(old[k]["chars"]) < hi]
    if not ks:
        continue
    ow, oc = corpus([old[k] for k in ks], "synth")
    nw, nc = corpus([new[k] for k in ks], "synth")
    rw, rc = corpus([new[k] for k in ks], "real")
    print(f"| {name} | {len(ks)} | {ow:.1f} | {nw:.1f} | {oc:.1f} | {nc:.1f} | {rw:.1f} | {rc:.1f} |")

print("\nPaired per-sentence (new - old):\n\n| metric | improved | same | worsened | mean diff (pts) | median diff |\n|---|---|---|---|---|---|")
import statistics as st
for m in ("wer_synth", "cer_synth"):
    d = [float(new[k][m]) - float(old[k][m]) for k in ok]
    print(f"| {m.split('_')[0].upper()} | {sum(x < -1e-9 for x in d)} | {sum(abs(x) <= 1e-9 for x in d)} | "
          f"{sum(x > 1e-9 for x in d)} | {st.mean(d):+.2f} | {st.median(d):+.2f} |")
# sign test (two-sided, exact binomial) on WER
d = [float(new[k]["wer_synth"]) - float(old[k]["wer_synth"]) for k in ok]
nz = [x for x in d if abs(x) > 1e-9]
from math import comb
kpos = sum(x < 0 for x in nz)
n = len(nz)
p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(kpos, n - kpos) + 1)) / 2 ** n) if n else 1.0
print(f"\nSign test on per-sentence WER (ties dropped): {kpos} better / {n - kpos} worse, two-sided p = {p:.3g}")

dur = lambda rows, key: sum(float(r[key]) for r in rows)
o_rows, n_rows = [old[k] for k in ok], [new[k] for k in ok]
print("\n| run | RTF (B=1) | synth audio s | mean synth s / real s | trailing silence s |\n|---|---|---|---|---|")
for name, s, rows in (("old", so, o_rows), ("new", sn, n_rows)):
    ratio = st.mean(float(r["synth_secs"]) / float(r["real_secs"]) for r in rows)
    print(f"| {name} | {s['rtf']:.3f} | {s['synth_audio_secs']:.0f} | {ratio:.3f} | {s['mean_trailing_silence_secs']:.2f} |")
