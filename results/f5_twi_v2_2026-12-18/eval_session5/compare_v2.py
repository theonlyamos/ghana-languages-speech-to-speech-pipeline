"""Twi F5 intelligibility across runs: old ref (stripped), new ref at speed 1.0, and new ref at slower speeds.
One table (WER, CER, by-length rows, mean synth/real duration, trailing silence, RTF), then paired per-sentence
sign tests of each run against the speed-1.0 run and against the old run.

Usage: python compare_speeds.py NAME=INTEL_DIR [NAME=INTEL_DIR ...] > comparison.md
The first two are the baselines: old (stripped ref) and new ref at speed 1.0."""
import csv, json, statistics as st, sys
from math import comb
from pathlib import Path
import jiwer

runs = []
for arg in sys.argv[1:]:
    name, d = arg.split("=", 1)
    d = Path(d)
    rows = {r["k"]: r for r in csv.DictReader(open(d / "per_sentence.csv", encoding="utf-8"))}
    runs.append((name, rows, json.loads((d / "summary.json").read_text(encoding="utf-8"))))
base = runs[0][1]
for name, rows, _ in runs[1:]:
    assert rows.keys() == base.keys() and all(rows[k]["text"] == base[k]["text"] for k in base), f"{name}: texts differ"
ok = [k for k in base if all(r[k]["status"] == "ok" for _, r, _ in runs) and base[k]["ref_n"]]


def corpus(rows, ks, kind="synth"):
    refs = [rows[k]["ref_n"] for k in ks]
    hyps = [rows[k][f"hyp_{kind}_n"] for k in ks]
    return 100 * jiwer.wer(refs, hyps), 100 * jiwer.cer(refs, hyps)


buckets = [("80-140", 80, 140), (">=140", 140, 10**9)]
bks = {b: [k for k in ok if lo <= int(base[k]["chars"]) < hi] for b, lo, hi in buckets}
print(f"n paired = {len(ok)} ({', '.join(f'{b} chars: {len(v)}' for b, v in bks.items())}); seed 1, NFE 32, B 1, "
      f"griot-nano-1, compare_asr.normalize\n")
for name, _, s in runs:
    print(f"- {name}: ckpt `{Path(s['ckpt_loaded']).name}`, speed {s.get('speed', 1.0)}, GPU {s.get('gpu')}, ref_text {s['ref_text']!r}")
hdr = ("| run | WER | CER | WER 80-140 | CER 80-140 | WER >=140 | CER >=140 | mean synth/real dur | "
       "trailing silence s | RTF (B=1) | synth audio s |")
print("\n" + hdr + "\n" + "|---" * (hdr.count("|") - 1) + "|")
for name, rows, s in runs:
    w, c = corpus(rows, ok)
    cells = [f"{w:.1f}", f"{c:.1f}"]
    for b, _, _ in buckets:
        bw, bc = corpus(rows, bks[b]); cells += [f"{bw:.1f}", f"{bc:.1f}"]
    ratio = st.mean(float(rows[k]["synth_secs"]) / float(rows[k]["real_secs"]) for k in ok)
    trail = st.mean(float(rows[k]["trailing_silence_secs"]) for k in ok)
    cells += [f"{ratio:.3f}", f"{trail:.2f}", f"{s['rtf']:.3f}", f"{s['synth_audio_secs']:.0f}"]
    print(f"| {name} | " + " | ".join(cells) + " |")
rw, rc = corpus(base, ok, "real")
cells = [f"{rw:.1f}", f"{rc:.1f}"]
for b, _, _ in buckets:
    bw, bc = corpus(base, bks[b], "real"); cells += [f"{bw:.1f}", f"{bc:.1f}"]
print("| real recordings (ceiling) | " + " | ".join(cells) + " | 1.000 | | | |")


def sign_p(d):
    nz = [x for x in d if abs(x) > 1e-9]
    n, kb = len(nz), sum(x < 0 for x in nz)
    return kb, n - kb, (min(1.0, 2 * sum(comb(n, i) for i in range(min(kb, n - kb) + 1)) / 2 ** n) if n else 1.0)


print("\nPaired per-sentence sign tests (run - baseline; better = lower; ties dropped; exact two-sided binomial):\n")
print("| run | vs | metric | better | same | worse | mean diff (pts) | median diff | p |\n|---|---|---|---|---|---|---|---|---|")
for bi in (1, 0):
    bname, brows, _ = runs[bi]
    for name, rows, _ in runs:
        if name == bname or (bi == 1 and name == runs[0][0]):
            continue
        for m in ("wer_synth", "cer_synth"):
            d = [float(rows[k][m]) - float(brows[k][m]) for k in ok]
            kb, kw, p = sign_p(d)
            same = len(d) - kb - kw
            print(f"| {name} | {bname} | {m.split('_')[0].upper()} | {kb} | {same} | {kw} | {st.mean(d):+.2f} | "
                  f"{st.median(d):+.2f} | {p:.3g} |")
