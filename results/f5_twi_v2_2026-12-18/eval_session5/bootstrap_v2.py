"""Paired bootstrap (10,000 resamples of sentences, seed 0) of the corpus WER/CER difference v2 - baseline,
plus a Wilcoxon signed-rank test on per-sentence differences.
Usage: python bootstrap_v2.py BASE_INTEL_DIR V2_INTEL_DIR"""
import csv, random, sys
from pathlib import Path
import jiwer
from scipy.stats import wilcoxon

b, v = ({r["k"]: r for r in csv.DictReader(open(Path(d) / "per_sentence.csv", encoding="utf-8"))} for d in sys.argv[1:3])
ks = [k for k in b if b[k]["status"] == v[k]["status"] == "ok" and b[k]["ref_n"] and b[k]["text"] == v[k]["text"]]
assert len(ks) == len(b) == len(v), (len(ks), len(b), len(v))


def stats(rows, sel):  # per-sentence edit counts so the bootstrap only sums
    out = []
    for k in sel:
        o = jiwer.process_words(rows[k]["ref_n"], rows[k]["hyp_synth_n"])
        c = jiwer.process_characters(rows[k]["ref_n"], rows[k]["hyp_synth_n"])
        out.append((o.substitutions + o.deletions + o.insertions, o.substitutions + o.deletions + o.hits,
                    c.substitutions + c.deletions + c.insertions, c.substitutions + c.deletions + c.hits))
    return out


sb, sv = stats(b, ks), stats(v, ks)
rate = lambda s, i: 100 * sum(x[i] for x in s) / sum(x[i + 1] for x in s)
rng = random.Random(0)
print(f"n = {len(ks)} paired sentences\n")
print("| metric | baseline | v2 | diff (v2 - base) | 95% CI (paired bootstrap) | P(diff >= 0) | Wilcoxon p |\n|---|---|---|---|---|---|---|")
for name, i, m in (("WER", 0, "wer_synth"), ("CER", 2, "cer_synth")):
    d0 = rate(sv, i) - rate(sb, i)
    ds = []
    for _ in range(10000):
        idx = [rng.randrange(len(ks)) for _ in ks]
        ds.append(rate([sv[j] for j in idx], i) - rate([sb[j] for j in idx], i))
    ds.sort()
    w = wilcoxon([float(v[k][m]) - float(b[k][m]) for k in ks]).pvalue
    print(f"| {name} | {rate(sb, i):.1f} | {rate(sv, i):.1f} | {d0:+.1f} | [{ds[250]:+.1f}, {ds[9749]:+.1f}] | "
          f"{sum(x >= 0 for x in ds) / len(ds):.4f} | {w:.2g} |")
