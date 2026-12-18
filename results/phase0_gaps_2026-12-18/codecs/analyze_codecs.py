"""Summarise the 18 Dec codec tone check (phase0_checks.py codecs, 160 WAXAL Akan test clips):
means, medians and paired per-clip comparisons of F0 metrics between codecs.
Usage: python analyze_codecs.py  (reads */result.json next to this file)"""
import json, math, statistics as st
from itertools import combinations
from pathlib import Path

here = Path(__file__).parent
res = {p.parent.name: json.loads(p.read_text()) for p in sorted(here.glob("*/result.json"))}
ids = [tuple(r["id"] for r in v["rows"]) for v in res.values()]
assert all(i == ids[0] for i in ids), "codecs scored different clips"
fin = lambda xs: [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
keys = ["si_snr_db", "log_mel_l1", "pesq_wb", "stoi", "f0_corr", "f0_rmse_hz", "f0_rmse_cents", "f0_vde"]
print(f"n clips = {len(ids[0])}, audio = {sum(r['dur'] for r in next(iter(res.values()))['rows']):.0f} s\n")
print("| codec | kbps | fps | codebooks | " + " | ".join(keys) + " |")
print("|---" * (4 + len(keys)) + "|")
for m, v in res.items():
    rows = v["rows"]
    kb = {"kyutai__mimi": "1.1"}.get(m, "0.6" if "0.6kbps" in m else "1.89")
    cells = []
    for k in keys:
        xs = fin([r.get(k) for r in rows])
        cells.append(f"{st.mean(xs):.3f} (med {st.median(xs):.3f})" if xs else "n/a")
    print(f"| {m} | {kb} | {v['mean_frames_per_sec']:.1f} | {v['mean_codebooks']:.0f} | " + " | ".join(cells) + " |")
print("\nPaired per clip (A better than B count / n, by metric):\n")
better = {"f0_corr": 1, "f0_rmse_cents": -1, "f0_vde": -1, "si_snr_db": 1, "pesq_wb": 1}
for a, b in combinations(res, 2):
    ra, rb = res[a]["rows"], res[b]["rows"]
    parts = []
    for k, s in better.items():
        pairs = [(x.get(k), y.get(k)) for x, y in zip(ra, rb)]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None and not math.isnan(x) and not math.isnan(y)]
        w = sum((x - y) * s > 0 for x, y in pairs)
        parts.append(f"{k}: {w}/{len(pairs)}")
    print(f"- {a} vs {b}: " + ", ".join(parts))
for m, v in res.items():
    print(f"\n{m}: status {v['status']}, run_secs {v['run_secs']:.1f}, est_cu {v['est_cu']:.3f}, peak VRAM {v['peak_vram_mb']:.0f} MB, "
          f"min overlap {v['min_overlap_ratio']:.3f}, enc_rtf {v['mean_enc_rtf']:.4f}, dec_rtf {v['mean_dec_rtf']:.4f}, versions {v['versions']}")
