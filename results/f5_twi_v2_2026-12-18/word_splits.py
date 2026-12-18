"""Count word-boundary errors in an intelligibility run's ASR output (per_sentence.csv).

split: one reference word came back as 2+ hypothesis words that concatenate to it (gyinagyina -> gyi nagyina
       is not counted; gyinagyina -> gyina gyina is).
merge: 2+ reference words came back as one hypothesis word equal to their concatenation.
Both are found inside difflib "replace" blocks of the word alignment of ref_n vs hyp_<kind>_n
(already normalized by compare_asr.normalize).

Usage: python word_splits.py INTEL_DIR [INTEL_DIR ...]   (prints one row per dir, synth and real)"""
import csv
import difflib
import sys
from pathlib import Path


def boundary_errors(ref: str, hyp: str) -> tuple[int, int]:
    r, h = ref.split(), hyp.split()
    splits = merges = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
        if op != "replace":
            continue
        rs, hs = r[i1:i2], h[j1:j2]
        # greedy left-to-right: match a ref word to a run of hyp words (split) or vice versa (merge)
        i = j = 0
        while i < len(rs) and j < len(hs):
            done = False
            for k in range(2, len(hs) - j + 1):
                if "".join(hs[j:j + k]) == rs[i]:
                    splits, i, j, done = splits + 1, i + 1, j + k, True
                    break
            if not done:
                for k in range(2, len(rs) - i + 1):
                    if "".join(rs[i:i + k]) == hs[j]:
                        merges, i, j, done = merges + 1, i + k, j + 1, True
                        break
            if not done:
                i, j = i + 1, j + 1
    return splits, merges


def run(d: Path) -> dict:
    rows = [r for r in csv.DictReader(open(d / "per_sentence.csv", encoding="utf-8")) if r["status"] == "ok"]
    out = {"dir": str(d), "n": len(rows), "ref_words": sum(len(r["ref_n"].split()) for r in rows)}
    for kind in ("synth", "real"):
        s = m = 0
        for r in rows:
            a, b = boundary_errors(r["ref_n"], r[f"hyp_{kind}_n"])
            s, m = s + a, m + b
        out[kind] = {"splits": s, "merges": m}
    return out


if __name__ == "__main__":
    print("| run | n | ref words | synth splits | synth merges | real splits | real merges |")
    print("|---|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        o = run(Path(arg))
        print(f"| {arg} | {o['n']} | {o['ref_words']} | {o['synth']['splits']} | {o['synth']['merges']} "
              f"| {o['real']['splits']} | {o['real']['merges']} |")
