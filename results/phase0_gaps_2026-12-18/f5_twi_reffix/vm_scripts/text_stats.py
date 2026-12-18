"""Part A3/A5: per training source, share of rows (after train_tts_f5.py's text/keep/duration filters)
whose text contains no ɛ/ɔ (either case); and overlap of the intel test texts with WAXAL TTS twi.
BibleTTS is read from /content/bible (extracted .txt files). Writes JSON to argv[1]."""
import io, json, sys, unicodedata, re
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, soundfile as sf
from huggingface_hub import HfApi, HfFileSystem
sys.path.insert(0, "/content/f5fix/scripts"); sys.path.insert(0, "/content/f5fix")
LOOK = str.maketrans({"ε": "ɛ", "Ε": "Ɛ", "ϵ": "ɛ", "ͻ": "ɔ", "ↄ": "ɔ", "Ↄ": "Ɔ", "ᴐ": "ɔ",
                      "‘": "'", "’": "'", "“": '"', "”": '"'})
def norm(t): return " ".join(unicodedata.normalize("NFC", t).translate(LOOK).split())
def latin(t): return all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in t)
OPEN = set("ɛɔƐƆ")
api, hf = HfApi(), HfFileSystem()
EN = set("the and to you is that it of i in we for so what this my be are was have but on with they like not just do me your know can yeah all".split())
BC = re.compile(r"\b(mhm|yeah|hmm|um|uh)\b", re.I)
def stats(texts):
    n = len(texts); no = sum(not (set(t) & OPEN) for t in texts)
    ch = sum(len(t) for t in texts); oc = sum(sum(c in OPEN for c in t) for t in texts)
    return {"rows": n, "rows_without_open_vowels": no, "share_without": no / n if n else None,
            "open_vowel_char_share": oc / ch if ch else None}
res = {}
# BibleTTS (folder source: .txt next to audio; duration filter not applied here)
bt = sorted(Path("/content/bible").rglob("*.txt"))
btexts = [t for t in (norm(p.read_text(encoding="utf-8")) for p in bt) if t and latin(t)]
res["bibletts_asante_twi (all .txt, no duration filter)"] = stats(btexts)
res["bibletts_examples_without"] = [ (str(p.relative_to('/content/bible')), norm(p.read_text(encoding='utf-8'))[:120]) for p in bt[:4000] if not (set(norm(p.read_text(encoding='utf-8'))) & OPEN)][:5]
res["bibletts_examples_with"] = [ (str(p.relative_to('/content/bible')), norm(p.read_text(encoding='utf-8'))[:120]) for p in bt if set(norm(p.read_text(encoding='utf-8'))) & OPEN][:5]
# WAXAL TTS twi, all splits, duration 1..30 s (decoded)
wt = []
wt_by_split = {}
for split in ("train", "validation", "test"):
    tab = pq.read_table(hf.open(f"datasets/google/WaxalNLP/data/TTS/twi/twi-{split}-00000.parquet"), columns=["id", "text", "audio"])
    kept = []
    for t, a in zip(tab.column("text").to_pylist(), tab.column("audio").to_pylist()):
        t = norm(t or "")
        if not t or not latin(t) or not a or not a.get("bytes"): continue
        d = sf.info(io.BytesIO(a["bytes"])).duration
        if 1.0 <= d <= 30.0: kept.append(t)
    wt_by_split[split] = kept; wt += kept
res["waxal_twi (TTS/twi, train+validation+test, 1-30 s)"] = stats(wt)
res["waxal_twi_rows_by_split"] = {k: len(v) for k, v in wt_by_split.items()}
def hf_stats(repo, textcol, cols, keep):
    fs = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and "/train-" in f or (f.endswith(".parquet") and "/validation-" in f)]
    texts, nfiles = [], 0
    for f in fs:
        tab = pq.read_table(hf.open(f"datasets/{repo}/{f}"), columns=[textcol] + cols)
        for r in tab.to_pylist():
            t = norm(r[textcol] or "")
            if t and latin(t) and keep(r) and 1.0 <= (r.get("duration") or 0) <= 30.0: texts.append(t)
        nfiles += 1
    return {**stats(texts), "files": fs}
res["loud_lounge"] = hf_stats("ghanaopenai/loud-lounge-twi-tts", "text", ["duration", "has_digits"], lambda r: not r["has_digits"])
res["twi_multispeaker"] = hf_stats("ghanaopenai/twi-multispeaker-tts", "transcription", ["duration", "spk_count", "dnsmos_ovr", "speech_ratio"],
    lambda r: r["spk_count"] == 1 and (r["dnsmos_ovr"] or 0) >= 3.0 and (r["speech_ratio"] or 0) >= 0.7)
# WAXAL ASR aka test (the intel evaluation source)
import phase0_checks as p0
asr = [p0.fix_twi(t) for t in pq.read_table(p0.waxal_parquet(), columns=["transcription"]).column(0).to_pylist()]
asr = [t for t in asr if t]
res["waxal_asr_aka_test (eval source)"] = stats(asr)
# overlap of the 220 intel texts with WAXAL TTS twi texts
import csv
intel = [r["text"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))]
import compare_asr as ca
tts_n = {s: {ca.normalize(t) for t in v} for s, v in wt_by_split.items()}
res["intel_texts_overlap_with_waxal_tts_twi"] = {s: sum(ca.normalize(t) in v for t in intel) for s, v in tts_n.items()}
res["intel_n"] = len(intel)
asr_n = {ca.normalize(t) for t in asr}
res["waxal_tts_twi_rows_whose_text_is_in_asr_aka_test"] = {s: sum(ca.normalize(t) in asr_n for t in v) for s, v in wt_by_split.items()}
json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'loud_lounge' and k != 'twi_multispeaker'}, ensure_ascii=False, indent=1)[:4000])
for k in ("loud_lounge", "twi_multispeaker"): print(k, {a: b for a, b in res[k].items() if a != 'files'})
