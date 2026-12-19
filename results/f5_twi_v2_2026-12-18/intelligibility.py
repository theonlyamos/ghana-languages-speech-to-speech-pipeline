"""twi_v2 eval: copy of ../phase0_gaps_2026-12-18/f5_twi_speed/intelligibility.py (18 Dec) with one change: the voice
folder and checkpoint file come from argv (VOICE_DIR CKPT_NAME), so the retrained voice is scored with the
fixed twi ref.wav/ref.txt copied into VOICE_DIR. The speed version's own note follows.

Copy of ../f5_twi_reffix/intelligibility.py (fixed ref.txt, model_backup_b.pt pinned) with one change:
an F5 speed argument, passed to F5Batch.synth(speed=...) -> f5_duration_frames(speed=...). Output length
scales by 1/speed (speed 0.85 -> 1.18x longer). The 10 listening samples are pinned to the clips the
earlier runs kept, so they can be compared file by file.

Twi F5 intelligibility: synthesize held-out WAXAL Akan test transcripts with the Twi
checkpoint and transcribe them with griot-nano-1; the same ASR on the real recordings is the ceiling.

Usage: python intelligibility.py OUT_DIR N CU_PER_HOUR SPEED VOICE_DIR CKPT_NAME
Needs /content/f5fix/scripts/{phase0_checks,compare_asr}.py and the Twi voice on Drive. Never falls
back to pretrained F5: exits if the Twi checkpoint does not load.

"Held out": WAXAL aka *test* rows, minus any row containing one of the 64 sweep sentences.
A row is used whole (so its real recording matches the text) if its transcript is 20..MAX_CHARS
Latin-script characters. Writes OUT_DIR/{per_sentence.csv, summary.json, samples/*.wav}."""
import json, sys, time
from pathlib import Path

sys.path.insert(0, "/content/f5fix/scripts")
import numpy as np
import phase0_checks as p0
import compare_asr as ca

out, n = Path(sys.argv[1]), int(sys.argv[2])
cu = float(sys.argv[3]) if len(sys.argv) > 3 else 2.73
SPEED = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
VOICE_DIR, CKPT_NAME = sys.argv[5], sys.argv[6]
SAMPLE_KS = [41, 86, 96, 100, 125, 137, 153, 173, 182, 211]  # same clips as ../f5_twi_reffix/out_reffix/intel/samples
MAX_CHARS, SEED, NFE = 200, 1, 32
(out / "samples").mkdir(parents=True, exist_ok=True)
allwav = Path(f"/content/f5fix/twi_intel_wavs_speed{SPEED:.2f}"); allwav.mkdir(exist_ok=True)

import pyarrow.parquet as pq
table = pq.read_table(p0.waxal_parquet(), columns=["id", "transcription", "audio"])
texts = [p0.fix_twi(t) for t in table.column("transcription").to_pylist()]
sweep = p0.twi_sentences(64, 0)
seen, cand = set(), []
for i, t in enumerate(texts):
    if not (20 <= len(t) <= MAX_CHARS) or not p0.is_latin_text(t) or t in seen:
        continue
    if any(s.rstrip(".") in t for s in sweep):
        continue
    seen.add(t); cand.append(i)
print(f"[intel] {len(cand)} candidate rows (20..{MAX_CHARS} chars, not in sweep)", flush=True)
order = np.random.default_rng(SEED).permutation(len(cand))
rows_idx = [cand[k] for k in order[:n]]


class A:  # minimal args for resolve_f5_ckpt
    f5_twi_dir, f5_local_dir = VOICE_DIR, "/content/phase0_f5_twi_v2"


info = p0.resolve_f5_ckpt("twi", A, out)
if info.get("fallback"):
    raise SystemExit(f"[intel] Twi checkpoint not available: {info.get('fallback_reason')}")
# Pin the checkpoint file given on the command line.
info["ckpts"] = [c for c in info["ckpts"] if c.endswith("/" + CKPT_NAME)]
if not info["ckpts"]:
    raise SystemExit(f"[intel] {CKPT_NAME} not found or incomplete in {VOICE_DIR}")
f5, info = p0.load_f5_model(info, "cuda")
if info.get("fallback"):
    raise SystemExit(f"[intel] Twi checkpoint failed to load: {info.get('ckpt_failures')}")
ref_wav, ref_rms = p0.load_ref_audio(info["ref_wav"])
ref_text = info["ref_text"]
print(f"[intel] loaded {info['ckpt_loaded']}, ref {len(ref_wav)/p0.F5_SR:.1f} s: {ref_text!r}, speed {SPEED}", flush=True)
f5.synth(ref_wav, ref_rms, ref_text, [texts[rows_idx[0]]], nfe=NFE, seed=0)  # warm-up

recs, t_all = [], time.perf_counter()
for k, i in enumerate(rows_idx):
    t = texts[i]
    rec = {"k": k, "row": i, "id": table.column("id")[i].as_py(), "text": t, "chars": len(t)}
    try:
        with p0.gpu_timer() as g:
            waves, b = f5.synth(ref_wav, ref_rms, ref_text, [t], nfe=NFE, speed=SPEED, seed=0)
        w = waves[0]
        sp, trail = p0.speech_secs(w)
        p0.write_wav_atomic(allwav / f"{k:03d}.wav", w, p0.F5_SR)
        rec.update(synth_secs=len(w) / p0.F5_SR, speech_secs=sp, trailing_silence_secs=trail,
                   run_secs=g["secs"], status="ok")
    except Exception as e:
        rec.update(status="error", error=repr(e)[:300])
    recs.append(rec)
    if k % 25 == 0:
        print(f"[intel] synth {k+1}/{len(rows_idx)}", flush=True)
synth_wall = time.perf_counter() - t_all
del f5; p0.free_memory()

griot = ca.Griot(None, "cuda")
for rec in recs:
    i = rec["row"]
    real = ca._decode_audio(table.column("audio")[i].as_py())
    rec["real_secs"] = len(real) / ca.SR
    rec["hyp_real"] = griot.transcribe(real, "aka")
    if rec["status"] == "ok":
        import soundfile as sf
        w, sr = sf.read(allwav / f"{rec['k']:03d}.wav", dtype="float32")
        rec["hyp_synth"] = griot.transcribe(p0.resample(w, sr, ca.SR), "aka")
    else:
        rec["hyp_synth"] = ""

import jiwer
for rec in recs:
    rec["ref_n"] = ca.normalize(rec["text"])
    for kind in ("synth", "real"):
        h = ca.normalize(rec[f"hyp_{kind}"])
        rec[f"hyp_{kind}_n"] = h
        rec[f"wer_{kind}"] = 100 * jiwer.wer(rec["ref_n"], h) if rec["ref_n"] else None
        rec[f"cer_{kind}"] = 100 * jiwer.cer(rec["ref_n"], h) if rec["ref_n"] else None

ok = [r for r in recs if r["status"] == "ok" and r["ref_n"]]
refs = [r["ref_n"] for r in ok]


def corpus(kind, rs):
    return {"WER": 100 * jiwer.wer([r["ref_n"] for r in rs], [r[f"hyp_{kind}_n"] for r in rs]),
            "CER": 100 * jiwer.cer([r["ref_n"] for r in rs], [r[f"hyp_{kind}_n"] for r in rs])}


by_len = {}
for name, lo, hi in (("short <80 chars", 0, 80), ("mid 80-140", 80, 140), ("long >=140", 140, 10**9)):
    rs = [r for r in ok if lo <= r["chars"] < hi]
    if rs:
        by_len[name] = {"n": len(rs), "synth": corpus("synth", rs), "real": corpus("real", rs)}
run = sum(r["run_secs"] for r in ok)
audio = sum(r["synth_secs"] for r in ok)
summary = {"n_requested": n, "n_ok": len(ok), "n_error": len(recs) - len(ok), "max_chars": MAX_CHARS,
           "seed": SEED, "nfe": NFE, "batch_size": 1, "speed": SPEED, "ckpt_loaded": info["ckpt_loaded"],
           "ref_text": ref_text, "asr": "Qlerqly/griot-nano-1 (greedy CTC)", "normalizer": "compare_asr.normalize",
           "synth": corpus("synth", ok), "real_ceiling": corpus("real", ok), "by_length": by_len,
           "synth_run_secs": run, "synth_audio_secs": audio, "rtf": run / audio if audio else None,
           "synth_wall_secs": synth_wall, "cu_per_hour": cu, "est_cu_synth": run / 3600 * cu,
           "mean_trailing_silence_secs": float(np.mean([r["trailing_silence_secs"] for r in ok])) if ok else None,
           "gpu": p0.gpu_name()}
p0.write_json_atomic(out / "summary.json", summary)
p0.write_csv_atomic(out / "per_sentence.csv", recs)

# the same 10 listening samples as the earlier runs (4 shortest, 2 middle, 4 longest of these 220)
pick = [r for r in ok if r["k"] in SAMPLE_KS]
import shutil
for r in pick:
    shutil.copyfile(allwav / f"{r['k']:03d}.wav", out / "samples" / f"{r['k']:03d}_{r['chars']}ch.wav")
(out / "samples" / "samples.txt").write_text(
    "\n".join(f"{r['k']:03d}_{r['chars']}ch.wav\tWER {r['wer_synth']:.0f}\tREF: {r['text']}\tASR: {r['hyp_synth']}"
              for r in pick) + "\n", encoding="utf-8")
print("[intel] DONE " + json.dumps({k: summary[k] for k in ("n_ok", "synth", "real_ceiling", "rtf")}), flush=True)
