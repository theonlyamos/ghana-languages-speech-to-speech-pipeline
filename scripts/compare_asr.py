#!/usr/bin/env python3
"""Compare speech recognition models on the same Ghanaian test clips.

Models:
  griot  - Qlerqly/griot-nano-1 (153M Conformer-CTC, greedy decoding)
  mms    - our pipeline's ASR stage: facebook/mms-1b-all with the MMS language
           adapter, or a fine-tuned LoRA adapter dir via --mms-lora

Test data is streamed from Hugging Face so nothing large is downloaded:
  aka, ewe, dag : google/WaxalNLP <lang>_asr, test split
  gaa           : ghananlpcommunity/ga-multispeaker-speech-text-20k, test split

Both models' outputs go through the same text normalizer before WER/CER.

Each finished (model, lang) is saved as its own CSV next to --out
(<out>__<model>__<lang>.csv, written atomically) with a <...>.meta.json sidecar
recording the run config (n, device, griot dir, resolved MMS LoRA path) and how many
clips errored. --resume skips a unit only if its sidecar matches the current config
and at least one clip succeeded, so a dropped Colab session only loses the unit in
progress. The combined <out>.csv and <out>_summary.csv are rebuilt from the units
run now plus the units --resume skipped; without --resume, older unit CSVs on disk
are never read.

Example:
  python scripts/compare_asr.py --langs aka ewe dag gaa --n 200 --out reports/asr_comparison
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SR = 16_000

# lang -> (dataset repo, test parquet file). We read one parquet shard directly
# (about 0.2-0.5 GB each) because streaming with `datasets` breaks on WaxalNLP's
# Ewe shard (extra index column) and needs torchcodec for audio.
TEST_SETS = {
    "aka": ("google/WaxalNLP", "data/ASR/aka/aka-test-00000.parquet"),
    "ewe": ("google/WaxalNLP", "data/ASR/ewe/ewe-test-00000.parquet"),
    "dag": ("google/WaxalNLP", "data/ASR/dag/test-00000-of-00003.parquet"),
    "gaa": ("ghananlpcommunity/ga-multispeaker-speech-text-20k", "data/test-00000-of-00001.parquet"),
}
TEXT_COLS = ("transcription", "text", "sentence", "transcript", "corrected_text")
AUDIO_COLS = ("audio", "audio_path", "path")


# --------------------------------------------------------------------------- text
LOOKALIKES = {
    "ε": "ɛ", "Ɛ": "ɛ", "Ε": "ɛ", "є": "ɛ", "ℇ": "ɛ",  # U+2107, used for capital Ɛ in WaxalNLP aka
    "ↄ": "ɔ", "Ɔ": "ɔ", "Ↄ": "ɔ",
    "Ŋ": "ŋ", "Ɖ": "ɖ", "Ƒ": "ƒ", "Ʋ": "ʋ", "Ɣ": "ɣ", "Ʒ": "ʒ", "Ɲ": "ɲ",
    "’": "'", "‘": "'",
}


def normalize(text: str) -> str:
    """Lowercase, map look-alike letters, drop tone marks and punctuation."""
    text = unicodedata.normalize("NFC", text or "")
    text = "".join(LOOKALIKES.get(c, c) for c in text).lower()
    # Strip combining marks (tones/accents) so diacritic conventions don't dominate.
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[^\w\s']", " ", text)
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- data
def load_test_clips(lang: str, n: int, seed: int = 0, stats: dict | None = None):
    """Pick n random (audio_16k, reference) pairs from a language's test shard.

    If `stats` is given it is filled with how many rows were looked at and why
    any were skipped (empty reference, undecodable audio, too short/long)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, fname = TEST_SETS[lang]
    path = hf_hub_download(repo, fname, repo_type="dataset")
    table = pq.read_table(path)
    cols = table.column_names
    text_col = next((c for c in TEXT_COLS if c in cols), None)
    audio_col = next((c for c in AUDIO_COLS if c in cols), None)
    if text_col is None or audio_col is None:
        raise SystemExit(f"{repo}/{fname}: can't find text/audio columns in {cols}")

    order = np.random.default_rng(seed).permutation(table.num_rows)
    st = {"rows_seen": 0, "empty_ref": 0, "undecodable": 0, "bad_duration": 0, "first_decode_error": ""}
    if stats is not None:
        stats.update(st)
        st = stats
    clips = []
    for idx in order:
        st["rows_seen"] += 1
        row = table.slice(int(idx), 1).select([text_col, audio_col]).to_pylist()[0]
        ref, audio = row[text_col], row[audio_col]
        if not ref or not str(ref).strip() or audio is None:
            st["empty_ref"] += 1
            continue
        try:
            wav = _decode_audio(audio)
        except Exception as e:
            st["undecodable"] += 1
            st["first_decode_error"] = st["first_decode_error"] or repr(e)
            print(f"[data] {lang}: skipping undecodable clip ({e})")
            continue
        dur = len(wav) / SR
        if dur < 0.5 or dur > 30:
            st["bad_duration"] += 1
            continue
        clips.append({"lang": lang, "source": f"{repo}:{fname}",
                      "ref": str(ref), "wav": wav, "dur": dur})
        if len(clips) >= n:
            break
    return clips


def _decode_audio(audio) -> np.ndarray:
    """Turn a datasets Audio(decode=False) value into mono float32 at 16 kHz."""
    import io

    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio, dict) and audio.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    elif isinstance(audio, dict) and audio.get("path"):
        wav, sr = sf.read(audio["path"], dtype="float32", always_2d=False)
    else:
        wav, sr = sf.read(audio, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g)
    return np.asarray(wav, dtype=np.float32)


# --------------------------------------------------------------------------- models
class Griot:
    """Wraps the model repo's own inference.py (load_model + greedy transcribe)."""

    name = "griot-nano-1"

    def __init__(self, model_dir: str | None, device: str):
        import torch
        from huggingface_hub import snapshot_download

        self.dir = Path(model_dir or snapshot_download("Qlerqly/griot-nano-1"))
        sys.path.insert(0, str(self.dir / "src"))
        sys.path.insert(0, str(self.dir))
        self.inf = importlib.import_module("inference")
        self.device = torch.device(device)
        # fp32 on CPU; bf16 on CUDA when supported (same rule as the repo's CLI).
        dtype = self.inf.resolve_dtype("auto", self.device)
        self.model, self.vocab, self.id2tok = self.inf.load_model(self.dir, self.device, dtype)

    def supports(self, lang: str) -> bool:
        return True

    def transcribe(self, wav: np.ndarray, lang: str) -> str:
        audio = self.inf.prepare_audio(wav, SR)
        return self.inf.transcribe(self.model, self.id2tok, audio, self.device)


class MMS:
    name = "mms-1b-all"

    def __init__(self, lora_dir: str | None, device: str):
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.device = device
        self.lora_dir = lora_dir
        self.processor = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        self.model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to(device).eval()
        self.lang = None
        if lora_dir:
            self.name = f"mms-1b+lora({Path(lora_dir).name})"

    def supports(self, lang: str) -> bool:
        # Stock mms-1b-all has no adapter for some Ghanaian languages (e.g. dag, gaa);
        # a LoRA fine-tune may still cover them.
        return bool(self.lora_dir) or lang in self.processor.tokenizer.vocab

    def _set_lang(self, lang: str):
        if lang != self.lang:
            self.processor.tokenizer.set_target_lang(lang)
            self.model.load_adapter(lang)
            if self.lora_dir:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, self.lora_dir).eval()
            self.lang = lang

    def transcribe(self, wav: np.ndarray, lang: str) -> str:
        import torch

        self._set_lang(lang)
        inputs = self.processor(wav, sampling_rate=SR, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return self.processor.decode(logits[0].argmax(-1))


# --------------------------------------------------------------------------- files
def unit_path(out: Path, model_key: str, lang: str) -> Path:
    """Per-(model, lang) result CSV that --resume looks for."""
    return out.with_name(f"{out.name}__{model_key}__{lang}.csv")


def unit_meta_path(out: Path, model_key: str, lang: str) -> Path:
    return out.with_name(f"{out.name}__{model_key}__{lang}.meta.json")


# Columns that must stay text when a unit CSV is read back (e.g. a digit-only "00123").
STR_COLS = {"model": str, "lang": str, "source": str, "ref": str, "hyp": str, "error": str}
META_MATCH = ("n", "device", "griot_dir", "mms_lora_resolved", "model_key", "lang")


def read_unit_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=STR_COLS, keep_default_na=False)


def unit_config(key: str, mkey: str, lang: str, args) -> dict:
    """Run settings a finished unit must match to be reused by --resume."""
    return {"n": int(args.n), "device": str(args.device), "model_key": mkey, "lang": lang,
            "griot_dir": str(Path(args.griot_dir).resolve()) if key == "griot" and args.griot_dir else None,
            "mms_lora_resolved": str(Path(args.mms_lora).resolve()) if key == "mms" and args.mms_lora else None}


def unit_reusable(out: Path, mkey: str, lang: str, cfg: dict) -> tuple[bool, str]:
    """(True, "") if the unit CSV and its sidecar exist, match cfg, and not every clip errored."""
    csv_path, meta_path = unit_path(out, mkey, lang), unit_meta_path(out, mkey, lang)
    if not csv_path.exists():
        return False, "no unit CSV"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "missing or unreadable .meta.json"
    if not isinstance(meta, dict):
        return False, "malformed .meta.json"
    diff = [k for k in META_MATCH if meta.get(k) != cfg.get(k)]
    if diff:
        return False, "config changed: " + ", ".join(f"{k} {meta.get(k)!r} -> {cfg.get(k)!r}" for k in diff)
    total, errors = meta.get("total_clips"), meta.get("error_clips")
    if not isinstance(total, int) or not isinstance(errors, int) or total < 1:
        return False, "no clip counts in .meta.json"
    if errors >= total:
        return False, f"all {total} clips errored"
    return True, ""


def save_json_atomic(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write via a .tmp file and os.replace, so a dropped session never leaves a half-written CSV."""
    if df is None or len(df) == 0:
        raise ValueError(f"refusing to write an empty table to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def model_key(key: str, mms_lora: str | None) -> str:
    if key == "mms" and mms_lora:
        return "mms-lora-" + re.sub(r"[^\w.-]+", "_", Path(mms_lora).name)
    return key


def summarize(df: pd.DataFrame, jiwer) -> pd.DataFrame:
    if df is None or len(df) == 0:
        raise SystemExit("compare_asr: no transcriptions to score (every clip was skipped or failed to load).")
    df = df.copy()
    df["ref"] = df["ref"].fillna("").astype(str)
    df["hyp"] = df["hyp"].fillna("").astype(str)
    df["error"] = df["error"].fillna("").astype(str)
    df["ref_n"] = df.ref.map(normalize)
    df["hyp_n"] = df.hyp.map(normalize)
    summary = []
    for (m, lang), g in df.groupby(["model", "lang"]):
        g = g[g.ref_n != ""]
        if len(g) == 0:
            continue
        summary.append({
            "model": m, "lang": lang, "clips": len(g),
            "WER": 100 * jiwer.wer(list(g.ref_n), list(g.hyp_n)),
            "CER": 100 * jiwer.cer(list(g.ref_n), list(g.hyp_n)),
            "sec_per_clip": g.secs.mean(), "rtf": g.secs.sum() / g.dur.sum(),
            "errors": int((g.error != "").sum()),
        })
    if not summary:
        raise SystemExit("compare_asr: every reference normalized to empty text; nothing to score.")
    return pd.DataFrame(summary).sort_values(["lang", "model"])


def _sync(device: str) -> None:
    """Wait for the CUDA device the model actually runs on (not just the default one)."""
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(torch.device(device))


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["aka", "ewe", "dag", "gaa"], choices=list(TEST_SETS))
    ap.add_argument("--n", type=int, default=200, help="clips per language")
    ap.add_argument("--models", nargs="+", default=["griot", "mms"], choices=["griot", "mms"])
    ap.add_argument("--griot-dir", default=None, help="local griot-nano-1 snapshot (default: download)")
    ap.add_argument("--mms-lora", default=None, help="fine-tuned LoRA adapter dir for MMS (optional)")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--out", default="reports/asr_comparison")
    ap.add_argument("--resume", action="store_true",
                    help="skip (model, lang) units already finished next to --out with the same --n, --device, "
                         "--griot-dir and --mms-lora, unless every clip errored")
    args = ap.parse_args(argv)
    args.device = args.device or ("cuda" if _has_cuda() else "cpu")

    try:
        import jiwer
    except ImportError:
        raise SystemExit("compare_asr needs jiwer for WER/CER: pip install jiwer") from None
    try:
        import torch
        torch.set_num_threads(max(1, torch.get_num_threads()))
    except ImportError:
        pass

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    keys = {k: model_key(k, args.mms_lora) for k in args.models}
    cfgs = {(k, lang): unit_config(k, keys[k], lang, args) for k in args.models for lang in args.langs}
    reused, todo = [], {k: [] for k in args.models}
    for k in args.models:
        for lang in args.langs:
            ok, why = unit_reusable(out, keys[k], lang, cfgs[k, lang]) if args.resume else (False, "")
            if ok:
                reused.append(unit_path(out, keys[k], lang))
            else:
                todo[k].append(lang)
                if args.resume and why != "no unit CSV":
                    print(f"[resume] {k} {lang}: re-running ({why})")
        done = [lang for lang in args.langs if lang not in todo[k]]
        if done:
            print(f"[resume] {k}: already done for {done}")
    produced = []

    clips = {}
    for lang in sorted({lang for langs in todo.values() for lang in langs}, key=args.langs.index):
        t = time.perf_counter()
        stats = {}
        got = load_test_clips(lang, args.n, stats=stats)
        print(f"[data] {lang}: {len(got)} clips, {sum(c['dur'] for c in got)/60:.1f} min "
              f"({time.perf_counter()-t:.0f}s); "
              f"looked at {stats['rows_seen']} rows, skipped {stats['empty_ref']} empty refs, "
              f"{stats['undecodable']} undecodable, {stats['bad_duration']} outside 0.5-30 s")
        if not got:
            hint = (" MP3 audio needs soundfile>=0.12 (libsndfile>=1.1)." if stats["undecodable"] else "")
            print(f"[data] {lang}: WARNING no usable clips, skipping this language. "
                  f"First decode error: {stats['first_decode_error'] or '-'}.{hint}")
        clips[lang] = got

    for key in args.models:
        langs = [lang for lang in todo[key] if clips.get(lang)]
        if not langs:
            continue
        model = Griot(args.griot_dir, args.device) if key == "griot" else MMS(args.mms_lora, args.device)
        print(f"[model] {model.name} on {args.device}")
        for lang in langs:
            if not model.supports(lang):
                print(f"  {model.name} has no adapter for {lang}; skipping it")
                continue
            # Warm-up on the first clip: loads the MMS language adapter (a download on first
            # use) and CUDA kernels, so neither is counted in the per-clip timings below.
            try:
                model.transcribe(clips[lang][0]["wav"], lang)
                _sync(args.device)
            except Exception as e:
                print(f"  warm-up failed for {lang}: {e!r}")
            rows = []
            for i, c in enumerate(clips[lang]):
                _sync(args.device)
                t = time.perf_counter()
                try:
                    hyp = model.transcribe(c["wav"], c["lang"])
                    _sync(args.device)
                except Exception as e:  # keep going; record the failure
                    hyp, err = "", repr(e)
                else:
                    err = ""
                rows.append({"model": model.name, "lang": c["lang"], "source": c["source"], "dur": c["dur"],
                             "secs": time.perf_counter() - t, "ref": c["ref"], "hyp": hyp, "error": err})
                if i % 50 == 0:
                    print(f"  {i}/{len(clips[lang])} {c['lang']} | {hyp[:70]}")
            n_err = sum(1 for r in rows if r["error"])
            meta_path = unit_meta_path(out, keys[key], lang)
            meta_path.unlink(missing_ok=True)  # CSV and sidecar are replaced together
            save_csv_atomic(pd.DataFrame(rows), unit_path(out, keys[key], lang))
            save_json_atomic({**cfgs[key, lang], "total_clips": len(rows), "error_clips": n_err}, meta_path)
            produced.append(unit_path(out, keys[key], lang))
            if n_err == len(rows):
                print(f"  WARNING {model.name} {lang}: all {n_err} clips errored; --resume will retry this unit")
        del model
        gc.collect()

    # Only units run now plus units --resume validated above; never other CSVs left on disk.
    use = set(produced + reused)
    parts = [read_unit_csv(p) for p in (unit_path(out, keys[k], lang) for k in args.models for lang in args.langs)
             if p in use]
    if not parts:
        raise SystemExit("compare_asr: no results to score: no clips could be loaded for "
                         f"{args.langs} (see the [data] lines above)"
                         + (f", and no reusable earlier unit CSVs in {out.parent}." if args.resume else "."))
    df = pd.concat(parts, ignore_index=True)
    s = summarize(df, jiwer)
    df["ref_n"] = df.ref.astype(str).map(normalize)
    df["hyp_n"] = df.hyp.astype(str).map(normalize)
    save_csv_atomic(df, out.with_suffix(".csv"))
    print(s.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    save_csv_atomic(s, out.with_name(out.name + "_summary.csv"))
    return s


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
