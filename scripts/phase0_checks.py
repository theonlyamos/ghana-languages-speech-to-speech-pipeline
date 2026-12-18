#!/usr/bin/env python3
"""Phase 0 checks for the Twi full-duplex model, sized for one Colab L4 (24 GB).

Subcommands:
  codecs   Encode->decode WAXAL Akan test clips with each neural codec and measure
           how much of the waveform and the Twi tone contour (F0) survives.
  lm       Tokenizer fertility and bits per UTF-8 byte of 0.6-1.7B LLMs on Twi text (base models
           plus Llama-3.2-1B-Instruct, the F-Actor reference). Every token of every text is
           scored with overlapping windows of at most --lm-max-len tokens.
  f5       F5-TTS: (a) batched synthesis speed sweep, (b) English reference -> Twi speech.
  summary  Merge ASR, codec, LM, F5 and CosyVoice 3 results into phase0_summary.md/.json.
  all      codecs, lm, f5, then summary.

ASR comes from scripts/compare_asr.py and CosyVoice 3 from scripts/phase0_cosyvoice3.py
(separate venv); `summary` reads their outputs from the same folder.

Reliability rules (as in mt_baseline_colab.ipynb):
  * --out DIR writes to DIR/quick or DIR/full (never mixed) unless --exact-out.
  * Every unit of work is one JSON file written atomically (.tmp + os.replace) and
    skipped on re-run once its status is final, so after a disconnect just run again.
  * A model is loaded only if one of its units still has work, and freed afterwards.
  * CUDA OOM halves the batch (lm) or stops the sweep (f5) and is recorded; an "oom" unit
    is final (not retried), "error" and "skipped_gated" units are retried.
  * JSON is strict: NaN/Infinity are written as null.
  * Each unit records run seconds (after torch.cuda.synchronize), peak VRAM, the GPU
    name and an estimated Colab CU cost (--cu-per-hour, 2.73 for an L4).

Examples:
  python scripts/phase0_checks.py all --out /content/drive/MyDrive/ghana_sts/phase0 --quick
  python scripts/phase0_checks.py lm --out /content/drive/MyDrive/ghana_sts/phase0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
import traceback
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import numpy as np

WAXAL_REPO = "google/WaxalNLP"
WAXAL_AKA_TEST = "data/ASR/aka/aka-test-00000.parquet"

CODECS = {
    # id -> loader kind
    "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps": "nemo",
    "nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps": "nemo",
    "kyutai/mimi": "mimi",
}
LMS_OPEN = ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen2.5-1.5B"]
LMS_GATED = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct", "google/gemma-3-1b-pt"]

F5_TWI_DIR = "/content/drive/MyDrive/ghana_f5/models/tts_f5/twi"
F5_BACKUP_SLOTS = ("model_backup_a.pt", "model_backup_b.pt", "model_last.pt")
F5_SMALL_FILES = ("vocab.txt", "ref.wav", "ref.txt")
F5_EN_REF_TEXT = "Some call me nature, others call me mother nature."
F5_SR, F5_HOP = 24_000, 256
F5_MAX_REF_SEC = 12.0

METRIC_SR = 16_000
DONE = {"ok", "oom"}  # final statuses; "error" and "skipped_gated" are retried on the next run

# Same look-alike fixes as compare_asr.py, but case-preserving (the TTS/LM see real text).
TWI_FIX = str.maketrans({"ℇ": "Ɛ", "ε": "ɛ", "Ε": "Ɛ", "є": "ɛ", "ԑ": "ɛ", "Ԑ": "Ɛ", "ↄ": "ɔ", "Ↄ": "Ɔ",
                         "‘": "'", "’": "'", "“": '"', "”": '"'})


# =========================================================================== io
def resolve_out(out: str | Path, quick: bool, exact_out: bool = False) -> Path:
    """Quick and full results never share a folder."""
    root = Path(out)
    return root if exact_out else root / ("quick" if quick else "full")


def write_json_atomic(path: Path, obj) -> Path:
    path = Path(path)
    if obj is None or (isinstance(obj, (list, dict)) and not obj):
        raise ValueError(f"refusing to write an empty result to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False)
    os.replace(tmp, path)
    return path


def json_safe(o):
    """Standard JSON only: NaN/Infinity (Python or numpy) become None, numpy scalars/arrays plain values."""
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_csv_atomic(path: Path, rows: list[dict]) -> Path:
    import csv

    path = Path(path)
    if not rows:
        raise ValueError(f"refusing to write an empty table to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return path


def write_wav_atomic(path: Path, wav: np.ndarray, sr: int) -> Path:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(tmp, np.asarray(wav, dtype=np.float32), sr)
    os.replace(tmp, path)
    return path


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_json(path: Path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def unit_done(path: Path) -> bool:
    d = read_json(path)
    return isinstance(d, dict) and d.get("status") in DONE


def slug(model_id: str) -> str:
    return re.sub(r"[^\w.-]+", "__", model_id)


# =========================================================================== gpu / cost
def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def est_cu(secs: float, cu_per_hour: float) -> float:
    return round(secs / 3600 * cu_per_hour, 4)


@contextmanager
def gpu_timer():
    """Times a block after torch.cuda.synchronize and records peak VRAM (MB)."""
    rec = {"secs": 0.0, "peak_vram_mb": None}
    torch = _torch_or_none()
    cuda = torch is not None and torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        if cuda:
            torch.cuda.synchronize()
            rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        rec["secs"] = time.perf_counter() - t0


def _torch_or_none():
    try:
        import torch
        return torch
    except ImportError:
        return None


def free_memory():
    gc.collect()
    torch = _torch_or_none()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_oom(e: BaseException) -> bool:
    torch = _torch_or_none()
    if torch is not None and isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return "out of memory" in str(e).lower()


def versions(*names) -> dict:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def base_record(args, **extra) -> dict:
    return {"gpu": gpu_name(), "quick": bool(args.quick), "seed": args.seed,
            "cu_per_hour": args.cu_per_hour, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **extra}


# =========================================================================== data
def fix_twi(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").translate(TWI_FIX).split())


def waxal_parquet() -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(WAXAL_REPO, WAXAL_AKA_TEST, repo_type="dataset")


def load_twi_texts(n: int, seed: int, extra_file: str | None = None, path: str | None = None) -> list[str]:
    """n WAXAL Akan test transcripts (fixed seed), plus any lines of an optional text file."""
    import pyarrow.parquet as pq

    col = pq.read_table(path or waxal_parquet(), columns=["transcription"]).column(0).to_pylist()
    texts = list(dict.fromkeys(t for t in (fix_twi(x) for x in col) if t))
    order = np.random.default_rng(seed).permutation(len(texts))
    picked = [texts[i] for i in order[:n]]
    if extra_file:
        picked += [t for t in (fix_twi(x) for x in Path(extra_file).read_text(encoding="utf-8").splitlines()) if t]
    return picked


def split_sentences(texts, min_chars=25, max_chars=140) -> list[str]:
    """Sentence-sized pieces (F5 itself chunks text at ~135 chars)."""
    out = []
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+", t):
            s = s.strip()
            if min_chars <= len(s) <= max_chars and is_latin_text(s):
                out.append(s if s[-1] in ".!?" else s + ".")
    return list(dict.fromkeys(out))


def is_latin_text(text: str) -> bool:
    return all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in text)


def twi_sentences(n: int, seed: int, text_file: str | None = None, path: str | None = None) -> list[str]:
    if text_file:
        return [t for t in (fix_twi(x) for x in Path(text_file).read_text(encoding="utf-8").splitlines()) if t][:n]
    sents = split_sentences(load_twi_texts(10**9, seed, path=path))
    order = np.random.default_rng(seed).permutation(len(sents))
    return [sents[i] for i in order[:n]]


def decode_audio_bytes(audio) -> tuple[np.ndarray, int]:
    """WAXAL audio struct -> (mono float32, native sample rate). MP3 needs libsndfile>=1.1."""
    import io

    import soundfile as sf

    src = io.BytesIO(audio["bytes"]) if isinstance(audio, dict) and audio.get("bytes") else \
        (audio["path"] if isinstance(audio, dict) else audio)
    wav, sr = sf.read(src, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


def load_codec_clips(n: int, seed: int, min_s=2.0, max_s=30.0, path: str | None = None) -> list[dict]:
    """n random decodable clips of min_s..max_s seconds (WAXAL aka test clips run ~15-30 s)."""
    import pyarrow.parquet as pq

    table = pq.read_table(path or waxal_parquet(), columns=["id", "transcription", "audio"])
    order = np.random.default_rng(seed).permutation(table.num_rows)
    clips, rows_seen, bad, out_of_range = [], 0, 0, 0
    obs_min = obs_max = None
    for idx in order:
        rows_seen += 1
        row = table.slice(int(idx), 1).to_pylist()[0]
        try:
            wav, sr = decode_audio_bytes(row["audio"])
        except Exception:
            bad += 1
            continue
        dur = len(wav) / sr
        obs_min = dur if obs_min is None else min(obs_min, dur)
        obs_max = dur if obs_max is None else max(obs_max, dur)
        if min_s <= dur <= max_s:
            clips.append({"id": row["id"], "text": row["transcription"], "wav": wav, "sr": sr, "dur": dur})
        else:
            out_of_range += 1
        if len(clips) >= n:
            break
    if not clips:
        msg = (f"no decodable {min_s}-{max_s}s clips in {path or WAXAL_AKA_TEST}: {rows_seen} rows seen, "
               f"{bad} undecodable, {out_of_range} out of range")
        if obs_min is not None:
            msg += f"; decoded durations {obs_min:.2f}-{obs_max:.2f}s (set --codec-min-s/--codec-max-s)"
        if bad:
            msg += "; MP3 needs soundfile>=0.12 / libsndfile>=1.1"
        raise SystemExit(msg)
    return clips


def resample(wav: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return np.asarray(wav, dtype=np.float32)
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(int(sr), int(target))
    return resample_poly(wav, target // g, sr // g).astype(np.float32)


# =========================================================================== codec metrics
def align(ref: np.ndarray, est: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Shift est by the lag (|lag| <= max_lag samples) that best matches ref; trim both to equal length.

    Codecs can add a few ms of delay, which would otherwise wreck SI-SNR."""
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    best, best_lag = -np.inf, 0
    if max_lag > 0 and n > 2 * max_lag:
        a = ref[max_lag:n - max_lag]
        for lag in range(-max_lag, max_lag + 1):
            b = est[max_lag + lag:n - max_lag + lag]
            c = float(np.dot(a, b))
            if c > best:
                best, best_lag = c, lag
    if best_lag > 0:
        est, ref = est[best_lag:], ref[:n - best_lag]
    elif best_lag < 0:
        ref, est = ref[-best_lag:], est[:n + best_lag]
    return ref, est, best_lag


def si_snr(ref: np.ndarray, est: np.ndarray, eps=1e-8) -> float:
    ref = np.asarray(ref, dtype=np.float64) - np.mean(ref)
    est = np.asarray(est, dtype=np.float64) - np.mean(est)
    target = np.dot(est, ref) / (np.dot(ref, ref) + eps) * ref
    noise = est - target
    return float(10 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps)))


def log_mel_l1(ref: np.ndarray, est: np.ndarray, sr: int = METRIC_SR, n_mels=80) -> float:
    import librosa

    kw = dict(sr=sr, n_fft=1024, hop_length=256, n_mels=n_mels, fmin=0, fmax=sr // 2)
    a = np.log(librosa.feature.melspectrogram(y=ref.astype(np.float32), **kw) + 1e-5)
    b = np.log(librosa.feature.melspectrogram(y=est.astype(np.float32), **kw) + 1e-5)
    t = min(a.shape[1], b.shape[1])
    return float(np.mean(np.abs(a[:, :t] - b[:, :t])))


def f0_track(wav: np.ndarray, sr: int = METRIC_SR, fmin=60.0, fmax=500.0):
    import librosa

    f0, voiced, _ = librosa.pyin(wav.astype(np.float32), fmin=fmin, fmax=fmax, sr=sr,
                                 frame_length=1024, hop_length=256)
    return f0, voiced


def f0_metrics(ref: np.ndarray, est: np.ndarray, sr: int = METRIC_SR) -> dict:
    """Tone fidelity: F0 correlation and RMSE (Hz and cents) on frames voiced in both,
    plus the voicing decision error rate. pyin, 60-500 Hz."""
    f_r, v_r = f0_track(ref, sr)
    f_e, v_e = f0_track(est, sr)
    t = min(len(f_r), len(f_e))
    f_r, v_r, f_e, v_e = f_r[:t], v_r[:t], f_e[:t], v_e[:t]
    both = v_r & v_e & np.isfinite(f_r) & np.isfinite(f_e)
    out = {"f0_frames": int(t), "f0_voiced_both": int(both.sum()),
           "f0_vde": float(np.mean(v_r != v_e)) if t else float("nan"),
           "f0_corr": float("nan"), "f0_rmse_hz": float("nan"), "f0_rmse_cents": float("nan")}
    if both.sum() >= 3:
        a, b = f_r[both], f_e[both]
        out["f0_rmse_hz"] = float(np.sqrt(np.mean((a - b) ** 2)))
        out["f0_rmse_cents"] = float(np.sqrt(np.mean((1200 * np.log2(b / a)) ** 2)))
        if np.std(a) > 0 and np.std(b) > 0:
            out["f0_corr"] = float(np.corrcoef(a, b)[0, 1])
    return out


def optional_pesq_stoi(ref: np.ndarray, est: np.ndarray, sr: int = METRIC_SR) -> dict:
    out = {}
    try:
        from pesq import pesq
        out["pesq_wb"] = float(pesq(sr, ref, est, "wb"))
    except Exception:
        pass
    try:
        from pystoi import stoi
        out["stoi"] = float(stoi(ref, est, sr, extended=False))
    except Exception:
        pass
    return out


def codec_metrics(orig: np.ndarray, orig_sr: int, recon: np.ndarray, recon_sr: int) -> dict:
    """All metrics at 16 kHz so codecs with different output rates compare fairly.

    SI-SNR, log-mel L1 and F0 only see the aligned overlap, so a truncated reconstruction
    could score well there; len_delta_secs (recon - original) and overlap_ratio (scored
    overlap / original length) record how much of the original was actually compared."""
    ref, est = resample(orig, orig_sr, METRIC_SR), resample(recon, recon_sr, METRIC_SR)
    n_orig, n_recon = len(ref), len(est)
    ref, est, lag = align(ref, est, max_lag=int(0.05 * METRIC_SR))
    m = {"align_lag_ms": 1000 * lag / METRIC_SR, "len_delta_secs": (n_recon - n_orig) / METRIC_SR,
         "overlap_ratio": len(ref) / n_orig if n_orig else 0.0}
    if len(ref) == 0:
        raise ValueError(f"empty reconstruction or original (orig {n_orig}, recon {n_recon} samples at 16 kHz)")
    m.update(si_snr_db=si_snr(ref, est), log_mel_l1=log_mel_l1(ref, est))
    m.update(f0_metrics(ref, est))
    m.update(optional_pesq_stoi(ref, est))
    return m


# =========================================================================== codecs
class NemoCodec:
    def __init__(self, model_id: str, device: str):
        import torch
        from nemo.collections.tts.models import AudioCodecModel

        try:
            self.model = AudioCodecModel.from_pretrained(model_id)
        except Exception as e:  # older NeMo: no HF-id lookup; restore the .nemo file directly
            from huggingface_hub import hf_hub_download, list_repo_files
            nemo_files = [f for f in list_repo_files(model_id) if f.endswith(".nemo")]
            if not nemo_files:
                raise RuntimeError(f"AudioCodecModel.from_pretrained failed ({e!r}) and no .nemo file in {model_id}")
            self.model = AudioCodecModel.restore_from(hf_hub_download(model_id, nemo_files[0]), map_location="cpu")
        self.model = self.model.to(device).eval()
        self.sr = int(self.model.sample_rate)
        self.device, self.torch = device, torch

    def encode(self, wav: np.ndarray):
        t = self.torch
        x = t.from_numpy(wav).unsqueeze(0).to(self.device)
        n = t.tensor([x.shape[1]], device=self.device)
        with t.inference_mode():
            tokens, tokens_len = self.model.encode(audio=x, audio_len=n)
        return tokens, tokens_len

    def decode(self, codes) -> np.ndarray:
        tokens, tokens_len = codes
        with self.torch.inference_mode():
            audio, audio_len = self.model.decode(tokens=tokens, tokens_len=tokens_len)
        return audio[0, : int(audio_len[0])].float().cpu().numpy()

    @staticmethod
    def code_shape(codes):
        return tuple(codes[0].shape)  # (B, codebooks, frames)


class MimiCodec:
    def __init__(self, model_id: str, device: str, n_q: int = 8):
        import torch
        from transformers import AutoFeatureExtractor, MimiModel

        self.model = MimiModel.from_pretrained(model_id).to(device).eval()
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.sr = int(self.fe.sampling_rate)
        self.n_q, self.device, self.torch = n_q, device, torch

    def encode(self, wav: np.ndarray):
        inp = self.fe(raw_audio=wav, sampling_rate=self.sr, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            enc = self.model.encode(inp["input_values"], inp.get("padding_mask"), num_quantizers=self.n_q)
        return enc.audio_codes, inp.get("padding_mask"), len(wav)

    def decode(self, codes) -> np.ndarray:
        audio_codes, mask, n = codes
        with self.torch.inference_mode():
            audio = self.model.decode(audio_codes, mask)[0]
        return audio[0, 0, :n].float().cpu().numpy()

    @staticmethod
    def code_shape(codes):
        return tuple(codes[0].shape)


def cmd_codecs(args, out: Path):
    n = args.codec_n or (5 if args.quick else 20)
    todo = [m for m in args.codecs if not unit_done(out / "codecs" / slug(m) / "result.json")]
    for m in args.codecs:
        if m not in todo:
            print(f"[codecs] {m}: done")
    if not todo:
        return
    clips = load_codec_clips(n, args.seed, min_s=args.codec_min_s, max_s=args.codec_max_s, path=args.waxal_parquet)
    print(f"[codecs] {len(clips)} WAXAL Akan clips, {sum(c['dur'] for c in clips):.0f} s")
    device = args.device
    for model_id in todo:
        unit = out / "codecs" / slug(model_id) / "result.json"
        audio_dir = unit.parent / "audio"
        rec = base_record(args, model=model_id, kind=CODECS.get(model_id, "?"), n_clips=len(clips))
        codec = None
        try:
            t0 = time.perf_counter()
            codec = (MimiCodec(model_id, device, args.mimi_codebooks) if CODECS.get(model_id) == "mimi"
                     else NemoCodec(model_id, device))
            rec["load_secs"] = round(time.perf_counter() - t0, 1)
            rec["codec_sr"] = codec.sr
            codec.decode(codec.encode(resample(clips[0]["wav"], clips[0]["sr"], codec.sr)))  # warm-up
            rows, total_audio, total_run, peak = [], 0.0, 0.0, 0.0
            for c in clips:
                x = resample(c["wav"], c["sr"], codec.sr)
                with gpu_timer() as te:
                    codes = codec.encode(x)
                with gpu_timer() as td:
                    y = codec.decode(codes)
                shape = codec.code_shape(codes)
                row = {"id": c["id"], "dur": round(c["dur"], 3), "enc_secs": te["secs"], "dec_secs": td["secs"],
                       "enc_rtf": te["secs"] / c["dur"], "dec_rtf": td["secs"] / c["dur"],
                       "codebooks": int(shape[1]) if len(shape) > 2 else None,
                       "frames_per_sec": shape[-1] / c["dur"]}
                row.update(codec_metrics(c["wav"], c["sr"], y, codec.sr))
                write_wav_atomic(audio_dir / f"{c['id']}_orig.wav", resample(c["wav"], c["sr"], codec.sr), codec.sr)
                write_wav_atomic(audio_dir / f"{c['id']}_recon.wav", y, codec.sr)
                rows.append(row)
                total_audio += c["dur"]
                total_run += te["secs"] + td["secs"]
                peak = max(peak, te["peak_vram_mb"] or 0, td["peak_vram_mb"] or 0)
            rec.update(status="ok", rows=rows, audio_secs=total_audio, run_secs=total_run,
                       peak_vram_mb=peak, est_cu=est_cu(total_run, args.cu_per_hour),
                       min_overlap_ratio=min(r["overlap_ratio"] for r in rows),
                       **{f"mean_{k}": _nanmean([r.get(k) for r in rows]) for k in CODEC_KEYS})
        except Exception as e:
            rec.update(status="oom" if is_oom(e) else "error", error=repr(e), traceback=traceback.format_exc())
            print(f"[codecs] {model_id}: {rec['status']}: {e!r}")
        rec["versions"] = versions("torch", "transformers", "nemo_toolkit", "librosa")
        write_json_atomic(unit, rec)
        print(f"[codecs] {model_id}: {rec['status']} SI-SNR {rec.get('mean_si_snr_db', float('nan')):.2f} dB, "
              f"F0 corr {rec.get('mean_f0_corr', float('nan')):.3f}")
        del codec
        free_memory()


CODEC_KEYS = ("len_delta_secs", "overlap_ratio", "si_snr_db", "log_mel_l1", "f0_corr", "f0_rmse_hz", "f0_rmse_cents", "f0_vde",
              "pesq_wb", "stoi", "enc_rtf", "dec_rtf", "frames_per_sec", "codebooks")


def _nanmean(xs):
    vals = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


# =========================================================================== lm
def bits_per_byte(total_nll_nats: float, total_utf8_bytes: int) -> float:
    return total_nll_nats / (total_utf8_bytes * math.log(2))


def text_stats(texts: list[str]) -> dict:
    return {"n_texts": len(texts), "total_bytes": sum(len(t.encode("utf-8")) for t in texts),
            "total_chars": sum(len(t) for t in texts), "total_words": sum(len(t.split()) for t in texts)}


def fertility(n_tokens: int, st: dict) -> dict:
    def ratio(d):
        return n_tokens / d if d else None

    return {"total_tokens": n_tokens, "tokens_per_word": ratio(st["total_words"]),
            "tokens_per_byte": ratio(st["total_bytes"]), "tokens_per_char": ratio(st["total_chars"])}


def lm_summary(total_nll: float, scored_tokens: int, st: dict) -> dict:
    """Corpus-level scores; None (JSON null) where a denominator is 0."""
    def _exp(x):
        try:
            return math.exp(x)
        except OverflowError:
            return None

    return {"total_nll_nats": total_nll, "scored_tokens": scored_tokens,
            "bits_per_byte": bits_per_byte(total_nll, st["total_bytes"]) if st["total_bytes"] else None,
            "token_ppl": _exp(total_nll / scored_tokens) if scored_tokens else None,
            "word_ppl": _exp(total_nll / st["total_words"]) if st["total_words"] else None}


def lm_prefix(tok) -> tuple[list[int], str]:
    """BOS if the tokenizer has one, else its EOS/document separator (Qwen base has no BOS),
    so the text's first token is scored too. With neither, the first token of each text
    cannot be scored (see score_lm's unscored_first_tokens)."""
    if tok.bos_token_id is not None:
        return [tok.bos_token_id], "bos"
    if tok.eos_token_id is not None:
        return [tok.eos_token_id], "eos"
    return [], "none"


def lm_windows(seq_len: int, max_len: int) -> list[tuple[int, int, int]]:
    """Overlapping windows over one sequence (prefix + text tokens) for full-text scoring.

    Returns (start, end, first_target): the model sees seq[start:end] (end - start <= max_len)
    and only the targets at positions first_target..end-1 are scored, so every position
    1..seq_len-1 is scored exactly once, each with at least max_len - stride tokens of
    context after the first window. stride = max_len // 2."""
    if max_len < 2:
        raise ValueError(f"max_len must be >= 2 (got {max_len})")
    stride = max(1, max_len // 2)
    out, prev_end, start = [], 1, 0
    while prev_end < seq_len:
        end = min(start + max_len, seq_len)
        out.append((start, end, prev_end))
        prev_end = end
        start += stride
    return out


def score_lm(model, tok, texts, prefix, bs: int, max_len: int, device) -> dict:
    """Total NLL (nats) over every token of every text.

    Each text becomes prefix + its tokens, split into overlapping windows of at most max_len
    tokens (lm_windows); a target token is scored once, in the first window that reaches it.
    Windows are batched longest first with right padding; CUDA OOM (including while moving a
    batch to the device) halves the batch size. With prefix == [] the first token of each
    non-empty text has no context and is not scored: counted in unscored_first_tokens."""
    import torch
    import torch.nn.functional as F

    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    items, n_tokens, unscored_first = [], 0, 0
    for t in texts:
        toks = tok(t, add_special_tokens=False)["input_ids"]
        n_tokens += len(toks)
        if not toks:
            continue
        if not prefix:
            unscored_first += 1
        seq = list(prefix) + list(toks)
        for a, b, first in lm_windows(len(seq), max_len):
            items.append((seq[a:b], first - a))  # (window ids, first scored position in the window)
    order = sorted(range(len(items)), key=lambda k: -len(items[k][0]))
    total, scored, i, min_bs = 0.0, 0, 0, bs
    while i < len(order):
        idx = order[i:i + bs]
        L = max(len(items[j][0]) for j in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        tgt = torch.zeros((len(idx), L), dtype=torch.float32)
        for r, j in enumerate(idx):
            w, first = items[j]
            x[r, :len(w)] = torch.tensor(w)
            m[r, :len(w)] = 1
            tgt[r, first:len(w)] = 1
        try:
            x, m, tgt = x.to(device), m.to(device), tgt.to(device)
            with torch.inference_mode():
                logits = model(input_ids=x, attention_mask=m).logits[:, :-1]
                nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                      reduction="none").view(len(idx), -1)
                mask = tgt[:, 1:]
                total += float((nll * mask).sum())
                scored += int(mask.sum())
        except Exception as e:
            if not is_oom(e) or bs == 1:
                raise
            bs //= 2
            min_bs = min(min_bs, bs)
            del x, m, tgt
            free_memory()
            print(f"    OOM, batch -> {bs}")
            continue
        i += len(idx)
    expected = n_tokens - unscored_first
    if scored != expected:
        raise RuntimeError(f"scored {scored} targets, expected {expected} ({n_tokens} tokens - {unscored_first})")
    return {"total_nll": total, "scored_tokens": scored, "batch_size": min_bs, "total_tokens": n_tokens,
            "unscored_first_tokens": unscored_first, "n_windows": len(items),
            "window_stride": max(1, max_len // 2), "max_len": max_len}


def is_gated_error(e: BaseException) -> bool:
    name = type(e).__name__
    msg = str(e).lower()
    return name in ("GatedRepoError", "RepositoryNotFoundError") or any(
        s in msg for s in ("401", "403", "gated", "restricted", "access to model", "authenticated"))


def cmd_lm(args, out: Path):
    n = args.lm_n or (50 if args.quick else 300)
    todo = [m for m in args.lms if not unit_done(out / "lm" / f"{slug(m)}.json")]
    for m in args.lms:
        if m not in todo:
            print(f"[lm] {m}: done")
    if not todo:
        return
    texts = load_twi_texts(n, args.seed, args.lm_text_file, path=args.waxal_parquet)
    st = text_stats(texts)
    print(f"[lm] {st['n_texts']} Twi texts, {st['total_bytes']} UTF-8 bytes, {st['total_words']} words")
    if not texts or not st["total_bytes"]:
        raise SystemExit("[lm] no Twi text to score (empty WAXAL selection / --lm-text-file)")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    tv = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    dtype_kw = "dtype" if tv >= (4, 56) else "torch_dtype"
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    token = os.environ.get("HF_TOKEN") or None
    for model_id in todo:
        unit = out / "lm" / f"{slug(model_id)}.json"
        rec = base_record(args, model=model_id, **st, dtype=str(dtype), versions=versions("torch", "transformers"))
        model = None
        try:
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(model_id, token=token)
            rec.update(fertility(sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts), st))
            model = AutoModelForCausalLM.from_pretrained(model_id, token=token, **{dtype_kw: dtype}).to(args.device).eval()
            rec["load_secs"] = round(time.perf_counter() - t0, 1)
            prefix, rec["prefix"] = lm_prefix(tok)
            if not prefix:
                rec["prefix_warning"] = ("tokenizer has no BOS/EOS: the first token of each text is unscored "
                                         "but its bytes stay in bits_per_byte's denominator")
                print(f"[lm] {model_id}: WARNING {rec['prefix_warning']}")
            with gpu_timer() as g:
                sc = score_lm(model, tok, texts, prefix, args.lm_batch, args.lm_max_len, args.device)
            rec.update(lm_summary(sc["total_nll"], sc["scored_tokens"], st), status="ok", run_secs=g["secs"],
                       peak_vram_mb=g["peak_vram_mb"], batch_size=sc["batch_size"],
                       unscored_first_tokens=sc["unscored_first_tokens"], n_windows=sc["n_windows"],
                       window_stride=sc["window_stride"], max_len=sc["max_len"],
                       est_cu=est_cu(g["secs"], args.cu_per_hour),
                       n_params=sum(p.numel() for p in model.parameters()))
        except Exception as e:
            status = "skipped_gated" if is_gated_error(e) else ("oom" if is_oom(e) else "error")
            rec.update(status=status, error=repr(e)[:2000])
            if status == "error":
                rec["traceback"] = traceback.format_exc()
        write_json_atomic(unit, rec)
        print(f"[lm] {model_id}: {rec['status']}"
              + (f" bpb {_fmt(rec['bits_per_byte'])}, {_fmt(rec['tokens_per_word'], 2)} tok/word"
               if rec["status"] == "ok" else ""))
        del model
        free_memory()


# =========================================================================== f5
def f5_ref_text(ref_text: str) -> str:
    """F5's own ref-text fix-ups: end with '. ' (preprocess_ref_audio_text), so the
    generated text doesn't run straight on from the reference transcript."""
    t = (ref_text or "").strip()
    if not t:
        raise ValueError("F5 needs an explicit reference transcript (an empty one triggers a Whisper download)")
    if not t.endswith(". ") and not t.endswith("。"):
        t = t + " " if t.endswith(".") else t + ". "
    return t


def f5_effective_speed(gen_text: str, speed: float = 1.0) -> float:
    """F5 1.2.0 slows very short texts (< 10 UTF-8 bytes) to 0.3x speed."""
    return speed * 0.3 if len(gen_text.encode("utf-8")) < 10 else speed


def f5_duration_frames(ref_frames: int, ref_text: str, gen_text: str, speed: float = 1.0) -> int:
    """F5 1.2.0 infer_batch_process duration estimate (mel frames incl. the reference):
    proportional to UTF-8 bytes, so 2-byte letters like ɛ/ɔ count double."""
    speed = f5_effective_speed(gen_text, speed)
    ref_len, gen_len = len(ref_text.encode("utf-8")), len(gen_text.encode("utf-8"))
    return ref_frames + int(ref_frames / ref_len * gen_len / speed)


def f5_char_duration_frames(ref_frames: int, ref_text: str, gen_text: str, speed: float = 1.0) -> int:
    """Counterfactual estimate by characters instead of bytes (for spotting ɛ/ɔ padding),
    with exactly the same speed / short-text rule as f5_duration_frames."""
    speed = f5_effective_speed(gen_text, speed)
    return ref_frames + int(ref_frames / len(ref_text) * len(gen_text) / speed)


def prepare_f5_batch(ref_text: str, texts: list[str], ref_frames: int, speed: float = 1.0) -> dict:
    """Inputs for one batched CFM.sample call that shares one reference clip."""
    ref_text = f5_ref_text(ref_text)
    durations = [f5_duration_frames(ref_frames, ref_text, t, speed) for t in texts]
    return {"ref_text": ref_text, "texts": [ref_text + t for t in texts], "durations": durations,
            "gen_frames": [d - ref_frames for d in durations],
            "est_secs": [(d - ref_frames) * F5_HOP / F5_SR for d in durations]}


def f5_bucket_batches(items: list[str], batch_size: int, frames: list[int]) -> list[list[str]]:
    """Length-bucketed batches: items sorted by estimated mel frames (longest first, ties
    in input order), then cut into batch_size groups. CFM.sample pads every item to the
    batch's longest duration and F5TTS_v1_Base runs attention unmasked, so every padded
    frame costs as much as a real one; grouping similar lengths removes most of it."""
    order = sorted(range(len(items)), key=lambda i: -frames[i])
    return [[items[i] for i in order[k:k + batch_size]] for k in range(0, len(order), batch_size)]


def f5_padding(durations: list[int]) -> dict:
    """Mel frames CFM.sample computes for one batch (every item padded to the longest,
    reference included) vs. the frames the items need."""
    padded, useful = len(durations) * max(durations), sum(durations)
    return {"frames_padded": padded, "frames_useful": useful}


def load_ref_audio(path: str, target_sr: int = F5_SR, max_sec: float = F5_MAX_REF_SEC, target_rms=0.1):
    """Reference clip via soundfile (no torchaudio/torchcodec), mono, resampled, clipped to
    max_sec like F5 does, RMS raised to target_rms. Returns (wav, rms_before)."""
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = resample(wav, sr, target_sr)[: int(max_sec * target_sr)]
    rms = float(np.sqrt(np.mean(np.square(wav)))) if len(wav) else 0.0
    if 0 < rms < target_rms:
        wav = wav * (target_rms / rms)
    return wav.astype(np.float32), rms


def f5_ckpt_complete(p: Path) -> bool:
    """A torch zip checkpoint that finished writing: valid zip with a non-empty data.pkl and at
    least one tensor storage record (<archive>/data/<key>). Reads only the zip directory."""
    import zipfile

    try:
        if not zipfile.is_zipfile(p):
            return False
        with zipfile.ZipFile(p) as z:
            infos = z.infolist()
    except (OSError, zipfile.BadZipFile):
        return False
    pkl = any(i.filename.endswith("data.pkl") and i.file_size > 0 for i in infos)
    storage = any(re.search(r"(^|/)data/[^/]+$", i.filename) for i in infos)
    return pkl and storage


def find_f5_twi(twi_dir: Path, local_dir: Path) -> dict | None:
    """Lightweight restore of the Twi voice from its Drive folder: copy the small files
    (extended vocab.txt, ref.wav, ref.txt) locally and list every complete checkpoint
    (model_backup_{a,b}.pt / model_last.pt) newest first; they load straight from Drive
    (no 5 GB copy), and cmd_f5 tries the next one if the newest fails to load.

    A small file that is missing in twi_dir is removed from local_dir, so a rerun never
    inherits another source's ref.wav/ref.txt."""
    import shutil

    twi_dir = Path(twi_dir)
    if not twi_dir.is_dir() or not (twi_dir / "vocab.txt").exists():
        return None
    cands = [twi_dir / n for n in F5_BACKUP_SLOTS if (twi_dir / n).exists()]
    good = [p for p in sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True) if f5_ckpt_complete(p)]
    if not good:
        return None
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    for name in F5_SMALL_FILES:
        if (twi_dir / name).exists():
            tmp = local_dir / (name + ".tmp")
            shutil.copyfile(twi_dir / name, tmp)
            os.replace(tmp, local_dir / name)
        elif (local_dir / name).exists():
            (local_dir / name).unlink()
    ref_txt = local_dir / "ref.txt"
    ref_text = ref_txt.read_text(encoding="utf-8").strip() if ref_txt.exists() else None
    return {"ckpts": [str(p) for p in good], "ckpt": str(good[0]), "vocab": str(local_dir / "vocab.txt"),
            "ref_wav": str(local_dir / "ref.wav") if (local_dir / "ref.wav").exists() else None,
            "ref_text": ref_text or None,
            "skipped_incomplete": [str(p) for p in cands if str(p) not in {str(g) for g in good}]}


def f5_bundled_en_ref() -> str:
    from importlib.resources import files
    return str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav"))


class F5Batch:
    """Batched F5-TTS: one CFM.sample call per batch of texts sharing one reference clip.

    F5's own infer_process runs one text at a time; CFM.sample already takes a batch
    (cond b x n, list of texts, per-item durations). Classifier-free guidance doubles
    the batch inside, so memory grows ~2x per item."""

    def __init__(self, ckpt: str, vocab: str, device: str, use_ema=True):
        from f5_tts.api import F5TTS
        import torch

        self.api = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt, vocab_file=vocab, device=device, use_ema=use_ema)
        self.model, self.vocoder, self.device, self.torch = self.api.ema_model, self.api.vocoder, device, torch
        self.dtype = str(next(self.model.parameters()).dtype).replace("torch.", "")

    def est_frames(self, ref_wav: np.ndarray, ref_text: str, texts: list[str], speed: float = 1.0) -> list[int]:
        """Mel frames (reference included) CFM.sample will use for each text."""
        from f5_tts.model.utils import convert_char_to_pinyin

        ref_frames = len(ref_wav) // F5_HOP
        b = prepare_f5_batch(ref_text, texts, ref_frames, speed)
        chars = convert_char_to_pinyin(b["texts"])
        return [max(d, len(c) + 1, ref_frames + 1) for d, c in zip(b["durations"], chars)]

    def synth(self, ref_wav: np.ndarray, ref_rms: float, ref_text: str, texts: list[str],
              nfe: int = 32, cfg: float = 2.0, sway: float = -1.0, speed: float = 1.0, seed: int | None = 0):
        from f5_tts.model.utils import convert_char_to_pinyin

        torch = self.torch
        ref_frames = len(ref_wav) // F5_HOP
        b = prepare_f5_batch(ref_text, texts, ref_frames, speed)
        char_lists = convert_char_to_pinyin(b["texts"])
        cond = torch.from_numpy(ref_wav).to(self.device).unsqueeze(0).repeat(len(texts), 1)
        dur = torch.tensor(b["durations"], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            mel, _ = self.model.sample(cond=cond, text=char_lists, duration=dur, steps=nfe,
                                       cfg_strength=cfg, sway_sampling_coef=sway, seed=seed)
            mel = mel.to(torch.float32)
            waves = []
            # CFM.sample stretches a duration to at least len(text)+1 / ref length+1.
            b["eff_durations"] = [max(d, len(c) + 1, ref_frames + 1) for d, c in zip(b["durations"], char_lists)]
            for i, d_eff in enumerate(b["eff_durations"]):
                w = self.vocoder.decode(mel[i:i + 1, ref_frames:d_eff].permute(0, 2, 1))
                w = w.squeeze().float().cpu().numpy()
                if ref_rms < 0.1:
                    w = w * ref_rms / 0.1
                waves.append(w)
        return waves, b


def resolve_f5_ckpt(name: str, args, out: Path) -> dict:
    if name == "pretrained":
        return {"ckpt_name": "pretrained", "ckpts": [""], "ckpt": "", "vocab": "", "fallback": False}
    found = find_f5_twi(Path(args.f5_twi_dir), Path(args.f5_local_dir))
    if found:
        return {"ckpt_name": "twi", **found, "fallback": False}
    msg = (f"Twi F5 voice not found or incomplete in {args.f5_twi_dir} "
           f"(need vocab.txt + a complete {'/'.join(F5_BACKUP_SLOTS)}); FALLING BACK to pretrained F5TTS_v1_Base")
    print(f"[f5] WARNING: {msg}")
    return f5_pretrained_fallback(msg)


def f5_pretrained_fallback(reason: str, failures: list | None = None) -> dict:
    return {"ckpt_name": "pretrained", "ckpts": [""], "ckpt": "", "vocab": "", "fallback": True,
            "fallback_reason": reason, "ckpt_failures": list(failures or [])}


def f5_tag(info: dict) -> str:
    return info["ckpt_name"] + ("_fallback" if info["fallback"] else "")


def load_f5_model(info: dict, device: str, use_ema: bool = True):
    """Load the first checkpoint in info["ckpts"] that works (newest first). If every Twi slot
    fails, fall back to pretrained F5TTS_v1_Base. Returns (model, info with ckpt_loaded and
    ckpt_failures). Raises if the pretrained model itself cannot load; an OOM is re-raised at once."""
    failures = list(info.get("ckpt_failures", []))
    for ckpt in info.get("ckpts") or [info.get("ckpt", "")]:
        try:
            model = F5Batch(ckpt, info["vocab"] if ckpt else "", device, use_ema=use_ema)
            return model, {**info, "ckpt": ckpt, "ckpt_loaded": ckpt or "pretrained:F5TTS_v1_Base",
                           "ckpt_failures": failures}
        except Exception as e:
            if is_oom(e) or not ckpt:
                raise
            failures.append({"ckpt": ckpt, "error": repr(e)[:500]})
            print(f"[f5] WARNING: could not load {ckpt}: {e!r}; trying the next slot")
            free_memory()
    msg = (f"every Twi checkpoint failed to load ({', '.join(f['ckpt'] for f in failures)}); "
           "FALLING BACK to pretrained F5TTS_v1_Base")
    print(f"[f5] WARNING: {msg}")
    fb = f5_pretrained_fallback(msg, failures)
    model = F5Batch("", "", device, use_ema=use_ema)
    return model, {**fb, "ckpt_loaded": "pretrained:F5TTS_v1_Base"}


def f5_batch_sizes(args) -> list[int]:
    """Batch sizes ascending and unique (the sweep stops at the first OOM)."""
    sizes = args.f5_batch_sizes or ([1, 2, 4] if args.quick else [1, 2, 4, 8, 16])
    if any(int(b) < 1 for b in sizes):
        raise SystemExit(f"--f5-batch-sizes must be positive integers (got {sizes})")
    return sorted({int(b) for b in sizes})


def f5_units(out: Path, tag: str, batch_sizes: list[int], nfe: int, bucket: bool = True) -> tuple[dict, Path]:
    """Unbucketed sweeps (the pre-2026-12-18 behaviour) keep the old file names; bucketed
    ones get a __bucketed suffix so the two never resume into each other."""
    sfx = "__bucketed" if bucket else ""
    sweep = {B: out / "f5" / "throughput" / f"{tag}__b{B}__nfe{nfe}{sfx}.json" for B in batch_sizes}
    return sweep, out / "f5" / "en_to_twi" / f"{tag}.json"


def f5_todo(sweep_units: dict, clone_unit: Path) -> tuple[list[int], bool]:
    oom_at = min([B for B, p in sweep_units.items() if (read_json(p) or {}).get("status") == "oom"], default=None)
    sweep_todo = [B for B in sorted(sweep_units) if not unit_done(sweep_units[B]) and (oom_at is None or B < oom_at)]
    return sweep_todo, not unit_done(clone_unit)


def check_ref_audio(wav: np.ndarray, rms: float, path: str):
    if len(wav) == 0 or not rms > 0:
        raise ValueError(f"reference audio {path} is empty or silent ({len(wav)} samples, rms {rms})")


def f5_fail_record(args, e: BaseException, stage: str, **extra) -> dict:
    rec = base_record(args, **extra)
    rec.update(status="oom" if is_oom(e) else "error", stage=stage, error=repr(e)[:2000])
    if rec["status"] == "error":
        rec["traceback"] = traceback.format_exc()[-8000:]
    return rec


def speech_secs(wav: np.ndarray, sr: int = F5_SR, top_db=40) -> tuple[float, float]:
    """(speech duration after trimming leading/trailing silence, trailing silence seconds)."""
    import librosa

    if len(wav) == 0:
        return 0.0, 0.0
    _, (a, b) = librosa.effects.trim(wav, top_db=top_db)
    return (b - a) / sr, (len(wav) - b) / sr


def cmd_f5(args, out: Path):
    batch_sizes = f5_batch_sizes(args)
    n_clone = args.f5_clone_n or (3 if args.quick else 10)
    n_per_b = args.f5_sweep_n or (4 if args.quick else 16)  # utterances timed per batch size (at least one batch)
    bucket = not args.f5_no_bucket
    use_ema = not getattr(args, "f5_no_ema", False)
    # --en-ref and --en-ref-text go together; neither means F5's bundled clip and its transcript.
    if bool(args.en_ref) != bool(args.en_ref_text):
        raise SystemExit("--en-ref and --en-ref-text must be given together (F5 would otherwise transcribe "
                         "the clip with Whisper, or pair a transcript with the wrong clip)")
    for name in args.f5_ckpts:
        info = resolve_f5_ckpt(name, args, out)
        tag = f5_tag(info)
        sweep_units, clone_unit = f5_units(out, tag, batch_sizes, args.f5_nfe, bucket)
        sweep_todo, clone_todo = f5_todo(sweep_units, clone_unit)
        if not sweep_todo and not clone_todo:
            print(f"[f5] {tag}: done")
            continue
        en_ref = args.en_ref or f5_bundled_en_ref()
        en_text = args.en_ref_text or F5_EN_REF_TEXT
        sents = twi_sentences(max(n_per_b, max(batch_sizes), n_clone), args.seed, args.f5_text_file,
                              path=args.waxal_parquet)
        if not sents:
            raise SystemExit("[f5] no Twi sentences (empty --f5-text-file or WAXAL selection)")

        def write_fail(units, e, stage, **extra):
            for u in units:
                write_json_atomic(u, f5_fail_record(args, e, stage, **extra))
            print(f"[f5] {tag}: {stage} failed: {e!r}")

        # load: newest complete Twi slot first, then the older ones, then pretrained
        t0 = time.perf_counter()
        try:
            f5, info = load_f5_model(info, args.device, use_ema=use_ema)
        except Exception as e:
            write_fail([sweep_units[B] for B in sweep_todo] + ([clone_unit] if clone_todo else []), e, "load",
                       check="f5", ckpt_name=info["ckpt_name"], fallback=info["fallback"], use_ema=use_ema)
            free_memory()
            continue
        if f5_tag(info) != tag:  # every Twi slot failed: results go to the pretrained_fallback units
            tag = f5_tag(info)
            sweep_units, clone_unit = f5_units(out, tag, batch_sizes, args.f5_nfe, bucket)
            sweep_todo, clone_todo = f5_todo(sweep_units, clone_unit)
        load_secs = round(time.perf_counter() - t0, 1)
        common = {k: v for k, v in info.items() if k not in ("ref_text",)}
        common.update(load_secs=load_secs, nfe=args.f5_nfe, use_ema=use_ema, bucketed=bucket,
                      model_dtype=getattr(f5, "dtype", None),
                      versions=versions("torch", "torchaudio", "f5-tts"))

        # (a) speed sweep with the voice's own reference (Twi ref.wav, else F5's English one)
        if sweep_todo:
            own_ref = bool(info.get("ref_wav") and info.get("ref_text"))
            ref_source, ref_note = ("twi_dir", None) if own_ref else ("bundled_en_fallback", "no ref.wav+ref.txt")
            ref_path, ref_text = (info["ref_wav"], info["ref_text"]) if own_ref else (f5_bundled_en_ref(), F5_EN_REF_TEXT)
            stage = "warmup"
            try:
                ref_wav, ref_rms = load_ref_audio(ref_path)
                try:
                    check_ref_audio(ref_wav, ref_rms, ref_path)
                except ValueError as bad:
                    if not own_ref:
                        raise
                    ref_source, ref_note = "bundled_en_fallback", str(bad)
                    ref_path, ref_text = f5_bundled_en_ref(), F5_EN_REF_TEXT
                    ref_wav, ref_rms = load_ref_audio(ref_path)
                    check_ref_audio(ref_wav, ref_rms, ref_path)
                if ref_source != "twi_dir":
                    print(f"[f5] {tag}: WARNING sweep uses F5's bundled English reference ({ref_note})")
                f5.synth(ref_wav, ref_rms, ref_text, sents[:1], nfe=args.f5_nfe, seed=args.seed)  # warm-up
            except Exception as e:
                write_fail([sweep_units[B] for B in sweep_todo], e, stage, check="f5_throughput",
                           ref=ref_path, ref_source=ref_source, **common)
                sweep_todo = []
                free_memory()
        for B in sweep_todo:
            rec = base_record(args, check="f5_throughput", batch_size=B, ref=ref_path, ref_source=ref_source,
                              ref_source_note=ref_note, **common)
            items = (sents * (1 + max(n_per_b, B) // len(sents)))[: max(n_per_b, B)]
            rows, peak = [], 0.0
            try:
                if bucket:
                    batches = f5_bucket_batches(items, B, f5.est_frames(ref_wav, ref_text, items))
                else:
                    batches = [items[i:i + B] for i in range(0, len(items), B)]
                rec["ref_frames"] = len(ref_wav) // F5_HOP
                for bt in batches:
                    with gpu_timer() as g:
                        waves, b = f5.synth(ref_wav, ref_rms, ref_text, bt, nfe=args.f5_nfe, seed=args.seed)
                    audio = [len(w) / F5_SR for w in waves]
                    rows.append({"items": len(bt), "secs": g["secs"], "audio_secs": sum(audio),
                                 "min_dur": min(audio), "max_dur": max(audio), "peak_vram_mb": g["peak_vram_mb"],
                                 **f5_padding(b.get("eff_durations") or b["durations"])})
                    peak = max(peak, g["peak_vram_mb"] or 0)
                rec.update(f5_sweep_summary(rows, args.cu_per_hour), status="ok", stage="sweep", rows=rows,
                           peak_vram_mb=peak)
            except Exception as e:
                rec.update(f5_fail_record(args, e, "sweep"), rows=rows)
            write_json_atomic(sweep_units[B], rec)
            print(f"[f5] {tag} B={B}: {rec['status']}"
                  + (f" RTF {rec['rtf']:.3f}, {rec['audio_hours_per_gpu_hour']:.1f} audio-h/GPU-h, "
                     f"peak {peak:.0f} MB" if rec["status"] == "ok" else f" {rec.get('error')}"))
            free_memory()
            if rec["status"] == "oom":
                print(f"[f5] {tag}: OOM at batch {B}, skipping larger batches")
                break

        # (b) English reference -> Twi speech
        if clone_todo:
            rec = base_record(args, check="f5_en_to_twi", en_ref=en_ref, en_ref_text=en_text,
                              ref_source="en_ref_arg" if args.en_ref else "bundled_en", **common)
            rows = []
            wav_dir = out / "f5" / "en_to_twi"
            try:
                ew, erms = load_ref_audio(en_ref)
                check_ref_audio(ew, erms, en_ref)
                ref_frames = len(ew) // F5_HOP
                rec["ref_secs"] = len(ew) / F5_SR
                for i, s in enumerate(sents[:n_clone]):
                    with gpu_timer() as g:
                        waves, b = f5.synth(ew, erms, en_text, [s], nfe=args.f5_nfe, seed=args.seed)
                    w = waves[0]
                    sp, trail = speech_secs(w)
                    wav_path = write_wav_atomic(wav_dir / f"{tag}_{i:02d}.wav", w, F5_SR)
                    rows.append({"i": i, "text": s, "chars": len(s), "utf8_bytes": len(s.encode("utf-8")),
                                 "open_vowels": sum(s.count(c) for c in "ɛɔƐƆ"),
                                 "est_secs_bytes": b["est_secs"][0],
                                 "est_secs_chars": (f5_char_duration_frames(ref_frames, b["ref_text"], s)
                                                    - ref_frames) * F5_HOP / F5_SR,
                                 "audio_secs": len(w) / F5_SR, "speech_secs": sp, "trailing_silence_secs": trail,
                                 "secs_per_char": sp / max(1, len(s)), "run_secs": g["secs"],
                                 "peak_vram_mb": g["peak_vram_mb"], "wav": wav_path.name})
                run = sum(r["run_secs"] for r in rows)
                rec.update(status="ok", stage="en_to_twi", rows=rows, run_secs=run,
                           est_cu=est_cu(run, args.cu_per_hour),
                           mean_speech_secs_per_char=_nanmean([r["secs_per_char"] for r in rows]),
                           mean_trailing_silence_secs=_nanmean([r["trailing_silence_secs"] for r in rows]),
                           bytes_over_chars_duration=_nanmean([r["est_secs_bytes"] / r["est_secs_chars"]
                                                               for r in rows if r["est_secs_chars"] > 0]))
            except Exception as e:
                rec.update(f5_fail_record(args, e, "en_to_twi"), rows=rows)
            write_json_atomic(clone_unit, rec)
            print(f"[f5] {tag} EN->Twi: {rec['status']}, {len(rows)} clips -> {wav_dir}")
        del f5
        free_memory()


def f5_sweep_summary(rows: list[dict], cu_per_hour: float) -> dict:
    secs = sum(r["secs"] for r in rows)
    audio = sum(r["audio_secs"] for r in rows)
    ah_per_h = audio / secs if secs else float("nan")
    return {"run_secs": secs, "audio_secs": audio, "n_items": sum(r["items"] for r in rows),
            "rtf": secs / audio if audio else float("nan"),
            "audio_hours_per_gpu_hour": ah_per_h,
            "cu_per_100h_audio": 100 / ah_per_h * cu_per_hour if ah_per_h else float("nan"),
            "mean_batch_latency_secs": secs / len(rows) if rows else float("nan"),
            "min_dur": min(r["min_dur"] for r in rows), "max_dur": max(r["max_dur"] for r in rows),
            "est_cu": est_cu(secs, cu_per_hour), **f5_frame_stats(rows, secs)}


def f5_frame_stats(rows: list[dict], secs: float) -> dict:
    """Share of computed mel frames that were batch padding, and GPU ms per 1000 computed
    frames (flat across batch sizes = batching only adds padding; rising = the GPU is
    already saturated at batch 1 and slows per frame, e.g. an L4 at its 72 W power cap)."""
    if not rows or any("frames_padded" not in r for r in rows):
        return {}
    padded = sum(r["frames_padded"] for r in rows)
    useful = sum(r["frames_useful"] for r in rows)
    return {"frames_padded": padded, "frames_useful": useful,
            "pad_waste_frac": 1 - useful / padded if padded else float("nan"),
            "ms_per_kframe": 1e6 * secs / padded if padded else float("nan")}


# =========================================================================== summary
def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "-" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def _table(rows: list[dict], cols: list[str]) -> list[str]:
    if not rows:
        return ["_no results yet_", ""]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return lines + [""]


def collect(out: Path) -> dict:
    import csv

    res = {"out": str(out), "asr": [], "codecs": [], "lm": [], "f5_throughput": [], "f5_en_to_twi": [],
           "cosyvoice3": None}
    asr = out / "asr" / "asr_comparison_summary.csv"
    if asr.exists():
        with open(asr, encoding="utf-8") as f:
            res["asr"] = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]
    for p in sorted((out / "codecs").glob("*/result.json")):
        d = read_json(p) or {}
        res["codecs"].append({k: v for k, v in d.items() if k not in ("rows", "traceback")})
    for p in sorted((out / "lm").glob("*.json")):
        d = read_json(p) or {}
        res["lm"].append({k: v for k, v in d.items() if k != "traceback"})
    for p in sorted((out / "f5" / "throughput").glob("*.json")):
        d = read_json(p) or {}
        res["f5_throughput"].append({k: v for k, v in d.items() if k != "rows"})
    res["f5_throughput"].sort(key=lambda r: (str(r.get("ckpt_name")), bool(r.get("bucketed")), r.get("batch_size") or 0))
    for p in sorted((out / "f5" / "en_to_twi").glob("*.json")):
        d = read_json(p) or {}
        res["f5_en_to_twi"].append({k: v for k, v in d.items() if k != "rows"})
    cv = read_json(out / "cosyvoice3" / "results.json")
    if cv:
        res["cosyvoice3"] = {k: v for k, v in cv.items() if k not in ("rows", "traceback")}
    secs = [r.get("run_secs") or 0 for sec in ("codecs", "lm", "f5_throughput", "f5_en_to_twi") for r in res[sec]]
    if res["cosyvoice3"]:
        secs.append(res["cosyvoice3"].get("run_secs") or 0)
    res["gpu_run_secs_total"] = float(sum(secs))
    return res


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def render_md(res: dict, cu_per_hour: float) -> str:
    L = ["# Phase 0 full-duplex checks", "", f"Results folder: `{res['out']}`", ""]
    L += ["## ASR (scripts/compare_asr.py, WAXAL Akan test)", ""]
    L += _table(res["asr"], ["model", "lang", "clips", "WER", "CER", "rtf", "errors"])
    L += ["## Codecs (encode -> decode, metrics at 16 kHz)", ""]
    L += _table(res["codecs"], ["model", "status", "n_clips", "mean_codebooks", "mean_frames_per_sec",
                                "mean_len_delta_secs", "mean_overlap_ratio", "mean_si_snr_db", "mean_log_mel_l1", "mean_f0_corr", "mean_f0_rmse_cents",
                                "mean_f0_vde", "mean_pesq_wb", "mean_stoi", "mean_enc_rtf", "mean_dec_rtf",
                                "peak_vram_mb"])
    L += ["## 0.6–1.7B LLMs on WAXAL Akan/Twi text (base models + Llama-3.2-1B-Instruct, the F-Actor reference)", "",
          "bits_per_byte = total NLL (nats) / (UTF-8 bytes x ln 2) over every token (sliding windows); "
          "comparable across tokenizers. token_ppl is not. unscored_first_tokens > 0 means the tokenizer "
          "has no BOS/EOS, so each text's first token was not scored.", ""]
    L += _table(res["lm"], ["model", "status", "tokens_per_word", "tokens_per_byte", "bits_per_byte",
                            "word_ppl", "token_ppl", "unscored_first_tokens", "peak_vram_mb", "run_secs"])
    L += ["## F5-TTS batched throughput", ""]
    L += _table(res["f5_throughput"], ["ckpt_name", "fallback", "ckpt_loaded", "ref_source", "bucketed", "batch_size",
                                       "status", "stage", "nfe", "rtf",
                                       "audio_hours_per_gpu_hour", "cu_per_100h_audio", "mean_batch_latency_secs",
                                       "pad_waste_frac", "ms_per_kframe", "peak_vram_mb"])
    L += ["## F5-TTS English reference -> Twi", ""]
    L += _table(res["f5_en_to_twi"], ["ckpt_name", "fallback", "ckpt_loaded", "status", "stage", "mean_speech_secs_per_char",
                                      "mean_trailing_silence_secs", "bytes_over_chars_duration", "run_secs"])
    L += ["## CosyVoice 3 (isolated venv, English streaming)", ""]
    cv = res["cosyvoice3"]
    L += _table([cv] if cv else [], ["status", "stage", "device", "gpu_name", "is_l4", "ttfa_cold_secs",
                                     "ttfa_warm_mean_secs", "rtf", "peak_vram_mb", "error"])
    if cv and cv.get("status") == "ok" and not cv.get("is_l4"):
        L += [f"**CosyVoice 3 did not run on an L4** (device {cv.get('device')}, GPU {cv.get('gpu_name')}): "
              "its latency is not comparable with an L4 run.", ""]
    hrs = res["gpu_run_secs_total"] / 3600
    L += [f"Measured GPU run time {hrs:.2f} h, est. {hrs * cu_per_hour:.2f} CU at {cu_per_hour} CU/h "
          "for codecs, LLMs, F5 and CosyVoice 3 (ASR, model downloads and loading not included).", ""]
    return "\n".join(L)


def cmd_summary(args, out: Path):
    res = collect(out)
    res["est_cu_total"] = est_cu(res["gpu_run_secs_total"], args.cu_per_hour)
    write_json_atomic(out / "phase0_summary.json", res)
    md = render_md(res, args.cu_per_hour)
    tmp = out / "phase0_summary.md.tmp"
    tmp.write_text(md, encoding="utf-8")
    os.replace(tmp, out / "phase0_summary.md")
    print(md)
    return res


# =========================================================================== cli
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["codecs", "lm", "f5", "summary", "all"])
    ap.add_argument("--out", default="phase0_out", help="results root (quick/ or full/ is added)")
    ap.add_argument("--quick", action="store_true", help="few items per check; written to <out>/quick")
    ap.add_argument("--exact-out", action="store_true", help="write straight into --out (no quick/full subfolder)")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cu-per-hour", type=float, default=2.73, help="Colab CU/h of the GPU (L4: 2.73)")
    ap.add_argument("--waxal-parquet", default=None, help="local copy of the WAXAL aka test parquet")
    # codecs
    ap.add_argument("--codecs", nargs="+", default=list(CODECS))
    ap.add_argument("--codec-n", type=int, default=None, help="clips (default 20, quick 5)")
    ap.add_argument("--codec-min-s", type=float, default=2.0, help="shortest clip used, seconds")
    ap.add_argument("--codec-max-s", type=float, default=30.0, help="longest clip used, seconds")
    ap.add_argument("--mimi-codebooks", type=int, default=8, help="8 codebooks = Mimi's 1.1 kbps setting")
    # lm
    ap.add_argument("--lms", nargs="+", default=LMS_OPEN + LMS_GATED)
    ap.add_argument("--lm-n", type=int, default=None, help="texts (default 300, quick 50)")
    ap.add_argument("--lm-text-file", default=None, help="extra Twi text, one item per line")
    ap.add_argument("--lm-batch", type=int, default=16)
    ap.add_argument("--lm-max-len", type=int, default=1024)
    # f5
    ap.add_argument("--f5-ckpts", nargs="+", default=["twi"], choices=["twi", "pretrained"])
    ap.add_argument("--f5-twi-dir", default=F5_TWI_DIR, help="Drive folder of the Twi voice backup")
    ap.add_argument("--f5-local-dir", default="/content/phase0_f5_twi" if Path("/content").exists() else "phase0_f5_twi")
    ap.add_argument("--f5-batch-sizes", nargs="+", type=int, default=None, help="default 1 2 4 8 16 (quick 1 2 4)")
    ap.add_argument("--f5-nfe", type=int, default=32)
    ap.add_argument("--f5-sweep-n", type=int, default=None, help="Twi sentences timed per batch size (default 16, quick 4)")
    ap.add_argument("--f5-no-bucket", action="store_true",
                    help="batch sentences in input order (old behaviour) instead of length-bucketed")
    ap.add_argument("--f5-clone-n", type=int, default=None, help="Twi sentences for EN->Twi (default 10, quick 3)")
    ap.add_argument("--f5-text-file", default=None, help="Twi sentences, one per line (default: from WAXAL)")
    ap.add_argument("--en-ref", default=None, help="English reference wav (default: F5's basic_ref_en.wav)")
    ap.add_argument("--en-ref-text", default=None, help="its exact transcript (required with --en-ref)")
    ap.add_argument("--f5-no-ema", action="store_true", help="load the raw (non-EMA) weights instead of EMA")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.device is None:
        torch = _torch_or_none()
        args.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    out = resolve_out(args.out, args.quick, args.exact_out)
    out.mkdir(parents=True, exist_ok=True)
    g = gpu_name()
    print(f"[phase0] {args.check} | {g} | -> {out}")
    if args.check != "summary" and "L4" not in g:
        print("[phase0] not an L4: batch sizes and CU estimates assume one")
    steps = ["codecs", "lm", "f5", "summary"] if args.check == "all" else [args.check]
    failed = []
    for step in steps:
        fn = {"codecs": cmd_codecs, "lm": cmd_lm, "f5": cmd_f5, "summary": cmd_summary}[step]
        try:
            fn(args, out)
        except Exception:
            if args.check != "all" or step == "summary":
                raise
            failed.append(step)
            traceback.print_exc()
            print(f"[phase0] {step} failed; continuing with the next check")
    if failed:
        raise SystemExit(f"[phase0] failed checks: {failed} (finished units are saved; re-run to resume)")


if __name__ == "__main__":
    main()
