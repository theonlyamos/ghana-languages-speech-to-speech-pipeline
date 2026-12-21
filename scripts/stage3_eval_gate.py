#!/usr/bin/env python3
"""Stage 3 Twi voice tone-gate evaluator (runs on Colab or CPU).

Scores 30 synthesized Twi clips (speed 1.0, `bible` ref by default, or optional
`waxal_s4` ref) against the 30 real WAXAL v1 aka-test recordings from
`results/stage3_voice_round1/eval_sentences_30.json` using the DunDun-style
reference-based tone metric (`tone_bacc`, `unit_r`, `frame_r`) from
`tone-metric-check:results/tone_metric_check_2026-12-20/scripts/tone_score.py`.

Computes the paired Wilcoxon signed-rank test against the F5 v2 baseline
(`results/stage3_voice_round1/baseline_f5v2_per_clip.csv`, `f5v2_ref_bible`
mean 0.518) and evaluates the exact Stage 3 automated gate:
  - all expected clips scored cleanly (complete)
  - mean tone_bacc >= 0.60 (and mean_diff > 0 vs F5 v2)
  - paired Wilcoxon p < 0.05

Examples:
  # Score 30 already-synthesized WAVs on CPU (downloads aka-test-00000.parquet if needed):
  python scripts/stage3_eval_gate.py --cand-dir /path/to/wavs --out /path/to/eval_out

  # Synthesize 30 clips on GPU with F5-TTS at speed 1.0 and score immediately:
  python scripts/stage3_eval_gate.py --synthesize \\
      --ckpt /content/models/twi_stage3_r1/model_last.pt \\
      --vocab /content/models/twi_stage3_r1/vocab.txt \\
      --ref-wav /content/stage3_refs/bible/ref.wav \\
      --ref-text-file /content/stage3_refs/bible/ref.txt \\
      --speed 1.0 --cand-dir /content/eval_r1/bible/wavs --out /content/eval_r1/bible
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from scipy.signal import find_peaks
from scipy.stats import pearsonr, theilslopes, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SENTENCES = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_BASELINE_CSV = REPO_ROOT / "results" / "stage3_voice_round1" / "baseline_f5v2_per_clip.csv"
DEFAULT_BASELINE_SET = "f5v2_ref_bible"
WAXAL_REPO = "google/WaxalNLP"
WAXAL_AKA_TEST = "data/ASR/aka/aka-test-00000.parquet"

# Exact DunDun-style tone metric constants from tone-metric-check/scripts/tone_score.py
SR = 16000
HOP = 160
TH_H = 1.0
TH_L = 1.25


# ---------------------------------------------------------------------------
# JSON / file helpers
# ---------------------------------------------------------------------------
def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path: Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_csv_atomic(path: Path, df: pd.DataFrame) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# DunDun-style tone scoring (matching tone_metric_check_2026-12-20/scripts/tone_score.py)
# ---------------------------------------------------------------------------
def load_audio(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=35)
    return np.asarray(y, dtype=np.float32)


def f0_st(y: np.ndarray) -> np.ndarray:
    p = parselmouth.Sound(y.astype(np.float64), SR).to_pitch_ac(
        time_step=HOP / SR, pitch_floor=65, pitch_ceiling=400
    )
    f = p.selected_array["frequency"]
    out = np.full(len(f), np.nan)
    v = f > 0
    if v.sum() > 0:
        out[v] = 12.0 * np.log2(f[v] / np.median(f[v]))
    n = 1 + len(y) // HOP
    return np.pad(out, (0, max(0, n - len(out))), constant_values=np.nan)[:n]


def nuclei(y: np.ndarray, f0: np.ndarray) -> np.ndarray:
    it = parselmouth.Sound(y.astype(np.float64), SR).to_intensity(minimum_pitch=100, time_step=HOP / SR)
    v = it.values[0]
    t0 = int(round(it.xs()[0] * SR / HOP))
    pk, _ = find_peaks(v, prominence=2.0, distance=10)
    pk = pk + t0
    keep = [p for p in pk if p < len(f0) and np.isfinite(f0[max(0, p - 2): p + 3]).sum() >= 2]
    return np.array(keep, dtype=int)


def mfcc(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP, n_fft=400)
    return m - m.mean(axis=1, keepdims=True)


def dundun_labels(vals: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per-unit semitone residuals (Theil-Sen declination clamped to [-2, 0] st/s)
    and H/M/L labels (None = abstain)."""
    vals = np.asarray(vals, dtype=float)
    times = np.asarray(times, dtype=float)
    ok = np.isfinite(vals)
    res = np.full(len(vals), np.nan)
    if ok.sum() == 0:
        return res, [None] * len(vals)
    slope = 0.0
    if ok.sum() >= 3:
        slope = float(np.clip(theilslopes(vals[ok], times[ok])[0], -2.0, 0.0))
    r = vals - slope * times
    r = r - np.nanmedian(r[ok])
    res[ok] = r[ok]
    lab = [None if not o else ("H" if x >= TH_H else "L" if x <= -TH_L else "M") for x, o in zip(res, ok)]
    return res, lab


def balanced_acc(gold: list[str | None], pred: list[str | None]) -> float:
    rec = []
    for c in "HML":
        idx = [i for i, g in enumerate(gold) if g == c and pred[i] is not None]
        if idx:
            rec.append(np.mean([pred[i] == c for i in idx]))
    return float(np.mean(rec)) if rec else float("nan")


def unit_vals(f0: np.ndarray, frames_per_unit: list[np.ndarray]) -> np.ndarray:
    out = []
    for fr in frames_per_unit:
        x = f0[fr]
        x = x[np.isfinite(x)]
        out.append(float(np.median(x)) if len(x) >= 3 else np.nan)
    return np.array(out, dtype=float)


def score_pair(yr: np.ndarray, yc: np.ndarray) -> dict:
    """Reference-based DunDun-style tone score between real `yr` and candidate `yc` (16 kHz trimmed)."""
    fr, fc = f0_st(yr), f0_st(yc)
    _, wp = librosa.sequence.dtw(X=mfcc(yr), Y=mfcc(yc), metric="cosine")
    wp = wp[::-1]
    r2c: dict[int, list[int]] = {}
    for i, j in wp:
        r2c.setdefault(int(i), []).append(int(j))
    a = np.array([fr[min(i, len(fr) - 1)] for i, _ in wp])
    b = np.array([fc[min(j, len(fc) - 1)] for _, j in wp])
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() > 10 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
        frame_r = float(pearsonr(a[ok], b[ok])[0])
    else:
        frame_r = float("nan")
    pk = nuclei(yr, fr)
    win_r = [np.arange(p, min(p + 7, len(fr))) for p in pk]
    win_c = [np.array(sorted({j for i in w for j in r2c.get(int(i), [])}), dtype=int) for w in win_r]
    win_c = [w[w < len(fc)] for w in win_c]
    vr, vc = unit_vals(fr, win_r), unit_vals(fc, win_c)
    tr = pk * HOP / SR
    tc = np.array([np.mean(w) * HOP / SR if len(w) else np.nan for w in win_c], dtype=float)
    resr, labr = dundun_labels(vr, tr)
    resc, labc = dundun_labels(vc, np.nan_to_num(tc))
    both = np.isfinite(resr) & np.isfinite(resc)
    if both.sum() > 4 and np.std(resr[both]) > 0 and np.std(resc[both]) > 0:
        unit_r = float(pearsonr(resr[both], resc[both])[0])
    else:
        unit_r = float("nan")
    return {
        "n_units": int(len(pk)),
        "coverage": float(both.mean()) if len(pk) else float("nan"),
        "tone_bacc": balanced_acc(labr, labc),
        "unit_r": unit_r,
        "frame_r": frame_r,
        "gold_H": int(labr.count("H")),
        "gold_M": int(labr.count("M")),
        "gold_L": int(labr.count("L")),
    }


def ref_free(y: np.ndarray) -> dict:
    f = f0_st(y)
    pk = nuclei(y, f)
    v = unit_vals(f, [np.arange(p, min(p + 7, len(f))) for p in pk])
    res, lab = dundun_labels(v, pk * HOP / SR)
    st = f[np.isfinite(f)]
    seg = [float(np.nanmedian(f[i: i + 12])) for i in range(0, len(f), 12) if np.isfinite(f[i: i + 12]).sum() >= 6]
    n = sum(x is not None for x in lab) or 1
    return {
        "rf_resid_sd": float(np.nanstd(res)) if np.isfinite(res).any() else float("nan"),
        "rf_fH": float(lab.count("H") / n),
        "rf_fM": float(lab.count("M") / n),
        "rf_fL": float(lab.count("L") / n),
        "rf_range_st": float(np.percentile(st, 95) - np.percentile(st, 5)) if len(st) else float("nan"),
        "rf_win_sd_st": float(np.std(seg)) if seg else float("nan"),
        "rf_voiced": float(np.isfinite(f).mean()) if len(f) else float("nan"),
    }


# ---------------------------------------------------------------------------
# Data loading & candidate discovery
# ---------------------------------------------------------------------------
def load_sentences(path: Path) -> list[dict]:
    sents = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(sents, list) or not sents:
        raise ValueError(f"Empty or invalid eval sentences JSON: {path}")
    return sents


def load_baseline_scores(csv_path: Path, baseline_set: str | None = DEFAULT_BASELINE_SET) -> dict[int, float]:
    df = pd.read_csv(csv_path)
    if "set" in df.columns and baseline_set:
        df = df[df["set"] == baseline_set]
    if df.empty:
        raise ValueError(f"No rows for baseline_set={baseline_set!r} in {csv_path}")
    return {int(r["k"]): float(r["tone_bacc"]) for _, r in df.iterrows() if np.isfinite(r["tone_bacc"])}


def find_wav_for_sentence(directory: Path, sent: dict) -> Path | None:
    k = int(sent["k"])
    sid = str(sent["id"])
    for cand in (directory / f"{k:03d}.wav", directory / f"{k}.wav", directory / f"{sid}.wav"):
        if cand.exists():
            return cand
    matches = sorted(directory.glob(f"{k:03d}_*.wav"))
    return matches[0] if matches else None


def load_real_audio_map(
    sentences: list[dict],
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
) -> dict[int, bytes | Path]:
    """Return mapping k -> audio bytes (from WAXAL aka-test parquet) or local WAV Path."""
    if real_dir is not None:
        rdir = Path(real_dir)
        out: dict[int, bytes | Path] = {}
        for s in sentences:
            p = find_wav_for_sentence(rdir, s)
            if p is not None:
                out[int(s["k"])] = p
        return out

    import pyarrow.parquet as pq

    if real_parquet is None:
        from huggingface_hub import hf_hub_download

        pq_path = Path(hf_hub_download(WAXAL_REPO, WAXAL_AKA_TEST, repo_type="dataset"))
    else:
        pq_path = Path(real_parquet)

    want_ids = {str(s["id"]) for s in sentences}
    tab = pq.read_table(str(pq_path), columns=["id", "audio"]).to_pydict()
    by_id: dict[str, bytes] = {}
    for sid, audio in zip(tab["id"], tab["audio"]):
        sid_s = str(sid)
        if sid_s in want_ids:
            if isinstance(audio, dict) and audio.get("bytes"):
                by_id[sid_s] = audio["bytes"]
            elif isinstance(audio, (bytes, bytearray)):
                by_id[sid_s] = bytes(audio)
    return {int(s["k"]): by_id[str(s["id"])] for s in sentences if str(s["id"]) in by_id}


def _read_audio_source(src: bytes | Path) -> np.ndarray:
    if isinstance(src, (bytes, bytearray, memoryview)):
        y, sr = sf.read(io.BytesIO(bytes(src)), dtype="float32", always_2d=False)
    else:
        y, sr = sf.read(str(src), dtype="float32", always_2d=False)
    return load_audio(y, int(sr))


def _score_one(job: tuple) -> dict:
    set_name, k, sid, cand_path, real_src = job
    base = {"set": set_name, "k": int(k), "id": str(sid), "cand_wav": str(cand_path)}
    try:
        yr = _read_audio_source(real_src)
        yc = _read_audio_source(Path(cand_path))
        d = score_pair(yr, yc)
        d.update(ref_free(yc))
        return {**base, **d, "error": ""}
    except Exception as e:  # noqa: BLE001 - record failure cleanly
        return {**base, "tone_bacc": float("nan"), "unit_r": float("nan"), "frame_r": float("nan"),
                "error": repr(e)[:300]}


# ---------------------------------------------------------------------------
# Stage 3 gate evaluation
# ---------------------------------------------------------------------------
def evaluate_gate(
    cand_scores: dict[int, float],
    baseline_scores: dict[int, float],
    expected_n: int = 30,
    min_tone_bacc: float = 0.60,
    max_p_value: float = 0.05,
    n_missing: int = 0,
    n_error: int = 0,
    baseline_set: str = DEFAULT_BASELINE_SET,
    set_name: str = "stage3_round1",
) -> dict:
    """Compute paired Wilcoxon test vs F5 v2 baseline and evaluate exact Stage 3 gate:
      mean tone_bacc >= min_tone_bacc (0.60) AND paired Wilcoxon p < max_p_value (0.05)
      AND mean_diff > 0 AND complete (all expected clips scored cleanly).
    """
    paired_ks = sorted(k for k in cand_scores if k in baseline_scores and np.isfinite(cand_scores[k]) and np.isfinite(baseline_scores[k]))
    cand_arr = np.array([cand_scores[k] for k in paired_ks], dtype=float)
    base_arr = np.array([baseline_scores[k] for k in paired_ks], dtype=float)
    diffs = cand_arr - base_arr

    all_cand = np.array([v for v in cand_scores.values() if np.isfinite(v)], dtype=float)
    all_base = np.array([v for v in baseline_scores.values() if np.isfinite(v)], dtype=float)

    cand_mean = float(np.mean(all_cand)) if len(all_cand) else float("nan")
    cand_sd = float(np.std(all_cand, ddof=1)) if len(all_cand) > 1 else (0.0 if len(all_cand) == 1 else float("nan"))
    base_mean = float(np.mean(all_base)) if len(all_base) else float("nan")
    base_sd = float(np.std(all_base, ddof=1)) if len(all_base) > 1 else (0.0 if len(all_base) == 1 else float("nan"))

    mean_diff = float(np.mean(diffs)) if len(diffs) else float("nan")
    median_diff = float(np.median(diffs)) if len(diffs) else float("nan")

    if len(diffs) == 0:
        w_stat, p_two, p_greater = float("nan"), float("nan"), float("nan")
    elif np.all(np.isclose(diffs, 0.0, atol=1e-12)):
        w_stat, p_two, p_greater = 0.0, 1.0, 1.0
    else:
        res_two = wilcoxon(cand_arr, base_arr, alternative="two-sided")
        res_gt = wilcoxon(cand_arr, base_arr, alternative="greater")
        w_stat = float(res_two.statistic)
        p_two = float(res_two.pvalue)
        p_greater = float(res_gt.pvalue)

    complete = (len(paired_ks) == int(expected_n)) and (int(n_missing) == 0) and (int(n_error) == 0)
    passed_tone_bacc = bool(np.isfinite(cand_mean) and cand_mean >= float(min_tone_bacc))
    passed_direction = bool(np.isfinite(mean_diff) and mean_diff > 0.0)
    passed_wilcoxon = bool(np.isfinite(p_two) and p_two < float(max_p_value) and passed_direction)
    passed = bool(complete and passed_tone_bacc and passed_wilcoxon)

    return {
        "set_name": set_name,
        "baseline_set": baseline_set,
        "expected_n": int(expected_n),
        "n_scored": int(len(all_cand)),
        "n_paired": int(len(paired_ks)),
        "n_missing": int(n_missing),
        "n_error": int(n_error),
        "candidate": {
            "tone_bacc_mean": cand_mean,
            "tone_bacc_sd": cand_sd,
            "tone_bacc_min": float(np.min(all_cand)) if len(all_cand) else float("nan"),
            "tone_bacc_max": float(np.max(all_cand)) if len(all_cand) else float("nan"),
        },
        "baseline": {
            "set": baseline_set,
            "n": int(len(all_base)),
            "tone_bacc_mean": base_mean,
            "tone_bacc_sd": base_sd,
        },
        "paired": {
            "n": int(len(paired_ks)),
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "n_improved": int(np.sum(diffs > 1e-12)),
            "n_tied": int(np.sum(np.isclose(diffs, 0.0, atol=1e-12))),
            "n_regressed": int(np.sum(diffs < -1e-12)),
            "wilcoxon_stat": w_stat,
            "wilcoxon_p": p_two,
            "wilcoxon_p_greater": p_greater,
        },
        "gate": {
            "min_tone_bacc": float(min_tone_bacc),
            "max_p_value": float(max_p_value),
            "complete": complete,
            "passed_tone_bacc": passed_tone_bacc,
            "passed_direction": passed_direction,
            "passed_wilcoxon": passed_wilcoxon,
            "passed": passed,
            "verdict": "PASS" if passed else "FAIL",
            "ear_test_required": True,
        },
    }


# ---------------------------------------------------------------------------
# Optional F5-TTS synthesis helper (GPU/Colab, lazy torch/f5_tts import)
# ---------------------------------------------------------------------------
def synthesize_eval_clips(
    sentences: list[dict],
    ckpt_path: Path,
    vocab_path: Path,
    ref_wav_path: Path,
    ref_text: str,
    out_wav_dir: Path,
    speed: float = 1.0,
    nfe: int = 32,
    seed: int = 0,
    device: str | None = None,
    use_ema: bool = True,
) -> dict:
    """Synthesize all eval sentences with F5-TTS at `speed` (default 1.0), saving {k:03d}.wav."""
    import torch

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import phase0_checks as p0

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_wav_dir = Path(out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    f5 = p0.F5Batch(str(ckpt_path), str(vocab_path), dev, use_ema=use_ema)
    ref_wav, ref_rms = p0.load_ref_audio(str(ref_wav_path))
    p0.check_ref_audio(ref_wav, ref_rms, str(ref_wav_path))
    print(
        f"[synth] loaded {ckpt_path} on {dev} | ref={ref_wav_path.name} ({len(ref_wav) / p0.F5_SR:.1f}s) | speed={speed}",
        flush=True,
    )

    # Warm-up on first sentence (excluded from timing).
    f5.synth(ref_wav, ref_rms, ref_text, [sentences[0]["text"]], nfe=nfe, speed=speed, seed=seed)

    t0 = time.perf_counter()
    total_audio = 0.0
    for idx, s in enumerate(sentences, 1):
        k = int(s["k"])
        waves, _ = f5.synth(ref_wav, ref_rms, ref_text, [s["text"]], nfe=nfe, speed=speed, seed=seed)
        w = waves[0]
        total_audio += len(w) / p0.F5_SR
        p0.write_wav_atomic(out_wav_dir / f"{k:03d}.wav", w, p0.F5_SR)
        if idx % 10 == 0 or idx == len(sentences):
            print(f"[synth] {idx}/{len(sentences)} clips synthesized", flush=True)
    wall = time.perf_counter() - t0
    del f5
    p0.free_memory()
    return {
        "ckpt": str(ckpt_path),
        "vocab": str(vocab_path),
        "ref_wav": str(ref_wav_path),
        "ref_text": ref_text,
        "speed": float(speed),
        "nfe": int(nfe),
        "seed": int(seed),
        "device": dev,
        "n_clips": len(sentences),
        "total_audio_secs": round(total_audio, 2),
        "synth_wall_secs": round(wall, 2),
        "rtf": round(wall / total_audio, 4) if total_audio > 0 else None,
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_eval(
    sentences_path: Path,
    cand_dir: Path,
    out_dir: Path,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    baseline_set: str = DEFAULT_BASELINE_SET,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    set_name: str = "stage3_r1_ref_bible",
    min_tone_bacc: float = 0.60,
    max_p_value: float = 0.05,
    workers: int = 2,
    synth_meta: dict | None = None,
) -> dict:
    sentences = load_sentences(sentences_path)
    baseline = load_baseline_scores(baseline_csv, baseline_set=baseline_set)
    real_map = load_real_audio_map(sentences, real_parquet=real_parquet, real_dir=real_dir)

    jobs = []
    missing_rows = []
    cdir = Path(cand_dir)
    for s in sentences:
        k = int(s["k"])
        sid = str(s["id"])
        cpath = find_wav_for_sentence(cdir, s)
        if cpath is None:
            missing_rows.append({"set": set_name, "k": k, "id": sid, "cand_wav": "",
                                 "tone_bacc": float("nan"), "error": "missing_candidate_wav"})
            continue
        if k not in real_map:
            missing_rows.append({"set": set_name, "k": k, "id": sid, "cand_wav": str(cpath),
                                 "tone_bacc": float("nan"), "error": "missing_real_audio"})
            continue
        jobs.append((set_name, k, sid, str(cpath), real_map[k]))

    t0 = time.perf_counter()
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            rows = list(pool.imap_unordered(_score_one, jobs, chunksize=2))
    else:
        rows = [_score_one(j) for j in jobs]
    rows.extend(missing_rows)

    df = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    df["baseline_tone_bacc"] = df["k"].map(baseline)
    df["delta_tone_bacc"] = df["tone_bacc"] - df["baseline_tone_bacc"]

    cand_scores = {int(r["k"]): float(r["tone_bacc"]) for _, r in df.iterrows() if np.isfinite(r["tone_bacc"])}
    n_missing = len(missing_rows)
    n_error = int((df["error"].fillna("") != "").sum()) - n_missing

    summary = evaluate_gate(
        cand_scores=cand_scores,
        baseline_scores=baseline,
        expected_n=len(sentences),
        min_tone_bacc=min_tone_bacc,
        max_p_value=max_p_value,
        n_missing=n_missing,
        n_error=max(0, n_error),
        baseline_set=baseline_set,
        set_name=set_name,
    )
    # Auxiliary contour metrics
    for col in ("unit_r", "frame_r", "coverage", "rf_resid_sd", "rf_range_st"):
        if col in df.columns:
            vals = df[col].dropna()
            summary["candidate"][f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
    summary["eval_wall_secs"] = round(time.perf_counter() - t0, 2)
    summary["sentences_path"] = str(sentences_path)
    summary["baseline_csv"] = str(baseline_csv)
    summary["cand_dir"] = str(cdir)
    if synth_meta is not None:
        summary["synthesis"] = synth_meta

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(out / "per_clip_scores.csv", df)
    write_json_atomic(out / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand-dir", required=True, help="Directory with synthesized {k:03d}.wav clips")
    ap.add_argument("--out", required=True, help="Output directory for per_clip_scores.csv and summary.json")
    ap.add_argument("--sentences", default=str(DEFAULT_SENTENCES), help="Path to eval_sentences_30.json")
    ap.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV), help="Path to F5 v2 baseline per-clip CSV")
    ap.add_argument("--baseline-set", default=DEFAULT_BASELINE_SET,
                    help="Baseline set name in baseline CSV (default: f5v2_ref_bible; optional: f5v2_ref_waxal_s4)")
    ap.add_argument("--set-name", default="stage3_r1_ref_bible", help="Label for this candidate run")
    ap.add_argument("--real-parquet", default=None, help="Local copy of WAXAL aka-test-00000.parquet")
    ap.add_argument("--real-dir", default=None, help="Local folder of real {k:03d}.wav files (overrides parquet)")
    ap.add_argument("--min-tone-bacc", type=float, default=0.60, help="Stage 3 gate threshold (default: 0.60)")
    ap.add_argument("--max-p-value", type=float, default=0.05, help="Paired Wilcoxon p threshold (default: 0.05)")
    ap.add_argument("--workers", type=int, default=2, help="CPU worker processes for scoring (default: 2)")
    # Optional synthesis before scoring (Colab / GPU)
    ap.add_argument("--synthesize", action="store_true", help="Synthesize the 30 clips with F5-TTS before scoring")
    ap.add_argument("--ckpt", help="F5-TTS checkpoint path (required with --synthesize)")
    ap.add_argument("--vocab", help="F5-TTS vocab.txt path (required with --synthesize)")
    ap.add_argument("--ref-wav", help="Reference WAV path (required with --synthesize)")
    ap.add_argument("--ref-text", help="Reference transcript string")
    ap.add_argument("--ref-text-file", help="Path to reference transcript .txt file")
    ap.add_argument("--speed", type=float, default=1.0, help="F5-TTS speech speed (default: 1.0)")
    ap.add_argument("--nfe", type=int, default=32, help="F5-TTS NFE steps (default: 32)")
    ap.add_argument("--seed", type=int, default=0, help="F5-TTS synthesis seed (default: 0)")
    ap.add_argument("--device", default=None, help="Device for synthesis (default: cuda if available else cpu)")
    ap.add_argument("--no-ema", action="store_true", help="Use raw weights instead of EMA for synthesis")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    synth_meta = None
    if args.synthesize:
        ref_text = args.ref_text
        if not ref_text and args.ref_text_file:
            ref_text = Path(args.ref_text_file).read_text(encoding="utf-8").strip()
        if not (args.ckpt and args.vocab and args.ref_wav and ref_text):
            sys.exit("error: --synthesize requires --ckpt, --vocab, --ref-wav, and --ref-text or --ref-text-file")
        sents = load_sentences(Path(args.sentences))
        synth_meta = synthesize_eval_clips(
            sentences=sents,
            ckpt_path=Path(args.ckpt),
            vocab_path=Path(args.vocab),
            ref_wav_path=Path(args.ref_wav),
            ref_text=ref_text,
            out_wav_dir=Path(args.cand_dir),
            speed=args.speed,
            nfe=args.nfe,
            seed=args.seed,
            device=args.device,
            use_ema=not args.no_ema,
        )

    summary = run_eval(
        sentences_path=Path(args.sentences),
        cand_dir=Path(args.cand_dir),
        out_dir=Path(args.out),
        baseline_csv=Path(args.baseline_csv),
        baseline_set=args.baseline_set,
        real_parquet=Path(args.real_parquet) if args.real_parquet else None,
        real_dir=Path(args.real_dir) if args.real_dir else None,
        set_name=args.set_name,
        min_tone_bacc=args.min_tone_bacc,
        max_p_value=args.max_p_value,
        workers=args.workers,
        synth_meta=synth_meta,
    )
    c, b, p, g = summary["candidate"], summary["baseline"], summary["paired"], summary["gate"]
    print(
        f"\nStage 3 Tone Gate [{g['verdict']}] ({summary['set_name']} vs {summary['baseline_set']})\n"
        f"  Candidate tone_bacc : {c['tone_bacc_mean']:.3f} ± {c['tone_bacc_sd']:.3f} "
        f"(n={summary['n_scored']}/{summary['expected_n']}, unit_r={c.get('unit_r_mean', float('nan')):.3f}, "
        f"frame_r={c.get('frame_r_mean', float('nan')):.3f})\n"
        f"  Baseline tone_bacc  : {b['tone_bacc_mean']:.3f} ± {b['tone_bacc_sd']:.3f} (n={b['n']})\n"
        f"  Paired diff         : {p['mean_diff']:+.3f} (median {p['median_diff']:+.3f}; "
        f"improved/tied/regressed = {p['n_improved']}/{p['n_tied']}/{p['n_regressed']})\n"
        f"  Wilcoxon p          : {p['wilcoxon_p']:.4g} (one-sided greater: {p['wilcoxon_p_greater']:.4g})\n"
        f"  Gate criteria       : complete={g['complete']}, mean >= {g['min_tone_bacc']:.2f} ({g['passed_tone_bacc']}), "
        f"p < {g['max_p_value']:.2f} ({g['passed_wilcoxon']})\n"
        f"  Next step           : Amos's ear test on the 30 synthesized clips in {args.cand_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
