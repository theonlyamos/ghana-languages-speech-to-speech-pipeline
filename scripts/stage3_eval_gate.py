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
import gc
import io
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Callable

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


def write_text_atomic(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def copy_file_atomic(src: Path, dst: Path) -> Path:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst


def _import_bakeoff():
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import stage3_bakeoff as B

    return B


def _free_mem_safe() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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
# Sidebar diagnostics (reusing stage3_bakeoff.compute_tone_sidebar gracefully)
# ---------------------------------------------------------------------------
def _compute_sidebar_safe(
    per_clip_df: pd.DataFrame,
    baseline_csv: Path,
    *,
    expected_n: int,
    min_tone_bacc: float = 0.60,
    max_p_value: float = 0.05,
    set_name: str = "",
    min_gold_l: int = 3,
) -> dict[str, Any]:
    """Compute median, trimmed (`gold_L >= 3`), and dual-baseline paired Wilcoxon sidebar.

    Reuses `stage3_bakeoff.compute_tone_sidebar` when both `f5v2_ref_bible` and
    `f5v2_ref_waxal_s4` exist in `baseline_csv`, and gracefully handles minimal
    synthetic baseline CSVs that contain only one baseline set.
    """
    base_df = pd.read_csv(baseline_csv)
    avail_sets = set(base_df["set"].dropna().astype(str)) if "set" in base_df.columns else set()
    if {"f5v2_ref_bible", "f5v2_ref_waxal_s4"}.issubset(avail_sets):
        B = _import_bakeoff()
        return B.compute_tone_sidebar(
            per_clip_df=per_clip_df,
            baseline_csv=baseline_csv,
            expected_n=expected_n,
            min_tone_bacc=min_tone_bacc,
            max_p_value=max_p_value,
            set_name=set_name,
            min_gold_l=min_gold_l,
        )

    valid = per_clip_df[per_clip_df["tone_bacc"].notna() & np.isfinite(per_clip_df["tone_bacc"])].copy()
    cand_scores = {int(r["k"]): float(r["tone_bacc"]) for _, r in valid.iterrows()}
    median_bacc = float(np.median(list(cand_scores.values()))) if cand_scores else float("nan")

    err_col = per_clip_df["error"] if "error" in per_clip_df.columns else pd.Series(dtype=object)
    n_err = int((err_col.astype(object).fillna("").astype(str) != "").sum())
    n_missing = max(0, int(expected_n) - len(cand_scores))

    def _maybe_base(bname: str) -> dict[int, float] | None:
        if "set" in base_df.columns:
            if bname not in avail_sets:
                return None
            return load_baseline_scores(baseline_csv, bname)
        return load_baseline_scores(baseline_csv, None) if bname == DEFAULT_BASELINE_SET else None

    base_bible = _maybe_base("f5v2_ref_bible")
    base_s4 = _maybe_base("f5v2_ref_waxal_s4")

    vs_bible = (
        evaluate_gate(
            cand_scores=cand_scores,
            baseline_scores=base_bible,
            expected_n=expected_n,
            min_tone_bacc=min_tone_bacc,
            max_p_value=max_p_value,
            n_missing=n_missing,
            n_error=max(0, n_err - n_missing),
            baseline_set="f5v2_ref_bible",
            set_name=set_name,
        )
        if base_bible is not None
        else None
    )
    vs_s4 = (
        evaluate_gate(
            cand_scores=cand_scores,
            baseline_scores=base_s4,
            expected_n=expected_n,
            min_tone_bacc=min_tone_bacc,
            max_p_value=max_p_value,
            n_missing=n_missing,
            n_error=max(0, n_err - n_missing),
            baseline_set="f5v2_ref_waxal_s4",
            set_name=set_name,
        )
        if base_s4 is not None
        else None
    )

    if "gold_L" in per_clip_df.columns:
        low_mask = per_clip_df["gold_L"].notna() & (per_clip_df["gold_L"] < min_gold_l)
        excluded_ks = sorted(int(k) for k in per_clip_df.loc[low_mask, "k"].tolist())
        trimmed_df = valid[~valid["k"].isin(excluded_ks)]
    else:
        excluded_ks = []
        trimmed_df = valid

    trim_scores = {int(r["k"]): float(r["tone_bacc"]) for _, r in trimmed_df.iterrows()}
    trim_vals = np.array(list(trim_scores.values()), dtype=float)
    trim_expected = max(0, int(expected_n) - len(excluded_ks))

    trim_vs_bible = (
        evaluate_gate(
            cand_scores=trim_scores,
            baseline_scores={k: v for k, v in base_bible.items() if k not in excluded_ks},
            expected_n=trim_expected,
            min_tone_bacc=min_tone_bacc,
            max_p_value=max_p_value,
            baseline_set="f5v2_ref_bible",
            set_name=f"{set_name}__trimmed_goldL_ge_{min_gold_l}",
        )["paired"]
        if base_bible is not None
        else None
    )
    trim_vs_s4 = (
        evaluate_gate(
            cand_scores=trim_scores,
            baseline_scores={k: v for k, v in base_s4.items() if k not in excluded_ks},
            expected_n=trim_expected,
            min_tone_bacc=min_tone_bacc,
            max_p_value=max_p_value,
            baseline_set="f5v2_ref_waxal_s4",
            set_name=f"{set_name}__trimmed_goldL_ge_{min_gold_l}",
        )["paired"]
        if base_s4 is not None
        else None
    )

    return {
        "tone_bacc_median": median_bacc,
        "trimmed_gold_L_ge_3": {
            "min_gold_L": int(min_gold_l),
            "n": int(len(trim_vals)),
            "excluded_ks": excluded_ks,
            "tone_bacc_mean": float(np.mean(trim_vals)) if len(trim_vals) else float("nan"),
            "tone_bacc_median": float(np.median(trim_vals)) if len(trim_vals) else float("nan"),
            "tone_bacc_sd": (
                float(np.std(trim_vals, ddof=1))
                if len(trim_vals) > 1
                else (0.0 if len(trim_vals) == 1 else float("nan"))
            ),
            "vs_f5v2_ref_bible": trim_vs_bible,
            "vs_f5v2_ref_waxal_s4": trim_vs_s4,
        },
        "vs_f5v2_ref_bible": vs_bible,
        "vs_f5v2_ref_waxal_s4": vs_s4,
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
    f5_model=None,
) -> dict:
    """Synthesize all eval sentences with F5-TTS at `speed` (default 1.0), saving {k:03d}.wav.

    When `f5_model` is provided, reuses it without reloading or freeing weights so callers
    can synthesize multiple reference clips per `(ckpt, use_ema)` load.
    """
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import phase0_checks as p0

    if device is None:
        try:
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            dev = "cpu"
    else:
        dev = str(device)

    out_wav_dir = Path(out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    owned_model = f5_model is None
    if owned_model:
        B = _import_bakeoff()
        B._patch_torchaudio_soundfile()
        f5 = p0.F5Batch(str(ckpt_path), str(vocab_path), dev, use_ema=use_ema)
    else:
        f5 = f5_model

    ref_wav, ref_rms = p0.load_ref_audio(str(ref_wav_path))
    p0.check_ref_audio(ref_wav, ref_rms, str(ref_wav_path))
    print(
        f"[synth] ckpt={Path(ckpt_path).name} use_ema={bool(use_ema)} on {dev} | "
        f"ref={Path(ref_wav_path).name} ({len(ref_wav) / p0.F5_SR:.1f}s) | speed={speed}",
        flush=True,
    )

    try:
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
    finally:
        if owned_model:
            del f5
            _free_mem_safe()

    return {
        "ckpt": str(ckpt_path),
        "vocab": str(vocab_path),
        "ref_wav": str(ref_wav_path),
        "ref_text": ref_text,
        "speed": float(speed),
        "nfe": int(nfe),
        "seed": int(seed),
        "device": dev,
        "use_ema": bool(use_ema),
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
    run_griot_asr: bool = False,
    griot_dir: str | None = None,
    asr_device: str | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
    ear_test_dir: Path | None = None,
    ear_test_name: str | None = None,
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

    # Always attach median + trimmed_gold_L>=3 + dual-baseline sidebar diagnostics
    sidebar = _compute_sidebar_safe(
        per_clip_df=df,
        baseline_csv=baseline_csv,
        expected_n=len(sentences),
        min_tone_bacc=min_tone_bacc,
        max_p_value=max_p_value,
        set_name=set_name,
    )
    summary["candidate"]["tone_bacc_median"] = sidebar["tone_bacc_median"]
    summary["sidebar"] = sidebar

    summary["eval_wall_secs"] = round(time.perf_counter() - t0, 2)
    summary["sentences_path"] = str(sentences_path)
    summary["baseline_csv"] = str(baseline_csv)
    summary["cand_dir"] = str(cdir)
    if synth_meta is not None:
        summary["synthesis"] = synth_meta

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(out / "per_clip_scores.csv", df)

    if ear_test_dir is not None:
        B = _import_bakeoff()
        summary["ear_test"] = B.export_ear_test_wavs(ear_test_name or set_name, cdir, [Path(ear_test_dir)])

    if run_griot_asr:
        B = _import_bakeoff()
        if asr_device is None:
            try:
                import torch

                dev_asr = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                dev_asr = "cpu"
        else:
            dev_asr = str(asr_device)
        summary["asr_griot"] = B.score_asr_griot(
            sentences=sentences,
            cand_wav_dir=cdir,
            cond_out_dir=out,
            device=dev_asr,
            griot_dir=griot_dir,
            transcribe_fn=asr_transcribe_fn,
        )

    write_json_atomic(out / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Multi-checkpoint x {ema, raw} x {bible, waxal_s4} sweep
# ---------------------------------------------------------------------------
_NUMBERED_CKPT_RE = re.compile(r"^model_(\d+)\.pt$")


def _is_complete_ckpt_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                return any(n.endswith("data.pkl") for n in zf.namelist())
        # Allow tiny JSON stub checkpoints in CPU unit tests, but reject truncated binary files
        if path.stat().st_size <= 65536:
            obj = json.loads(path.read_text(encoding="utf-8"))
            return isinstance(obj, dict) and "update" in obj
    except (OSError, UnicodeDecodeError, ValueError, zipfile.BadZipFile):
        return False
    return False


def inspect_ckpt_update(path: Path) -> int:
    """Return the integer `update` stored inside an F5 checkpoint (or filename fallback)."""
    path = Path(path)
    m = _NUMBERED_CKPT_RE.match(path.name)
    fname_upd = int(m.group(1)) if m else -1

    try:
        import torch

        try:
            ck = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            if "update" in ck and ck["update"] is not None:
                upd = int(ck["update"])
                del ck
                gc.collect()
                return upd
            ema_sd = ck.get("ema_model_state_dict")
            if isinstance(ema_sd, dict) and "step" in ema_sd:
                upd = int(ema_sd["step"])
                del ck
                gc.collect()
                return upd
        del ck
        gc.collect()
    except Exception:
        pass

    # Fallback for lightweight mock JSON checkpoints in CPU tests
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "update" in obj:
            return int(obj["update"])
    except Exception:
        pass

    return fname_upd


def discover_and_select_checkpoints(
    ckpt_dir: Path,
    fallback_ckpt_dir: Path | None = None,
    max_ckpts: int = 4,
    inspect_update_fn: Callable[[Path], int] | None = None,
) -> list[dict[str, Any]]:
    """Discover local `model_<N>.pt` & `model_last.pt` (falling back to Drive backups),
    deduplicate identical integer `update` values, and select up to `max_ckpts` evenly
    spaced checkpoints (always keeping earliest and latest)."""
    inspect_fn = inspect_update_fn or inspect_ckpt_update
    ckpt_dir = Path(ckpt_dir)

    raw_paths: list[Path] = []
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.iterdir()):
            if not p.is_file():
                continue
            if _NUMBERED_CKPT_RE.match(p.name) or p.name == "model_last.pt":
                raw_paths.append(p)

    if not raw_paths and fallback_ckpt_dir is not None:
        fb = Path(fallback_ckpt_dir)
        if fb.is_dir():
            for name in ("model_backup_a.pt", "model_backup_b.pt", "model_last.pt"):
                p = fb / name
                if p.is_file() and _is_complete_ckpt_file(p):
                    raw_paths.append(p)

    if not raw_paths:
        raise FileNotFoundError(
            f"No checkpoints found in {ckpt_dir}"
            + (f" or fallback {fallback_ckpt_dir}" if fallback_ckpt_dir else "")
        )

    # Deduplicate by integer update, preferring numbered `model_<N>.pt` over `model_last.pt`.
    by_update: dict[int, dict[str, Any]] = {}
    unknown_idx = -1
    for p in raw_paths:
        upd = int(inspect_fn(p))
        is_numbered = bool(_NUMBERED_CKPT_RE.match(p.name))
        if upd < 0:
            key = unknown_idx
            unknown_idx -= 1
            tag = p.stem
        else:
            key = upd
            tag = f"u{upd}"

        entry = {
            "path": p,
            "name": p.name,
            "update": upd,
            "tag": tag,
            "is_numbered": is_numbered,
            "mtime": p.stat().st_mtime,
        }
        prev = by_update.get(key)
        if prev is None:
            by_update[key] = entry
        elif is_numbered and not prev["is_numbered"]:
            by_update[key] = entry
        elif is_numbered == prev["is_numbered"] and entry["mtime"] > prev["mtime"]:
            by_update[key] = entry

    ordered = sorted(by_update.values(), key=lambda e: (e["update"], e["mtime"]))
    k = max(1, int(max_ckpts))
    if len(ordered) <= k:
        selected = ordered
    elif k == 1:
        selected = [ordered[-1]]
    else:
        idxs = sorted({int(round(i * (len(ordered) - 1) / (k - 1))) for i in range(k)})
        selected = [ordered[i] for i in idxs]
    return selected


def _fmt_val(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return f"{fv:{fmt}}{suffix}"


def format_sweep_markdown(sweep_summary: dict[str, Any]) -> str:
    """Render ranked `sweep_summary.md` across all checkpoint x EMA x ref conditions."""
    lines = [
        "# Stage 3 Round 2 — Multi-Checkpoint F5-TTS Evaluation Sweep",
        "",
        f"Generated: `{sweep_summary['generated_utc']}` | "
        f"Checkpoints: `{len(sweep_summary['checkpoints_selected'])}` | "
        f"Runs: `{sweep_summary['counts']['ok']}/{sweep_summary['counts']['total']}` | "
        f"Gate PASS: `{sweep_summary['counts']['passed_gate']}`",
        "",
        "| Rank | Run | Ckpt | Update | EMA | Ref | `tone_bacc` (mean ± SD) | Median | Trimmed (`gold_L≥3`) | `p` vs bible (`0.5182`) | `p` vs waxal_s4 (`0.4987`) | Gate | Griot CER | Griot WER | RTF |",
        "|---:|---|---|---:|:---:|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for r in sweep_summary["runs"]:
        mean_sd = f"{_fmt_val(r.get('tone_bacc_mean'), '.4f')} ± {_fmt_val(r.get('tone_bacc_sd'), '.3f')}"
        verdict = f"**{r.get('gate_verdict', 'FAIL')}**"
        lines.append(
            f"| {r['rank']} | `{r['run_id']}` | `{r['ckpt_name']}` | {r['update']} | "
            f"`{r['ema_mode']}` | `{r['ref_name']}` | {mean_sd} | "
            f"{_fmt_val(r.get('tone_bacc_median'), '.4f')} | "
            f"{_fmt_val(r.get('trimmed_tone_bacc_mean'), '.4f')} | "
            f"{_fmt_val(r.get('wilcoxon_p_vs_bible'), '.4g')} | "
            f"{_fmt_val(r.get('wilcoxon_p_vs_waxal_s4'), '.4g')} | {verdict} | "
            f"{_fmt_val(r.get('cer_pct'), '.2f', '%')} | "
            f"{_fmt_val(r.get('wer_pct'), '.2f', '%')} | "
            f"{_fmt_val(r.get('rtf'), '.3f')} |"
        )

    lines.extend(["", "## Winners", ""])
    for key, label in (
        ("best_overall", "Best overall"),
        ("best_bible", "Best `bible` ref (official Stage 3 gate)"),
        ("best_waxal_s4", "Best `waxal_s4` ref"),
    ):
        w = sweep_summary.get(key)
        if w:
            lines.append(
                f"- **{label}**: `{w['run_id']}` (`{w['ckpt_name']}`, update={w['update']}, "
                f"use_ema={w['use_ema']}, ref={w['ref_name']}) — "
                f"`tone_bacc={_fmt_val(w['tone_bacc_mean'])}` (median `{_fmt_val(w['tone_bacc_median'])}`, "
                f"trimmed `{_fmt_val(w['trimmed_tone_bacc_mean'])}`), "
                f"`p_bible={_fmt_val(w['wilcoxon_p_vs_bible'], '.4g')}`, "
                f"CER `{_fmt_val(w.get('cer_pct'), '.2f', '%')}`, Gate: **{w['gate_verdict']}**"
            )
    lines.append("")
    return "\n".join(lines)


def _copy_winning_run_bundle(src_run_dir: Path, dst_dir: Path) -> None:
    """Copy a winning condition's 30 WAVs + summary.json + per_clip_scores.csv (+ ASR files) atomically."""
    dst_dir = Path(dst_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_wavs = dst_dir / "wavs"
    dst_wavs.mkdir(parents=True, exist_ok=True)
    for w in sorted((src_run_dir / "wavs").glob("*.wav")):
        copy_file_atomic(w, dst_wavs / w.name)
    for fname in ("summary.json", "per_clip_scores.csv", "asr_griot_summary.json", "asr_griot_per_clip.csv"):
        src_f = src_run_dir / fname
        if src_f.exists():
            copy_file_atomic(src_f, dst_dir / fname)


def run_checkpoint_sweep(
    *,
    ckpt_dir: Path,
    vocab_path: Path,
    out_dir: Path,
    refs: dict[str, tuple[Path, str]],
    sentences_path: Path = DEFAULT_SENTENCES,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    fallback_ckpt_dir: Path | None = None,
    max_ckpts: int = 4,
    ema_modes: tuple[str, ...] = ("ema", "raw"),
    speed: float = 1.0,
    nfe: int = 32,
    seed: int = 0,
    device: str | None = None,
    workers: int = 2,
    min_tone_bacc: float = 0.60,
    max_p_value: float = 0.05,
    run_griot_asr: bool = False,
    griot_dir: str | None = None,
    asr_device: str | None = None,
    best_ckpt_out: Path | None = None,
    model_loader_fn: Callable[[Path, Path, str, bool], Any] | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
    inspect_update_fn: Callable[[Path], int] | None = None,
) -> dict[str, Any]:
    """Evaluate up to `max_ckpts` deduplicated checkpoints across `ema_modes` x `refs`.

    - Loads `F5Batch` ONCE per `(ckpt, use_ema)` pair and frees cleanly before next pair.
    - Loads `Qlerqly/griot-nano-1` ONCE after all synthesis completes when `run_griot_asr=True`.
    - Exports `k=137, 153, 172, 211` ear-test WAVs as `<k>_r2_<ckpt_tag>_<ema_mode>_<ref>.wav`.
    - Writes `sweep_summary.{json,md}`, `best_bible/`, `best_waxal_s4/`, and optional `model_best.pt`.
    """
    if not refs:
        raise ValueError("At least one reference clip is required for checkpoint sweep")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ear_dir = out_dir / "ear_test_wavs"
    ear_dir.mkdir(parents=True, exist_ok=True)

    sentences = load_sentences(sentences_path)
    selected_ckpts = discover_and_select_checkpoints(
        ckpt_dir=Path(ckpt_dir),
        fallback_ckpt_dir=Path(fallback_ckpt_dir) if fallback_ckpt_dir else None,
        max_ckpts=max_ckpts,
        inspect_update_fn=inspect_update_fn,
    )

    if device is None:
        try:
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            dev = "cpu"
    else:
        dev = str(device)

    B = _import_bakeoff()
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import phase0_checks as p0

    def _default_load(ck_p: Path, voc_p: Path, d: str, ue: bool):
        B._patch_torchaudio_soundfile()
        return p0.F5Batch(str(ck_p), str(voc_p), d, use_ema=ue)

    loader = model_loader_fn or _default_load

    run_records: list[dict[str, Any]] = []
    run_dirs_by_id: dict[str, Path] = {}
    run_summaries_by_id: dict[str, dict[str, Any]] = {}

    for ck in selected_ckpts:
        for ema_mode in ema_modes:
            mode_clean = ema_mode.strip().lower()
            if mode_clean not in ("ema", "raw"):
                raise ValueError(f"Unsupported ema_mode {ema_mode!r}; expected 'ema' or 'raw'")
            use_ema = mode_clean == "ema"

            f5_model = loader(Path(ck["path"]), Path(vocab_path), dev, use_ema)
            try:
                for ref_name, (ref_wav_path, ref_text) in refs.items():
                    run_id = f"r2_{ck['tag']}_{mode_clean}_{ref_name}"
                    run_dir = out_dir / "runs" / run_id
                    wav_dir = run_dir / "wavs"

                    synth_meta = synthesize_eval_clips(
                        sentences=sentences,
                        ckpt_path=Path(ck["path"]),
                        vocab_path=Path(vocab_path),
                        ref_wav_path=Path(ref_wav_path),
                        ref_text=ref_text,
                        out_wav_dir=wav_dir,
                        speed=speed,
                        nfe=nfe,
                        seed=seed,
                        device=dev,
                        use_ema=use_ema,
                        f5_model=f5_model,
                    )
                    summary = run_eval(
                        sentences_path=sentences_path,
                        cand_dir=wav_dir,
                        out_dir=run_dir,
                        baseline_csv=baseline_csv,
                        baseline_set=DEFAULT_BASELINE_SET,
                        real_parquet=real_parquet,
                        real_dir=real_dir,
                        set_name=run_id,
                        min_tone_bacc=min_tone_bacc,
                        max_p_value=max_p_value,
                        workers=workers,
                        synth_meta=synth_meta,
                        run_griot_asr=False,
                        ear_test_dir=ear_dir,
                        ear_test_name=run_id,
                    )
                    sb = summary["sidebar"]
                    trimmed = sb["trimmed_gold_L_ge_3"]
                    p_bible = (
                        sb["vs_f5v2_ref_bible"]["paired"]["wilcoxon_p"]
                        if sb.get("vs_f5v2_ref_bible")
                        else summary["paired"]["wilcoxon_p"]
                    )
                    p_s4 = (
                        sb["vs_f5v2_ref_waxal_s4"]["paired"]["wilcoxon_p"]
                        if sb.get("vs_f5v2_ref_waxal_s4")
                        else None
                    )
                    rec = {
                        "run_id": run_id,
                        "ckpt_path": str(ck["path"]),
                        "ckpt_name": ck["name"],
                        "ckpt_tag": ck["tag"],
                        "update": int(ck["update"]),
                        "ema_mode": mode_clean,
                        "use_ema": bool(use_ema),
                        "ref_name": ref_name,
                        "n_scored": summary["n_scored"],
                        "expected_n": summary["expected_n"],
                        "tone_bacc_mean": summary["candidate"]["tone_bacc_mean"],
                        "tone_bacc_sd": summary["candidate"]["tone_bacc_sd"],
                        "tone_bacc_median": summary["candidate"]["tone_bacc_median"],
                        "trimmed_tone_bacc_mean": trimmed["tone_bacc_mean"],
                        "trimmed_tone_bacc_median": trimmed["tone_bacc_median"],
                        "trimmed_excluded_ks": trimmed["excluded_ks"],
                        "unit_r_mean": summary["candidate"].get("unit_r_mean"),
                        "frame_r_mean": summary["candidate"].get("frame_r_mean"),
                        "wilcoxon_p_vs_bible": p_bible,
                        "wilcoxon_p_vs_waxal_s4": p_s4,
                        "gate_passed": summary["gate"]["passed"],
                        "gate_verdict": summary["gate"]["verdict"],
                        "cer_pct": None,
                        "wer_pct": None,
                        "rtf": synth_meta.get("rtf"),
                        "run_dir": str(run_dir),
                    }
                    run_records.append(rec)
                    run_dirs_by_id[run_id] = run_dir
                    run_summaries_by_id[run_id] = summary
            finally:
                del f5_model
                _free_mem_safe()

    # Load Qlerqly/griot-nano-1 ONCE across all generated WAV directories
    if run_griot_asr and run_records:
        dev_asr = asr_device or dev
        griot_model = None
        transcribe_fn = asr_transcribe_fn
        if transcribe_fn is None:
            import compare_asr as ASR

            griot_model = ASR.Griot(griot_dir, dev_asr)

            def _shared_transcribe(wav_16k: np.ndarray, _sent: dict) -> str:
                return griot_model.transcribe(wav_16k, "aka")

            transcribe_fn = _shared_transcribe

        try:
            for rec in run_records:
                run_id = rec["run_id"]
                run_dir = run_dirs_by_id[run_id]
                asr_summary = B.score_asr_griot(
                    sentences=sentences,
                    cand_wav_dir=run_dir / "wavs",
                    cond_out_dir=run_dir,
                    device=dev_asr,
                    griot_dir=griot_dir,
                    transcribe_fn=transcribe_fn,
                )
                rec["cer_pct"] = asr_summary.get("cer_pct")
                rec["wer_pct"] = asr_summary.get("wer_pct")
                summary_obj = run_summaries_by_id[run_id]
                summary_obj["asr_griot"] = asr_summary
                write_json_atomic(run_dir / "summary.json", summary_obj)
        finally:
            if griot_model is not None:
                del griot_model
                _free_mem_safe()

    # Rank all conditions by tone_bacc_mean descending (tie-break trimmed mean desc, CER asc)
    def _rank_key(r: dict[str, Any]):
        tb = r.get("tone_bacc_mean")
        tb_v = float(tb) if (tb is not None and math.isfinite(float(tb))) else -1.0
        tr = r.get("trimmed_tone_bacc_mean")
        tr_v = float(tr) if (tr is not None and math.isfinite(float(tr))) else -1.0
        cer = r.get("cer_pct")
        cer_v = float(cer) if (cer is not None and math.isfinite(float(cer))) else 1e9
        return (-tb_v, -tr_v, cer_v, r["run_id"])

    ranked = sorted(run_records, key=_rank_key)
    for idx, r in enumerate(ranked, 1):
        r["rank"] = idx

    best_overall = ranked[0] if ranked else None
    best_bible = next((r for r in ranked if r["ref_name"] == "bible"), None)
    best_waxal_s4 = next((r for r in ranked if r["ref_name"] == "waxal_s4"), None)

    if best_bible is not None:
        _copy_winning_run_bundle(run_dirs_by_id[best_bible["run_id"]], out_dir / "best_bible")
    if best_waxal_s4 is not None:
        _copy_winning_run_bundle(run_dirs_by_id[best_waxal_s4["run_id"]], out_dir / "best_waxal_s4")

    best_model_meta: dict[str, Any] | None = None
    if best_overall is not None:
        best_model_meta = {
            "run_id": best_overall["run_id"],
            "ckpt": best_overall["ckpt_name"],
            "source_ckpt": best_overall["ckpt_path"],
            "ckpt_tag": best_overall["ckpt_tag"],
            "update": best_overall["update"],
            "use_ema": best_overall["use_ema"],
            "ema_mode": best_overall["ema_mode"],
            "ref": best_overall["ref_name"],
            "tone_bacc": best_overall["tone_bacc_mean"],
            "tone_bacc_median": best_overall["tone_bacc_median"],
            "trimmed_tone_bacc_mean": best_overall["trimmed_tone_bacc_mean"],
            "wilcoxon_p_vs_bible": best_overall["wilcoxon_p_vs_bible"],
            "wilcoxon_p_vs_waxal_s4": best_overall["wilcoxon_p_vs_waxal_s4"],
            "gate_verdict": best_overall["gate_verdict"],
            "cer_pct": best_overall["cer_pct"],
            "wer_pct": best_overall["wer_pct"],
        }
        write_json_atomic(out_dir / "best_model_meta.json", best_model_meta)
        if best_ckpt_out is not None:
            bco = Path(best_ckpt_out)
            dst_ckpt = bco if bco.suffix == ".pt" else (bco / "model_best.pt")
            copy_file_atomic(Path(best_overall["ckpt_path"]), dst_ckpt)
            best_model_meta["saved_ckpt"] = str(dst_ckpt)
            write_json_atomic(dst_ckpt.parent / "best_model_meta.json", best_model_meta)
            write_json_atomic(out_dir / "best_model_meta.json", best_model_meta)

    sweep_summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ckpt_dir": str(ckpt_dir),
        "vocab_path": str(vocab_path),
        "ema_modes": list(ema_modes),
        "refs": list(refs.keys()),
        "checkpoints_selected": [
            {"name": c["name"], "path": str(c["path"]), "tag": c["tag"], "update": int(c["update"])}
            for c in selected_ckpts
        ],
        "counts": {
            "total": len(ranked),
            "ok": len(ranked),
            "passed_gate": sum(1 for r in ranked if r["gate_passed"]),
        },
        "best_overall": best_overall,
        "best_bible": best_bible,
        "best_waxal_s4": best_waxal_s4,
        "best_model_meta": best_model_meta,
        "runs": ranked,
    }
    write_json_atomic(out_dir / "sweep_summary.json", sweep_summary)
    write_text_atomic(out_dir / "sweep_summary.md", format_sweep_markdown(sweep_summary))
    return sweep_summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand-dir", default=None, help="Directory with synthesized {k:03d}.wav clips")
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
    # Optional Griot round-trip ASR and ear-test export
    ap.add_argument("--run-griot-asr", action="store_true", help="Score synthesized clips with Qlerqly/griot-nano-1")
    ap.add_argument("--griot-dir", default=None, help="Optional local snapshot dir for Qlerqly/griot-nano-1")
    ap.add_argument("--asr-device", default=None, help="Device for Griot ASR (default: same as --device or auto)")
    ap.add_argument("--ear-test-dir", default=None, help="Optional dir to export ear-test WAVs (k=137,153,172,211)")
    # Optional synthesis before scoring (Colab / GPU)
    ap.add_argument("--synthesize", action="store_true", help="Synthesize the 30 clips with F5-TTS before scoring")
    ap.add_argument("--ckpt", help="F5-TTS checkpoint path (required with --synthesize)")
    ap.add_argument("--vocab", help="F5-TTS vocab.txt path (required with --synthesize / --sweep)")
    ap.add_argument("--ref-wav", help="Reference WAV path (required with --synthesize)")
    ap.add_argument("--ref-text", help="Reference transcript string")
    ap.add_argument("--ref-text-file", help="Path to reference transcript .txt file")
    ap.add_argument("--speed", type=float, default=1.0, help="F5-TTS speech speed (default: 1.0)")
    ap.add_argument("--nfe", type=int, default=32, help="F5-TTS NFE steps (default: 32)")
    ap.add_argument("--seed", type=int, default=0, help="F5-TTS synthesis seed (default: 0)")
    ap.add_argument("--device", default=None, help="Device for synthesis (default: cuda if available else cpu)")
    ap.add_argument("--no-ema", action="store_true", help="Use raw weights instead of EMA for synthesis")
    # Multi-checkpoint sweep mode
    ap.add_argument("--sweep", action="store_true", help="Run multi-checkpoint x EMA x ref evaluation sweep")
    ap.add_argument("--ckpt-dir", default=None, help="Local directory containing model_<N>.pt / model_last.pt")
    ap.add_argument("--fallback-ckpt-dir", default=None, help="Fallback dir (e.g. Drive backups) if --ckpt-dir empty")
    ap.add_argument("--max-ckpts", type=int, default=4, help="Max evenly spaced checkpoints to evaluate (default: 4)")
    ap.add_argument("--ema-modes", default="ema,raw", help="Comma-separated EMA modes (default: ema,raw)")
    ap.add_argument("--refs", default="bible,waxal_s4", help="Comma-separated reference tags (default: bible,waxal_s4)")
    ap.add_argument("--bible-ref-wav", default=None, help="Bible reference WAV for --sweep")
    ap.add_argument("--bible-ref-txt", default=None, help="Bible reference transcript file for --sweep")
    ap.add_argument("--waxal-s4-ref-wav", default=None, help="waxal_s4 reference WAV for --sweep")
    ap.add_argument("--waxal-s4-ref-txt", default=None, help="waxal_s4 reference transcript file for --sweep")
    ap.add_argument("--best-ckpt-out", default=None, help="Optional path/dir to save winning model_best.pt + meta")
    return ap


def _parse_sweep_refs(args) -> dict[str, tuple[Path, str]]:
    want = [r.strip() for r in str(args.refs).split(",") if r.strip()]
    out: dict[str, tuple[Path, str]] = {}
    for rname in want:
        if rname == "bible":
            w = args.bible_ref_wav or args.ref_wav
            tf = args.bible_ref_txt or args.ref_text_file
            txt = Path(tf).read_text(encoding="utf-8").strip() if tf else (args.ref_text or "")
            if w and txt:
                out["bible"] = (Path(w), txt)
        elif rname == "waxal_s4":
            w = args.waxal_s4_ref_wav
            tf = args.waxal_s4_ref_txt
            txt = Path(tf).read_text(encoding="utf-8").strip() if tf else ""
            if w and txt:
                out["waxal_s4"] = (Path(w), txt)
        else:
            raise ValueError(f"Unsupported sweep ref name: {rname!r}")
    return out


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.sweep:
        if not args.ckpt_dir:
            sys.exit("error: --sweep requires --ckpt-dir")
        vocab_p = Path(args.vocab) if args.vocab else (Path(args.ckpt_dir) / "vocab.txt")
        if not vocab_p.exists() and args.fallback_ckpt_dir:
            fb_v = Path(args.fallback_ckpt_dir) / "vocab.txt"
            if fb_v.exists():
                vocab_p = fb_v
        if not vocab_p.exists():
            sys.exit(f"error: --sweep vocab.txt not found: {vocab_p}")
        refs = _parse_sweep_refs(args)
        if not refs:
            sys.exit("error: --sweep requires at least one valid ref (--bible-ref-wav/txt and/or --waxal-s4-ref-wav/txt)")
        ema_modes = tuple(m.strip() for m in str(args.ema_modes).split(",") if m.strip())
        sweep = run_checkpoint_sweep(
            ckpt_dir=Path(args.ckpt_dir),
            vocab_path=vocab_p,
            out_dir=Path(args.out),
            refs=refs,
            sentences_path=Path(args.sentences),
            baseline_csv=Path(args.baseline_csv),
            real_parquet=Path(args.real_parquet) if args.real_parquet else None,
            real_dir=Path(args.real_dir) if args.real_dir else None,
            fallback_ckpt_dir=Path(args.fallback_ckpt_dir) if args.fallback_ckpt_dir else None,
            max_ckpts=args.max_ckpts,
            ema_modes=ema_modes,
            speed=args.speed,
            nfe=args.nfe,
            seed=args.seed,
            device=args.device,
            workers=args.workers,
            min_tone_bacc=args.min_tone_bacc,
            max_p_value=args.max_p_value,
            run_griot_asr=args.run_griot_asr,
            griot_dir=args.griot_dir,
            asr_device=args.asr_device,
            best_ckpt_out=Path(args.best_ckpt_out) if args.best_ckpt_out else None,
        )
        print("\n" + format_sweep_markdown(sweep), flush=True)
        return 0

    if not args.cand_dir:
        sys.exit("error: --cand-dir is required unless --sweep is set")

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
        run_griot_asr=args.run_griot_asr,
        griot_dir=args.griot_dir,
        asr_device=args.asr_device or args.device,
        ear_test_dir=Path(args.ear_test_dir) if args.ear_test_dir else None,
    )
    c, b, p, g = summary["candidate"], summary["baseline"], summary["paired"], summary["gate"]
    asr_line = ""
    if "asr_griot" in summary:
        a = summary["asr_griot"]
        asr_line = f"  Griot-nano-1 ASR    : CER={a.get('cer_pct')}% WER={a.get('wer_pct')}%\n"
    print(
        f"\nStage 3 Tone Gate [{g['verdict']}] ({summary['set_name']} vs {summary['baseline_set']})\n"
        f"  Candidate tone_bacc : {c['tone_bacc_mean']:.3f} ± {c['tone_bacc_sd']:.3f} "
        f"(median={c.get('tone_bacc_median', float('nan')):.3f}, "
        f"n={summary['n_scored']}/{summary['expected_n']}, unit_r={c.get('unit_r_mean', float('nan')):.3f}, "
        f"frame_r={c.get('frame_r_mean', float('nan')):.3f})\n"
        f"  Baseline tone_bacc  : {b['tone_bacc_mean']:.3f} ± {b['tone_bacc_sd']:.3f} (n={b['n']})\n"
        f"  Paired diff         : {p['mean_diff']:+.3f} (median {p['median_diff']:+.3f}; "
        f"improved/tied/regressed = {p['n_improved']}/{p['n_tied']}/{p['n_regressed']})\n"
        f"  Wilcoxon p          : {p['wilcoxon_p']:.4g} (one-sided greater: {p['wilcoxon_p_greater']:.4g})\n"
        f"{asr_line}"
        f"  Gate criteria       : complete={g['complete']}, mean >= {g['min_tone_bacc']:.2f} ({g['passed_tone_bacc']}), "
        f"p < {g['max_p_value']:.2f} ({g['passed_wilcoxon']})\n"
        f"  Next step           : Amos's ear test on the 30 synthesized clips in {args.cand_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
