#!/usr/bin/env python3
"""Stage 3 Eval Suite v2 — Additive Diagnostic Scorer & Tier-4 Guardrail (CPU).

Leaves the locked 30-sentence evaluator (`scripts/stage3_eval_gate.py`) 100%
untouched for historical continuity while adding the acoustic & metric forensics
upgrades:
  1. `f0_st_v2(y, adaptive=True)`: fixes the ~24-27 ms Praat pitch timestamp
     offset bug (`p.xs()[0]` shift) and applies 2-pass speaker-adaptive pitch
     bounds (`[max(65, 0.55*m), min(400, 2.0*m)]`) to suppress octave jumps.
  2. Dual locked + v2 pairwise metrics per clip and per run:
       - Locked-compatible: `locked_tone_bacc`, `locked_unit_r`,
         `locked_frame_r`, `locked_coverage`
       - Eval v2: `v2_tone_bacc_3class`, `tone_bacc_2class` (2-class H/L
         balanced accuracy on declination-residualized F0 with configurable
         deadband, default 0.0 st), `unit_r`, `frame_r`, `coverage`,
         `trans_r` (consecutive aligned syllable-to-syllable F0 delta r),
         and `big_sign_acc` (sign agreement where `|ΔF0_gold| >= 1.5 st`).
  3. Tier-4 Reference-Free Voice & Prosody Guardrail across the 5 axes that
     distinguished `waxal_s4` from `native_asante` on 7/7 paired clips:
       - `artic_rate_nuclei_s`   target 4.3-5.5 nuclei / non-pause s
       - `rf_range_st`           target 11.0-15.0 st (5-95% F0 range)
       - `rf_resid_sd`           target 3.2-4.3 st (residualized nucleus F0 SD)
       - `hnr_db`                target >= 13.0 dB (median Praat HNR)
       - `pitch_glitch_rate`     target <= 0.004 (adjacent voiced |ΔF0| > 3 st)
       - `spectral_slope_db_khz` target -7.5 to -5.0 dB/kHz (0.1-4 kHz slope)
       - `active_rms_dbfs`       active non-pause loudness (informational)
  4. Audited Eval-30 slice reporting:
       - `locked_30`:       all 30 clips
       - `asante_24`:       excludes 6 Fante/Fante-mixed clips
       - `asante_clean_18`: excludes 6 Fante + 6 flat real speakers
       - `asante_normal_9`: clean Asante clips with normal 8-18 st real range
       - `strict_clean_4`:  {100, 102, 106, 182}
       - `clean_ear_6`:     CLEAN_EAR_TEST_KS = [100, 102, 106, 172, 182, 189]

Examples:
  # Reference-based + Tier-4 scoring against local real WAVs:
  python scripts/stage3_eval_v2.py --cand-dir /path/to/cand --ref-dir /path/to/real --out /path/to/out

  # Reference-free Tier-4 guardrail screening on candidate WAVs or prompts:
  python scripts/stage3_eval_v2.py --cand-dir /path/to/wavs --reference-free-only --out /path/to/out
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import parselmouth
from scipy.signal import find_peaks
from scipy.stats import pearsonr

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage3_eval_gate as G  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Audited Eval-30 Slices
# ---------------------------------------------------------------------------
SR = G.SR
HOP = G.HOP
TH_H = G.TH_H
TH_L = G.TH_L

DEFAULT_SENTENCES = G.DEFAULT_SENTENCES
DEFAULT_BASELINE_CSV = G.DEFAULT_BASELINE_CSV
DEFAULT_BASELINE_SET = G.DEFAULT_BASELINE_SET
DEFAULT_MINIMAL_PAIRS = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"

# 2-class H/L default threshold on declination-residualized F0 (semitones).
# 0.0 st classifies res >= 0 as H and res < 0 as L (ignoring the noisy M band);
# callers may optionally pass deadband_st=0.5 to abstain inside (-0.5, +0.5) st.
DEFAULT_TONE_2CLASS_DEADBAND_ST = 0.0
BIG_TRANS_THRESHOLD_ST = 1.5

PITCH_FLOOR_HZ = 65.0
PITCH_CEILING_HZ = 400.0
ADAPTIVE_FLOOR_MULT = 0.55
ADAPTIVE_CEIL_MULT = 2.0
PITCH_GLITCH_THRESHOLD_ST = 3.0
PAUSE_TOP_DB = 25.0

# Audited Eval-30 subsets (from acoustic & linguistic forensics audit)
LOCKED_30_KS: tuple[int, ...] = (
    1, 11, 24, 27, 41, 45, 58, 61, 86, 96,
    100, 102, 106, 116, 124, 125, 137, 138, 153, 159,
    171, 172, 173, 177, 182, 183, 185, 189, 194, 211,
)
FANTE_KS: frozenset[int] = frozenset({11, 27, 96, 137, 138, 159})
FLAT_SPEAKER_KS: frozenset[int] = frozenset({45, 58, 124, 153, 171, 211})
EXTREME_RANGE_KS: frozenset[int] = frozenset({1, 24, 41, 61, 116, 137, 138, 172, 177, 183, 189})

ASANTE_24_KS: tuple[int, ...] = tuple(k for k in LOCKED_30_KS if k not in FANTE_KS)
ASANTE_CLEAN_18_KS: tuple[int, ...] = tuple(k for k in ASANTE_24_KS if k not in FLAT_SPEAKER_KS)
ASANTE_NORMAL_9_KS: tuple[int, ...] = tuple(k for k in ASANTE_CLEAN_18_KS if k not in EXTREME_RANGE_KS)
STRICT_CLEAN_4_KS: tuple[int, ...] = (100, 102, 106, 182)
CLEAN_EAR_TEST_KS: list[int] = [100, 102, 106, 172, 182, 189]

SLICE_DEFINITIONS: dict[str, tuple[int, ...]] = {
    "locked_30": LOCKED_30_KS,
    "asante_24": ASANTE_24_KS,
    "asante_clean_18": ASANTE_CLEAN_18_KS,
    "asante_normal_9": ASANTE_NORMAL_9_KS,
    "strict_clean_4": STRICT_CLEAN_4_KS,
    "clean_ear_6": tuple(CLEAN_EAR_TEST_KS),
}

# Tier-4 Voice & Prosody Guardrail target corridors
TIER4_TARGETS: dict[str, Any] = {
    "artic_rate_nuclei_s": (4.3, 5.5),
    "rf_range_st": (11.0, 15.0),
    "rf_resid_sd": (3.2, 4.3),
    "hnr_db_min": 13.0,
    "pitch_glitch_rate_max": 0.004,
    "spectral_slope_db_khz": (-7.5, -5.0),
}

TIER4_FLAG_KEYS: tuple[str, ...] = (
    "pass_artic_rate",
    "pass_rf_range_st",
    "pass_rf_resid_sd",
    "pass_hnr_db",
    "pass_pitch_glitch_rate",
    "pass_spectral_slope",
)


# ---------------------------------------------------------------------------
# Pitch Extraction v2 (Timestamp Shift Fix + 2-Pass Adaptive Bounds)
# ---------------------------------------------------------------------------
def f0_hz_v2(
    y: np.ndarray,
    adaptive: bool = True,
    pitch_floor: float = PITCH_FLOOR_HZ,
    pitch_ceiling: float = PITCH_CEILING_HZ,
) -> np.ndarray:
    """Extract 10 ms frame-aligned F0 in Hz (NaN for unvoiced).

    Fixes two verified defects in `stage3_eval_gate.f0_st()`:
      1. Shifts Praat's pitch track by `t0 = int(round(p.xs()[0] * SR / HOP))`
         so frame `i` aligns with `i * HOP / SR` seconds (matching `nuclei()`
         and `librosa.feature.mfcc(..., center=True)`).
      2. When `adaptive=True`, runs 2-pass speaker-adaptive pitch tracking:
         Pass 1 uses `[pitch_floor, pitch_ceiling]` (default 65-400 Hz) to
         estimate voiced median `m`; Pass 2 re-extracts with
         `[max(65, 0.55*m), min(400, 2.0*m)]` to suppress octave jumps.
    """
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    n = 1 + len(y64) // HOP
    out = np.full(n, np.nan, dtype=float)
    min_samples = int(math.ceil(3.2 * SR / max(float(pitch_floor), 1.0)))
    if len(y64) < min_samples or not np.any(np.abs(y64) > 0):
        return out

    snd = parselmouth.Sound(y64, SR)
    try:
        p = snd.to_pitch_ac(
            time_step=HOP / SR,
            pitch_floor=float(pitch_floor),
            pitch_ceiling=float(pitch_ceiling),
        )
    except parselmouth.PraatError:
        return out

    if adaptive:
        f1 = p.selected_array["frequency"]
        v1 = f1 > 0
        if int(np.sum(v1)) > 0:
            med_hz = float(np.median(f1[v1]))
            floor2 = max(float(pitch_floor), ADAPTIVE_FLOOR_MULT * med_hz)
            ceil2 = min(float(pitch_ceiling), ADAPTIVE_CEIL_MULT * med_hz)
            if ceil2 > floor2 + 10.0:
                try:
                    p = snd.to_pitch_ac(
                        time_step=HOP / SR,
                        pitch_floor=floor2,
                        pitch_ceiling=ceil2,
                    )
                except parselmouth.PraatError:
                    pass

    f = p.selected_array["frequency"]
    xs = p.xs()
    if len(f) == 0 or len(xs) == 0:
        return out

    t0 = int(round(float(xs[0]) * SR / HOP))
    vals = np.full(len(f), np.nan, dtype=float)
    v = f > 0
    vals[v] = f[v]

    dst_start = max(0, t0)
    src_start = max(0, -t0)
    dst_end = min(n, t0 + len(vals))
    if dst_end > dst_start:
        out[dst_start:dst_end] = vals[src_start : src_start + (dst_end - dst_start)]
    return out


def _hz_to_st(f0_hz: np.ndarray) -> np.ndarray:
    f = np.asarray(f0_hz, dtype=float)
    out = np.full(len(f), np.nan, dtype=float)
    v = np.isfinite(f) & (f > 0)
    if np.any(v):
        med = float(np.median(f[v]))
        if med > 0:
            out[v] = 12.0 * np.log2(f[v] / med)
    return out


def f0_st_v2(
    y: np.ndarray,
    adaptive: bool = True,
    pitch_floor: float = PITCH_FLOOR_HZ,
    pitch_ceiling: float = PITCH_CEILING_HZ,
) -> np.ndarray:
    """Frame-aligned semitone F0 (relative to voiced median) with t0 shift and
    optional 2-pass speaker-adaptive pitch bounds."""
    return _hz_to_st(
        f0_hz_v2(y, adaptive=adaptive, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    )


def _safe_nuclei(y: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Extract voiced syllable-nucleus peak indices aligned with `f0`, safely
    handling short or silent audio."""
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(y64) < int(0.08 * SR) or not np.any(np.abs(y64) > 0):
        return np.array([], dtype=int)
    try:
        it = parselmouth.Sound(y64, SR).to_intensity(minimum_pitch=100, time_step=HOP / SR)
    except parselmouth.PraatError:
        return np.array([], dtype=int)
    v = it.values[0]
    xs = it.xs()
    if len(v) == 0 or len(xs) == 0:
        return np.array([], dtype=int)
    t0 = int(round(float(xs[0]) * SR / HOP))
    pk, _ = find_peaks(v, prominence=2.0, distance=10)
    pk = pk + t0
    keep = [
        int(p)
        for p in pk
        if 0 <= p < len(f0) and np.isfinite(f0[max(0, p - 2) : p + 3]).sum() >= 2
    ]
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------------------
# Eval v2 Pairwise Tone Metrics
# ---------------------------------------------------------------------------
def tone_bacc_2class(
    res_gold: np.ndarray,
    res_pred: np.ndarray,
    deadband_st: float = DEFAULT_TONE_2CLASS_DEADBAND_ST,
) -> float:
    """2-class H/L balanced accuracy on declination-residualized F0 (semitones).

    Ignores the noisy spontaneous-speech M band:
      - `deadband_st == 0.0` (default): gold H is `res_gold >= 0.0`, gold L is
        `res_gold < 0.0`; predicted H is `res_pred >= 0.0`, L is `< 0.0`.
      - `deadband_st > 0.0` (e.g. 0.5 st): gold units with `|res_gold| < deadband_st`
        are excluded (deadband abstain); gold H is `>= deadband_st`, gold L is
        `<= -deadband_st`; candidate uses the 0.0 st midpoint (`>= 0` vs `< 0`).
    """
    rg = np.asarray(res_gold, dtype=float)
    rp = np.asarray(res_pred, dtype=float)
    db = max(0.0, float(deadband_st))
    ok = np.isfinite(rg) & np.isfinite(rp)
    if not np.any(ok):
        return float("nan")
    rg_ok = rg[ok]
    rp_ok = rp[ok]
    h_mask = rg_ok >= db
    l_mask = (rg_ok < 0.0) if db == 0.0 else (rg_ok <= -db)
    recalls = []
    if np.any(h_mask):
        recalls.append(float(np.mean(rp_ok[h_mask] >= 0.0)))
    if np.any(l_mask):
        recalls.append(float(np.mean(rp_ok[l_mask] < 0.0)))
    return float(np.mean(recalls)) if recalls else float("nan")


def transition_metrics(
    res_gold: np.ndarray,
    res_pred: np.ndarray,
    big_step_st: float = BIG_TRANS_THRESHOLD_ST,
) -> dict[str, Any]:
    """Compute consecutive aligned syllable-to-syllable F0 delta metrics.

    Over consecutive aligned valid (both-finite) syllable nuclei:
      `ΔF0_i = F0_{i+1} - F0_i`
    Returns:
      - `trans_r`: Pearson r of `ΔF0_gold` vs `ΔF0_pred` (NaN if <3 deltas or
        zero variance).
      - `big_sign_acc`: sign agreement (`sign(ΔF0_pred) == sign(ΔF0_gold)`) on
        transitions where `|ΔF0_gold| >= big_step_st` (default 1.5 st).
      - `n_transitions`, `n_big_transitions`.
    """
    rg = np.asarray(res_gold, dtype=float)
    rp = np.asarray(res_pred, dtype=float)
    both = np.isfinite(rg) & np.isfinite(rp)
    rg_v = rg[both]
    rp_v = rp[both]
    if len(rg_v) < 2:
        return {
            "trans_r": float("nan"),
            "big_sign_acc": float("nan"),
            "n_transitions": 0,
            "n_big_transitions": 0,
        }
    dr = np.diff(rg_v)
    dc = np.diff(rp_v)
    if len(dr) >= 3 and np.std(dr) > 0 and np.std(dc) > 0:
        trans_r = float(pearsonr(dr, dc)[0])
    else:
        trans_r = float("nan")
    big_mask = np.abs(dr) >= float(big_step_st)
    n_big = int(np.sum(big_mask))
    if n_big > 0:
        big_sign_acc = float(np.mean(np.sign(dc[big_mask]) == np.sign(dr[big_mask])))
    else:
        big_sign_acc = float("nan")
    return {
        "trans_r": trans_r,
        "big_sign_acc": big_sign_acc,
        "n_transitions": int(len(dr)),
        "n_big_transitions": n_big,
    }


def score_pair_v2(
    yr: np.ndarray,
    yc: np.ndarray,
    *,
    adaptive: bool = True,
    deadband_st: float = DEFAULT_TONE_2CLASS_DEADBAND_ST,
    big_step_st: float = BIG_TRANS_THRESHOLD_ST,
    include_locked: bool = True,
) -> dict[str, Any]:
    """Compute both locked-compatible DunDun metrics and Eval Suite v2 metrics
    between trimmed 16 kHz real audio `yr` and candidate audio `yc`."""
    fr = f0_st_v2(yr, adaptive=adaptive)
    fc = f0_st_v2(yc, adaptive=adaptive)

    _, wp = librosa.sequence.dtw(X=G.mfcc(yr), Y=G.mfcc(yc), metric="cosine")
    wp = wp[::-1]
    r2c: dict[int, list[int]] = {}
    for i, j in wp:
        r2c.setdefault(int(i), []).append(int(j))

    a = np.array([fr[min(int(i), len(fr) - 1)] for i, _ in wp], dtype=float)
    b = np.array([fc[min(int(j), len(fc) - 1)] for _, j in wp], dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(ok)) > 10 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
        frame_r = float(pearsonr(a[ok], b[ok])[0])
    else:
        frame_r = float("nan")

    pk = _safe_nuclei(yr, fr)
    win_r = [np.arange(p, min(p + 7, len(fr))) for p in pk]
    win_c = [
        np.array(sorted({j for i in w for j in r2c.get(int(i), [])}), dtype=int)
        for w in win_r
    ]
    win_c = [w[w < len(fc)] for w in win_c]

    vr = G.unit_vals(fr, win_r)
    vc = G.unit_vals(fc, win_c)
    tr = pk * HOP / SR
    tc = np.array([np.mean(w) * HOP / SR if len(w) else np.nan for w in win_c], dtype=float)

    resr, labr = G.dundun_labels(vr, tr)
    resc, labc = G.dundun_labels(vc, np.nan_to_num(tc))
    both = np.isfinite(resr) & np.isfinite(resc)

    if int(np.sum(both)) > 4 and np.std(resr[both]) > 0 and np.std(resc[both]) > 0:
        unit_r = float(pearsonr(resr[both], resc[both])[0])
    else:
        unit_r = float("nan")

    tmet = transition_metrics(resr, resc, big_step_st=big_step_st)
    bacc_2cl = tone_bacc_2class(resr, resc, deadband_st=deadband_st)
    bacc_3cl = G.balanced_acc(labr, labc)

    out: dict[str, Any] = {
        "n_units": int(len(pk)),
        "coverage": float(both.mean()) if len(pk) else float("nan"),
        "v2_tone_bacc_3class": bacc_3cl,
        "tone_bacc_2class": bacc_2cl,
        "unit_r": unit_r,
        "frame_r": frame_r,
        "trans_r": tmet["trans_r"],
        "big_sign_acc": tmet["big_sign_acc"],
        "n_transitions": tmet["n_transitions"],
        "n_big_transitions": tmet["n_big_transitions"],
        "v2_gold_H": int(labr.count("H")),
        "v2_gold_M": int(labr.count("M")),
        "v2_gold_L": int(labr.count("L")),
    }

    if include_locked:
        locked = G.score_pair(yr, yc)
        out.update(
            {
                "locked_n_units": int(locked["n_units"]),
                "locked_coverage": float(locked["coverage"]),
                "locked_tone_bacc": float(locked["tone_bacc"]),
                "locked_unit_r": float(locked["unit_r"]),
                "locked_frame_r": float(locked["frame_r"]),
                "locked_gold_H": int(locked["gold_H"]),
                "locked_gold_M": int(locked["gold_M"]),
                "locked_gold_L": int(locked["gold_L"]),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Tier-4 Reference-Free Voice & Prosody Guardrail
# ---------------------------------------------------------------------------
def evaluate_tier4_flags(metrics: dict[str, Any]) -> dict[str, Any]:
    """Evaluate boolean Tier-4 guardrail flags and pass count from metric dict."""
    def _in_range(val: Any, lo: float, hi: float) -> bool:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return False
        return bool(math.isfinite(fv) and lo <= fv <= hi)

    def _ge(val: Any, lo: float) -> bool:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return False
        return bool(math.isfinite(fv) and fv >= lo)

    def _le(val: Any, hi: float) -> bool:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return False
        return bool(math.isfinite(fv) and fv <= hi)

    ar_lo, ar_hi = TIER4_TARGETS["artic_rate_nuclei_s"]
    rg_lo, rg_hi = TIER4_TARGETS["rf_range_st"]
    sd_lo, sd_hi = TIER4_TARGETS["rf_resid_sd"]
    sl_lo, sl_hi = TIER4_TARGETS["spectral_slope_db_khz"]

    flags = {
        "pass_artic_rate": _in_range(metrics.get("artic_rate_nuclei_s"), ar_lo, ar_hi),
        "pass_rf_range_st": _in_range(metrics.get("rf_range_st"), rg_lo, rg_hi),
        "pass_rf_resid_sd": _in_range(metrics.get("rf_resid_sd"), sd_lo, sd_hi),
        "pass_hnr_db": _ge(metrics.get("hnr_db"), TIER4_TARGETS["hnr_db_min"]),
        "pass_pitch_glitch_rate": _le(
            metrics.get("pitch_glitch_rate"), TIER4_TARGETS["pitch_glitch_rate_max"]
        ),
        "pass_spectral_slope": _in_range(metrics.get("spectral_slope_db_khz"), sl_lo, sl_hi),
    }
    pass_count = int(sum(1 for v in flags.values() if v))
    total = len(flags)
    return {
        **flags,
        "tier4_pass_count": pass_count,
        "tier4_total_checks": total,
        "tier4_all_pass": bool(pass_count == total),
    }


def tier4_guardrail(y: np.ndarray, *, adaptive: bool = True) -> dict[str, Any]:
    """Compute Tier-4 reference-free voice quality & prosody guardrail metrics
    and pass/fail flags on a trimmed 16 kHz mono float waveform `y`."""
    y32 = np.asarray(y, dtype=np.float32).reshape(-1)
    duration_s = float(len(y32)) / SR if len(y32) else 0.0

    f0_hz = f0_hz_v2(y32, adaptive=adaptive)
    f0_st = _hz_to_st(f0_hz)
    pk = _safe_nuclei(y32, f0_st)

    # Frame RMS active/pause mask (10 ms hop, 25 ms window, -25 dB from peak)
    if len(y32) >= 16:
        rms = librosa.feature.rms(y=y32, frame_length=min(400, len(y32)), hop_length=HOP)[0]
        rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
        peak_db = float(np.max(rms_db)) if len(rms_db) else -120.0
        active_mask = (rms_db > (peak_db - PAUSE_TOP_DB)) if peak_db > -100.0 else np.zeros(len(rms_db), dtype=bool)
        non_pause_s = float(np.sum(active_mask)) * (HOP / SR)
        pause_ratio = float(1.0 - np.mean(active_mask)) if len(active_mask) else float("nan")
        if np.any(active_mask):
            active_rms = float(np.sqrt(np.mean(rms[active_mask] ** 2)))
        else:
            active_rms = float(np.sqrt(np.mean(y32.astype(np.float64) ** 2)))
        overall_rms = float(np.sqrt(np.mean(y32.astype(np.float64) ** 2)))
        active_rms_dbfs = float(20.0 * np.log10(max(active_rms, 1e-12)))
        overall_rms_dbfs = float(20.0 * np.log10(max(overall_rms, 1e-12)))
    else:
        active_mask = np.zeros(0, dtype=bool)
        non_pause_s = 0.0
        pause_ratio = float("nan")
        active_rms_dbfs = float("nan")
        overall_rms_dbfs = float("nan")

    # 1. Articulation rate (nuclei per non-pause second)
    artic_rate_nuclei_s = float(len(pk) / non_pause_s) if non_pause_s > 0 else float("nan")

    # 2. Pitch range (5-95% st) and declination-residualized nucleus F0 SD
    st_valid = f0_st[np.isfinite(f0_st)]
    hz_valid = f0_hz[np.isfinite(f0_hz) & (f0_hz > 0)]
    rf_range_st = (
        float(np.percentile(st_valid, 95) - np.percentile(st_valid, 5))
        if len(st_valid) >= 2
        else float("nan")
    )
    f0_median_hz = float(np.median(hz_valid)) if len(hz_valid) else float("nan")
    rf_voiced = float(np.isfinite(f0_st).mean()) if len(f0_st) else float("nan")

    v_units = G.unit_vals(f0_st, [np.arange(p, min(p + 7, len(f0_st))) for p in pk])
    res, lab = G.dundun_labels(v_units, pk * HOP / SR)
    rf_resid_sd = float(np.nanstd(res)) if np.isfinite(res).any() else float("nan")
    n_lab = sum(x is not None for x in lab) or 1
    rf_fH = float(lab.count("H") / n_lab)
    rf_fM = float(lab.count("M") / n_lab)
    rf_fL = float(lab.count("L") / n_lab)

    res_fin = res[np.isfinite(res)]
    nuc_df0_p90_st = (
        float(np.percentile(np.abs(np.diff(res_fin)), 90))
        if len(res_fin) >= 2
        else float("nan")
    )

    # 3. Median Praat harmonicity (HNR dB via cross-correlation, matching forensics audit)
    hnr_db = float("nan")
    if len(y32) >= int(0.08 * SR) and np.any(np.abs(y32) > 0):
        try:
            harm = parselmouth.Sound(y32.astype(np.float64), SR).to_harmonicity_cc(
                time_step=HOP / SR, minimum_pitch=75.0
            )
            hv = harm.values[0]
            hv = hv[np.isfinite(hv) & (hv > -100.0)]
            if len(hv) > 0:
                hnr_db = float(np.median(hv))
        except parselmouth.PraatError:
            pass

    # 4. Pitch glitch rate: fraction of adjacent voiced 10 ms frames with |ΔF0| > 3.0 st
    if len(f0_st) >= 2:
        df = np.abs(np.diff(f0_st))
        ok_df = np.isfinite(df)
        pitch_glitch_rate = (
            float(np.mean(df[ok_df] > PITCH_GLITCH_THRESHOLD_ST))
            if np.any(ok_df)
            else float("nan")
        )
    else:
        pitch_glitch_rate = float("nan")

    # 5. Spectral slope (0.1-4.0 kHz linear slope in dB/kHz on voiced power spectrum)
    spectral_slope_db_khz = float("nan")
    voiced_centroid_hz = float("nan")
    if len(y32) >= 64 and np.any(np.abs(y32) > 0):
        n_fft = 512 if len(y32) >= 512 else 2 ** int(math.floor(math.log2(len(y32))))
        S = np.abs(librosa.stft(y32, n_fft=n_fft, hop_length=HOP))
        freqs = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
        fmask = (freqs >= 100.0) & (freqs <= 4000.0)
        n_frames = S.shape[1]
        if n_frames > 0 and int(np.sum(fmask)) >= 2:
            vf = np.isfinite(f0_st[:n_frames])
            if len(vf) < n_frames:
                vf = np.pad(vf, (0, n_frames - len(vf)), constant_values=False)
            if int(np.sum(vf)) >= 3:
                sel = vf
            elif len(active_mask) >= n_frames and int(np.sum(active_mask[:n_frames])) >= 3:
                sel = active_mask[:n_frames]
            else:
                sel = np.ones(n_frames, dtype=bool)

            pow_spec = np.mean(S[fmask][:, sel] ** 2, axis=1)
            power_db = 10.0 * np.log10(np.maximum(pow_spec, 1e-12))
            spectral_slope_db_khz = float(np.polyfit(freqs[fmask] / 1000.0, power_db, 1)[0])

            mag_sel = S[:, sel]
            mag_sum = np.sum(mag_sel, axis=0)
            valid_c = mag_sum > 1e-12
            if np.any(valid_c):
                cent = np.sum(freqs[:, None] * mag_sel[:, valid_c], axis=0) / mag_sum[valid_c]
                voiced_centroid_hz = float(np.mean(cent))

    metrics: dict[str, Any] = {
        "duration_s": duration_s,
        "non_pause_s": non_pause_s,
        "pause_ratio": pause_ratio,
        "n_nuclei": int(len(pk)),
        "artic_rate_nuclei_s": artic_rate_nuclei_s,
        "rf_range_st": rf_range_st,
        "rf_resid_sd": rf_resid_sd,
        "hnr_db": hnr_db,
        "pitch_glitch_rate": pitch_glitch_rate,
        "spectral_slope_db_khz": spectral_slope_db_khz,
        "active_rms_dbfs": active_rms_dbfs,
        "overall_rms_dbfs": overall_rms_dbfs,
        "f0_median_hz": f0_median_hz,
        "rf_voiced": rf_voiced,
        "nuc_df0_p90_st": nuc_df0_p90_st,
        "voiced_centroid_hz": voiced_centroid_hz,
        "rf_fH": rf_fH,
        "rf_fM": rf_fM,
        "rf_fL": rf_fL,
    }
    metrics.update(evaluate_tier4_flags(metrics))
    return metrics


# ---------------------------------------------------------------------------
# Slice Aggregation & Summary Formatting
# ---------------------------------------------------------------------------
def _agg_series(df: pd.DataFrame, col: str) -> dict[str, float]:
    if col not in df.columns:
        return {"mean": float("nan"), "median": float("nan"), "sd": float("nan"), "n": 0}
    vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"mean": float("nan"), "median": float("nan"), "sd": float("nan"), "n": 0}
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "sd": sd,
        "n": int(len(vals)),
    }


def summarize_subset(
    df: pd.DataFrame,
    *,
    expected_n: int | None = None,
    ks: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Summarize pairwise + Tier-4 metrics for a DataFrame subset."""
    if ks is not None and "k" in df.columns:
        sub = df[df["k"].isin(set(ks))].copy()
        exp_n = len(ks) if expected_n is None else int(expected_n)
    else:
        sub = df.copy()
        exp_n = len(sub) if expected_n is None else int(expected_n)

    err_series = sub["error"].fillna("") if "error" in sub.columns else pd.Series("", index=sub.index)
    ok_df = sub[err_series.astype(str) == ""]

    metric_cols = (
        "locked_tone_bacc",
        "locked_unit_r",
        "locked_frame_r",
        "locked_coverage",
        "v2_tone_bacc_3class",
        "tone_bacc_2class",
        "unit_r",
        "frame_r",
        "coverage",
        "trans_r",
        "big_sign_acc",
        "artic_rate_nuclei_s",
        "rf_range_st",
        "rf_resid_sd",
        "hnr_db",
        "pitch_glitch_rate",
        "spectral_slope_db_khz",
        "active_rms_dbfs",
    )
    stats: dict[str, Any] = {
        "expected_n": int(exp_n),
        "n_rows": int(len(sub)),
        "n_ok": int(len(ok_df)),
    }
    if ks is not None:
        stats["ks"] = [int(k) for k in ks]

    for col in metric_cols:
        if col in ok_df.columns:
            agg = _agg_series(ok_df, col)
            stats[f"{col}_mean"] = agg["mean"]
            stats[f"{col}_median"] = agg["median"]
            stats[f"{col}_sd"] = agg["sd"]

    # Clip-level and slice-mean Tier-4 guardrail summaries
    if "tier4_pass_count" in ok_df.columns and len(ok_df) > 0:
        pc = pd.to_numeric(ok_df["tier4_pass_count"], errors="coerce").dropna().to_numpy(dtype=float)
        ap = ok_df["tier4_all_pass"].dropna().astype(bool).to_numpy()
        stats["tier4_clip_mean_pass_count"] = float(np.mean(pc)) if len(pc) else float("nan")
        stats["tier4_clip_all_pass_rate"] = float(np.mean(ap)) if len(ap) else float("nan")
        stats["tier4_clip_all_pass_count"] = int(np.sum(ap))
    else:
        stats["tier4_clip_mean_pass_count"] = float("nan")
        stats["tier4_clip_all_pass_rate"] = float("nan")
        stats["tier4_clip_all_pass_count"] = 0

    mean_metrics = {
        "artic_rate_nuclei_s": stats.get("artic_rate_nuclei_s_mean"),
        "rf_range_st": stats.get("rf_range_st_mean"),
        "rf_resid_sd": stats.get("rf_resid_sd_mean"),
        "hnr_db": stats.get("hnr_db_mean"),
        "pitch_glitch_rate": stats.get("pitch_glitch_rate_mean"),
        "spectral_slope_db_khz": stats.get("spectral_slope_db_khz_mean"),
    }
    stats["tier4_on_means"] = evaluate_tier4_flags(mean_metrics)
    return stats


def summarize_slices(
    per_clip_df: pd.DataFrame,
    *,
    slices: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-clip scores across all audited Eval-30 subsets."""
    slice_map = SLICE_DEFINITIONS if slices is None else slices
    return {
        name: summarize_subset(per_clip_df, ks=ks, expected_n=len(ks))
        for name, ks in slice_map.items()
    }


def _annotate_slice_flags(row: dict[str, Any]) -> dict[str, Any]:
    k_val = row.get("k")
    try:
        k_int = int(k_val) if k_val is not None and not (isinstance(k_val, float) and math.isnan(k_val)) else None
    except (TypeError, ValueError):
        k_int = None
    if k_int is None:
        return row
    row["is_fante"] = k_int in FANTE_KS
    row["is_flat_speaker"] = k_int in FLAT_SPEAKER_KS
    row["is_extreme_range"] = k_int in EXTREME_RANGE_KS
    row["is_asante_clean_18"] = k_int in ASANTE_CLEAN_18_KS
    row["is_asante_normal_9"] = k_int in ASANTE_NORMAL_9_KS
    row["is_strict_clean_4"] = k_int in STRICT_CLEAN_4_KS
    row["is_clean_ear_test"] = k_int in CLEAN_EAR_TEST_KS
    return row


# ---------------------------------------------------------------------------
# Worker & Runner
# ---------------------------------------------------------------------------
def _score_one_paired(job: tuple) -> dict[str, Any]:
    set_name, k, sid, cand_path, real_src, adaptive, deadband_st, big_step_st = job
    base = {"set": set_name, "k": int(k), "id": str(sid), "cand_wav": str(cand_path)}
    try:
        yr = G._read_audio_source(real_src)
        yc = G._read_audio_source(Path(cand_path))
        d = score_pair_v2(
            yr,
            yc,
            adaptive=adaptive,
            deadband_st=deadband_st,
            big_step_st=big_step_st,
            include_locked=True,
        )
        d.update(tier4_guardrail(yc, adaptive=adaptive))
        return _annotate_slice_flags({**base, **d, "error": ""})
    except Exception as exc:  # noqa: BLE001 - capture per-clip errors cleanly
        return _annotate_slice_flags({**base, "error": repr(exc)[:300]})


def _score_one_ref_free(job: tuple) -> dict[str, Any]:
    set_name, k, sid, cand_path, adaptive = job
    base = {"set": set_name, "k": k, "id": str(sid), "cand_wav": str(cand_path)}
    try:
        yc = G._read_audio_source(Path(cand_path))
        d = tier4_guardrail(yc, adaptive=adaptive)
        return _annotate_slice_flags({**base, **d, "error": ""})
    except Exception as exc:  # noqa: BLE001 - capture per-clip errors cleanly
        return _annotate_slice_flags({**base, "error": repr(exc)[:300]})


def export_clean_ear_test_wavs(
    set_name: str,
    cand_dir: Path,
    out_dir: Path,
    sentences: list[dict] | None = None,
    ks: list[int] | tuple[int, ...] = CLEAN_EAR_TEST_KS,
) -> dict[str, Any]:
    """Export the clean 6-clip ear-test WAVs (`CLEAN_EAR_TEST_KS`) atomically."""
    cdir = Path(cand_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    sent_by_k = {int(s["k"]): s for s in sentences} if sentences else {}
    exported: list[str] = []
    missing: list[int] = []
    for k in ks:
        sent = sent_by_k.get(int(k), {"k": int(k), "id": f"{int(k):03d}"})
        src = G.find_wav_for_sentence(cdir, sent)
        if src is None:
            missing.append(int(k))
            continue
        dst = odir / f"{int(k)}_{set_name}.wav"
        G.copy_file_atomic(src, dst)
        exported.append(str(dst))
    return {"ks": [int(k) for k in ks], "exported": exported, "missing": missing}


def _fmt(val: Any, fmt: str = ".3f") -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    return f"{fv:{fmt}}" if math.isfinite(fv) else "—"


def format_eval_v2_markdown(summary: dict[str, Any]) -> str:
    """Render a compact Markdown report for Eval Suite v2."""
    ov = summary["overall"]
    t4 = summary["tier4_guardrail"]
    mode = summary["mode"]
    lines = [
        f"# Stage 3 Eval Suite v2 — `{summary['set_name']}`",
        "",
        f"Mode: `{mode}` | Adaptive F0: `{summary['config']['adaptive']}` | "
        f"2-class deadband: `{summary['config']['deadband_st']} st` | "
        f"Big-step cutoff: `{summary['config']['big_step_st']} st` | "
        f"Scored: `{ov['n_ok']}/{ov['expected_n']}`",
        "",
    ]

    if mode == "paired":
        lines.extend(
            [
                "## Slice Comparison (Locked vs Eval v2)",
                "",
                "| Slice | n | Locked `tone_bacc` | v2 3-cl `bacc` | **2-cl H/L `bacc`** | **`unit_r`** | `frame_r` | **`trans_r`** | **`big_sign`** | `cov` |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sname in ("locked_30", "asante_24", "asante_clean_18", "asante_normal_9", "strict_clean_4", "clean_ear_6"):
            sl = summary["slices"].get(sname)
            if not sl or sl.get("n_ok", 0) == 0:
                continue
            lines.append(
                f"| `{sname}` | {sl['n_ok']}/{sl['expected_n']} | "
                f"{_fmt(sl.get('locked_tone_bacc_mean'))} | "
                f"{_fmt(sl.get('v2_tone_bacc_3class_mean'))} | "
                f"**{_fmt(sl.get('tone_bacc_2class_mean'))}** | "
                f"**{_fmt(sl.get('unit_r_mean'))}** | "
                f"{_fmt(sl.get('frame_r_mean'))} | "
                f"**{_fmt(sl.get('trans_r_mean'))}** | "
                f"**{_fmt(sl.get('big_sign_acc_mean'))}** | "
                f"{_fmt(sl.get('coverage_mean'))} |"
            )
        lines.append("")

    t4m = t4["on_means"]
    lines.extend(
        [
            "## Tier-4 Reference-Free Voice & Prosody Guardrail",
            "",
            f"Run-mean pass count: **{t4m['tier4_pass_count']}/{t4m['tier4_total_checks']}** "
            f"(`all_pass={t4m['tier4_all_pass']}`) | "
            f"Clip-level mean pass: `{_fmt(t4.get('clip_mean_pass_count'), '.2f')}/6`",
            "",
            "| Axis / Metric | Mean | Target Corridor | Pass |",
            "|---|---:|---|:---:|",
            f"| `artic_rate_nuclei_s` | {_fmt(ov.get('artic_rate_nuclei_s_mean'), '.2f')} | 4.3 – 5.5 | {'PASS' if t4m['pass_artic_rate'] else 'FAIL'} |",
            f"| `rf_range_st` | {_fmt(ov.get('rf_range_st_mean'), '.2f')} | 11.0 – 15.0 | {'PASS' if t4m['pass_rf_range_st'] else 'FAIL'} |",
            f"| `rf_resid_sd` | {_fmt(ov.get('rf_resid_sd_mean'), '.2f')} | 3.2 – 4.3 | {'PASS' if t4m['pass_rf_resid_sd'] else 'FAIL'} |",
            f"| `hnr_db` | {_fmt(ov.get('hnr_db_mean'), '.2f')} | >= 13.0 dB | {'PASS' if t4m['pass_hnr_db'] else 'FAIL'} |",
            f"| `pitch_glitch_rate` | {_fmt(ov.get('pitch_glitch_rate_mean'), '.4f')} | <= 0.0040 | {'PASS' if t4m['pass_pitch_glitch_rate'] else 'FAIL'} |",
            f"| `spectral_slope_db_khz` | {_fmt(ov.get('spectral_slope_db_khz_mean'), '.2f')} | -7.5 – -5.0 | {'PASS' if t4m['pass_spectral_slope'] else 'FAIL'} |",
            f"| `active_rms_dbfs` | {_fmt(ov.get('active_rms_dbfs_mean'), '.2f')} | info (dBFS) | — |",
            "",
        ]
    )
    return "\n".join(lines)


def run_eval_v2(
    *,
    cand_dir: Path,
    out_dir: Path,
    sentences_path: Path | None = DEFAULT_SENTENCES,
    ref_dir: Path | None = None,
    real_parquet: Path | None = None,
    reference_free_only: bool = False,
    set_name: str = "eval_v2_run",
    adaptive: bool = True,
    deadband_st: float = DEFAULT_TONE_2CLASS_DEADBAND_ST,
    big_step_st: float = BIG_TRANS_THRESHOLD_ST,
    workers: int = 2,
    baseline_csv: Path | None = DEFAULT_BASELINE_CSV,
    baseline_set: str = DEFAULT_BASELINE_SET,
    export_clean_ear_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Eval Suite v2 on a candidate WAV directory and write atomic artifacts:
      - `eval_v2_per_clip.csv`
      - `eval_v2_summary.json`
      - `eval_v2_summary.md`

    In `reference_free_only=True` mode, no real reference WAVs or parquet are
    needed: matches `sentences_path` if WAVs follow Eval-30 naming, or falls
    back to screening every `*.wav` in `cand_dir` (e.g. candidate prompt clips).
    """
    cdir = Path(cand_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    sentences: list[dict] = []
    if sentences_path is not None and Path(sentences_path).exists():
        sentences = G.load_sentences(Path(sentences_path))

    missing_rows: list[dict[str, Any]] = []
    discovery_mode = "sentences"

    if reference_free_only:
        jobs: list[tuple] = []
        all_wavs = sorted(cdir.glob("*.wav"))
        matched_sents = []
        matched_paths: set[Path] = set()
        for s in sentences:
            cpath = G.find_wav_for_sentence(cdir, s)
            if cpath is not None:
                matched_sents.append((int(s["k"]), str(s["id"]), cpath))
                matched_paths.add(cpath.resolve())
        # Use Eval-30 sentence mapping only when every WAV in cand_dir maps 1-to-1
        # to a sentence (prevents silently dropping extra clips in multi-run/prompt dirs).
        use_sentences = bool(matched_sents) and len(matched_paths) == len(all_wavs)
        if use_sentences:
            for k, sid, cpath in matched_sents:
                jobs.append((set_name, k, sid, str(cpath), bool(adaptive)))
            matched_ks = {k for k, _, _ in matched_sents}
            for s in sentences:
                k = int(s["k"])
                if k not in matched_ks:
                    missing_rows.append(
                        _annotate_slice_flags(
                            {"set": set_name, "k": k, "id": str(s["id"]), "cand_wav": "", "error": "missing_candidate_wav"}
                        )
                    )
            expected_n = len(sentences)
        else:
            discovery_mode = "glob_wav"
            if not all_wavs:
                raise FileNotFoundError(f"No .wav files found in candidate directory: {cdir}")
            for w in all_wavs:
                jobs.append((set_name, None, w.stem, str(w), bool(adaptive)))
            expected_n = len(all_wavs)

        if workers > 1 and len(jobs) > 1:
            with Pool(workers) as pool:
                rows = list(pool.imap_unordered(_score_one_ref_free, jobs, chunksize=2))
        else:
            rows = [_score_one_ref_free(j) for j in jobs]
        rows.extend(missing_rows)
    else:
        if not sentences:
            raise FileNotFoundError(f"Eval sentences JSON not found: {sentences_path}")
        real_map = G.load_real_audio_map(
            sentences,
            real_parquet=Path(real_parquet) if real_parquet else None,
            real_dir=Path(ref_dir) if ref_dir else None,
        )
        jobs = []
        for s in sentences:
            k = int(s["k"])
            sid = str(s["id"])
            cpath = G.find_wav_for_sentence(cdir, s)
            if cpath is None:
                missing_rows.append(
                    _annotate_slice_flags(
                        {"set": set_name, "k": k, "id": sid, "cand_wav": "", "error": "missing_candidate_wav"}
                    )
                )
                continue
            if k not in real_map:
                missing_rows.append(
                    _annotate_slice_flags(
                        {"set": set_name, "k": k, "id": sid, "cand_wav": str(cpath), "error": "missing_real_audio"}
                    )
                )
                continue
            jobs.append(
                (set_name, k, sid, str(cpath), real_map[k], bool(adaptive), float(deadband_st), float(big_step_st))
            )
        expected_n = len(sentences)

        if workers > 1 and len(jobs) > 1:
            with Pool(workers) as pool:
                rows = list(pool.imap_unordered(_score_one_paired, jobs, chunksize=2))
        else:
            rows = [_score_one_paired(j) for j in jobs]
        rows.extend(missing_rows)

    df = pd.DataFrame(rows)
    if "k" in df.columns and df["k"].notna().any():
        df = df.sort_values("k").reset_index(drop=True)
    elif "id" in df.columns:
        df = df.sort_values("id").reset_index(drop=True)

    # Optional locked baseline paired comparison (compatible with stage3_eval_gate)
    locked_gate_summary = None
    if (
        not reference_free_only
        and baseline_csv is not None
        and Path(baseline_csv).exists()
        and "locked_tone_bacc" in df.columns
    ):
        try:
            baseline = G.load_baseline_scores(Path(baseline_csv), baseline_set=baseline_set)
            df["baseline_tone_bacc"] = df["k"].map(baseline)
            df["delta_locked_tone_bacc"] = df["locked_tone_bacc"] - df["baseline_tone_bacc"]
            cand_scores = {
                int(r["k"]): float(r["locked_tone_bacc"])
                for _, r in df.iterrows()
                if pd.notna(r.get("locked_tone_bacc")) and math.isfinite(float(r["locked_tone_bacc"]))
            }
            n_missing = len(missing_rows)
            n_err_total = int((df["error"].fillna("") != "").sum())
            locked_gate_summary = G.evaluate_gate(
                cand_scores=cand_scores,
                baseline_scores=baseline,
                expected_n=expected_n,
                n_missing=n_missing,
                n_error=max(0, n_err_total - n_missing),
                baseline_set=baseline_set,
                set_name=set_name,
            )
        except Exception:
            locked_gate_summary = None

    overall = summarize_subset(df, expected_n=expected_n)
    slices = summarize_slices(df) if discovery_mode == "sentences" else {}

    summary: dict[str, Any] = {
        "schema_version": "stage3_eval_v2.1",
        "set_name": set_name,
        "mode": "reference_free_only" if reference_free_only else "paired",
        "discovery_mode": discovery_mode,
        "cand_dir": str(cdir),
        "ref_dir": str(ref_dir) if ref_dir else None,
        "real_parquet": str(real_parquet) if real_parquet else None,
        "sentences_path": str(sentences_path) if sentences_path else None,
        "config": {
            "adaptive": bool(adaptive),
            "pitch_floor_hz": PITCH_FLOOR_HZ,
            "pitch_ceiling_hz": PITCH_CEILING_HZ,
            "adaptive_floor_mult": ADAPTIVE_FLOOR_MULT,
            "adaptive_ceil_mult": ADAPTIVE_CEIL_MULT,
            "deadband_st": float(deadband_st),
            "big_step_st": float(big_step_st),
            "tier4_targets": TIER4_TARGETS,
        },
        "clean_ear_test_ks": list(CLEAN_EAR_TEST_KS),
        "overall": overall,
        "slices": slices,
        "tier4_guardrail": {
            "targets": TIER4_TARGETS,
            "on_means": overall["tier4_on_means"],
            "clip_mean_pass_count": overall["tier4_clip_mean_pass_count"],
            "clip_all_pass_rate": overall["tier4_clip_all_pass_rate"],
            "clip_all_pass_count": overall["tier4_clip_all_pass_count"],
        },
        "locked_gate": locked_gate_summary,
        "eval_wall_secs": round(time.perf_counter() - t0, 2),
    }

    if export_clean_ear_dir is not None:
        summary["clean_ear_export"] = export_clean_ear_test_wavs(
            set_name=set_name,
            cand_dir=cdir,
            out_dir=Path(export_clean_ear_dir),
            sentences=sentences,
            ks=CLEAN_EAR_TEST_KS,
        )

    G.write_csv_atomic(out / "eval_v2_per_clip.csv", df)
    G.write_json_atomic(out / "eval_v2_summary.json", summary)
    G.write_text_atomic(out / "eval_v2_summary.md", format_eval_v2_markdown(summary))
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cand-dir", required=True, help="Directory with candidate WAV files")
    ap.add_argument("--out", required=True, help="Output directory for eval_v2_per_clip.csv & eval_v2_summary.{json,md}")
    ap.add_argument("--ref-dir", "--real-dir", dest="ref_dir", default=None,
                    help="Local directory of real reference WAVs (overrides parquet)")
    ap.add_argument("--real-parquet", default=None,
                    help="Local copy of WAXAL aka-test-00000.parquet (downloads if neither --ref-dir nor --real-parquet set)")
    ap.add_argument("--reference-free-only", action="store_true",
                    help="Compute Tier-4 voice/prosody guardrails only (no reference audio required)")
    ap.add_argument("--sentences", default=str(DEFAULT_SENTENCES),
                    help="Path to eval_sentences_30.json (default: locked 30-sentence set)")
    ap.add_argument("--set-name", default="eval_v2_run", help="Label for this candidate run")
    ap.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV),
                    help="Optional F5 v2 baseline CSV for locked-compatible Wilcoxon comparison")
    ap.add_argument("--baseline-set", default=DEFAULT_BASELINE_SET,
                    help="Baseline set in --baseline-csv (default: f5v2_ref_bible)")
    ap.add_argument("--deadband-st", type=float, default=DEFAULT_TONE_2CLASS_DEADBAND_ST,
                    help="2-class H/L residualized F0 deadband in semitones (default: 0.0; optional e.g. 0.5)")
    ap.add_argument("--big-step-st", type=float, default=BIG_TRANS_THRESHOLD_ST,
                    help="|ΔF0_gold| cutoff in semitones for big_sign_acc (default: 1.5)")
    ap.add_argument("--no-adaptive", action="store_true",
                    help="Disable 2-pass speaker-adaptive pitch bounds (keep t0 shift fix)")
    ap.add_argument("--workers", type=int, default=2, help="CPU worker processes (default: 2)")
    ap.add_argument("--export-clean-ear-dir", default=None,
                    help="Optional directory to export the 6 clean ear-test WAVs (k=100,102,106,172,182,189)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_eval_v2(
        cand_dir=Path(args.cand_dir),
        out_dir=Path(args.out),
        sentences_path=Path(args.sentences) if args.sentences else None,
        ref_dir=Path(args.ref_dir) if args.ref_dir else None,
        real_parquet=Path(args.real_parquet) if args.real_parquet else None,
        reference_free_only=bool(args.reference_free_only),
        set_name=args.set_name,
        adaptive=not bool(args.no_adaptive),
        deadband_st=float(args.deadband_st),
        big_step_st=float(args.big_step_st),
        workers=int(args.workers),
        baseline_csv=Path(args.baseline_csv) if args.baseline_csv else None,
        baseline_set=args.baseline_set,
        export_clean_ear_dir=Path(args.export_clean_ear_dir) if args.export_clean_ear_dir else None,
    )
    print("\n" + format_eval_v2_markdown(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
