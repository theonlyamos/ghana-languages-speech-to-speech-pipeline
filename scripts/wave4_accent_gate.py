#!/usr/bin/env python3
"""Stage 3 Wave 4 — Speaker- & Codec-Invariant Native-vs-Anglicized Ghanaian Accent Gate.

Implements the Wave 4 Accent Gate (`scripts/wave4_accent_gate.py`) to close the blind spot
verified across Stage 3 Wave 2/3 (where `wavlm_sv_cos` averaged 0.9704 and Griot greedy CER
was 8.05% on strongly Anglicized Twi speech):

  1. Anti-Channel Front-End (`preprocess_for_accent_gate`):
       - Mono fold + 16,000 Hz `resample_poly`
       - 4th-order zero-phase Butterworth bandpass 80–7,600 Hz (equalizes 16/24/44.1/48 kHz)
       - Leading/trailing silence trim (`top_db=35.0`)
       - Active-speech RMS normalization to `-23.0 dBFS` (`rms_db > peak_db - 25.0`, ceiling `-1 dBFS`)
       - Boolean 50 Hz active-speech frame mask (all SSL pooling excludes pause/silence frames)
  2. Dual Phonetic SSL Feature Extractor (0-VRAM reuse of `WavLMForXVector` + `AfriHuBERT`):
       - `ajesujoba/AfriHuBERT` layers 6–8 (1-indexed) -> active-frame `[mean, std]` -> 64-d L2 PCA
       - `microsoft/wavlm-base-plus-sv` inner `.wavlm` layers 7–9 -> `[mean, std]` -> 64-d L2 PCA
       - Optional Tier-B `MahmoudAshraf/mms-300m-1130-forced-aligner` layers 13–17 (`--enable-mms-aligner`)
       - Deterministic `mock` and `acoustic_only` CPU backends for zero-GPU unit tests
  3. Nuisance Attribute Projection (`P_perp`):
       - `U_spk` (`k_spk <= 16`, variance cap <= 65% of between-speaker variance): equal-weighted
         native speaker scatter eigenvectors
       - `U_codec` (`k_codec <= 4`): top right singular vectors of paired Higgs-codec roundtrip
         differences `phi(higgs_rt(x)) - phi(x)`
       - Combined orthonormal basis `U_nuis = QR([U_spk, U_codec])`, `z(x) = phi(x) - U_nuis (U_nuis^T phi(x))`
  4. Three-Axis Metric Architecture (v2):
       - Axis 1 (`native_manifold_score`, `native_mahal_z`): One-class native phonetic manifold
         (speaker-equal-weighted mean + shrinkage covariance, speaker-held-out OOF median/IQR
         standardization, ZERO TTS exposure during fitting). Logged strictly as a diagnostic in v2
         (`COMPOSITE_MANIFOLD_WEIGHT = 0.0`) because mode-seeking TTS collapses toward the native
         centroid and inverts one-class Mahalanobis distance (`mahal_z` lower than unseen real speakers).
       - Axis 2 (`accent_native_prob`, `accent_logit`, `accent_logit_z`): L2-regularized speaker-balanced
         GroupKFold logistic probe calibrated via nested speaker-held-out OOF native positive raw logit
         median/IQR z-score (`native_oof_logit_z`) on real+Higgs-RT positives vs multi-family
         Anglicized/English negatives (avoiding Twi-vs-English NLL temperature saturation at T=0.25).
       - Headline composite: `native_accent_score = 0.00 * native_manifold_score + 1.00 * accent_native_prob`.
       - Axis 3 (CPU diagnostics): `vowel_diphthong_bark`, `vowel_dispersion_bark`,
         `rhythm_npvi_v`, `rhythm_varco_ini`, `stop_aspiration_proxy_ms`, `griot_atr_eo_conf_rate`,
         plus optional `atr_open_close_f1_bark` and `diag_cluster_ssl_mahal_z`.
  5. Six-Check Anti-Shortcut Calibration ("Gate-of-the-Gate"):
       - Enforces strict speaker/text disjointness (`waxal_s4`, Higgs-RT `waxal_s4`, Eval-30, CF-40,
         and Step 3.0/3.1/3.2b/3.2c held strictly out of fit) and verifies Higgs-codec invariance
         (`|Δmedian| <= 0.05`) + Higgs-RT real vs Anglicized AUROC `>= 0.90`.

CLI subcommands:
  fit              Fit scaler/PCA/P_perp/Axis-1/Axis-2 model bundle from manifest JSONL
  calibrate        Run 6-check Gate-of-the-Gate calibration on held-out controls A1/A2/B/C/D/E
  score            Score a manifest or directory of WAVs -> CSV + JSON summary (+ Eval-30 slices)
  higgs-roundtrip  Encode->decode real WAVs through OmniVoice Higgs codec for Control B / U_codec

All heavy ML imports (`torch`, `transformers`, `parselmouth`, `sklearn`) are strictly lazy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import soundfile as sf
from scipy.optimize import minimize
from scipy.signal import butter, resample_poly, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
ACCENT_GATE_SR: int = 16000
BANDPASS_LOW_HZ: float = 80.0
BANDPASS_HIGH_HZ: float = 7600.0
BANDPASS_ORDER: int = 4
TRIM_TOP_DB: float = 35.0
ACTIVE_TOP_DB: float = 25.0
TARGET_ACTIVE_RMS_DBFS: float = -23.0
PEAK_CEILING_DBFS: float = -1.0
SSL_FRAME_HZ: float = 50.0  # 20 ms frame grid

AFRI_HUBERT_MODEL_ID: str = "ajesujoba/AfriHuBERT"
WAVLM_SV_MODEL_ID: str = "microsoft/wavlm-base-plus-sv"
MMS_ALIGNER_MODEL_ID: str = "MahmoudAshraf/mms-300m-1130-forced-aligner"

AFRI_HUBERT_LAYERS: tuple[int, ...] = (6, 7, 8)
WAVLM_LAYERS: tuple[int, ...] = (7, 8, 9)
MMS_LAYERS: tuple[int, ...] = (13, 14, 15, 16, 17)

SUPPORTED_BACKBONES: tuple[str, ...] = (
    "afrihubert+wavlm",
    "wavlm",
    "afrihubert",
    "acoustic_only",
    "mock",
)

DEFAULT_PCA_DIM_PER_BACKBONE: int = 64
DEFAULT_K_SPK: int = 16
DEFAULT_K_CODEC: int = 4
DEFAULT_MAX_SPK_VAR_RATIO: float = 0.65
DEFAULT_SHRINKAGE_ALPHA: float = 0.15
DEFAULT_EIG_FLOOR: float = 1e-4
DEFAULT_C_GRID: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

# Schema version & v2 Axis 2 native-OOF logit-z calibration parameters
ACCENT_GATE_SCHEMA_VERSION: str = "wave4_accent_gate_v2"
PROBE_OOF_SLOPE: float = 2.0
PROBE_OOF_OFFSET_Z: float = 1.45
PROBE_OOF_SIGMA_FLOOR: float = 0.25

# Headline metric & Axis 1 logistic parameters
# Note: Axis 1 (`native_manifold_score`/`native_mahal_z`) is retained strictly as a logged diagnostic
# (`COMPOSITE_MANIFOLD_WEIGHT = 0.0`) because mode-seeking TTS yields smaller Mahalanobis distance
# to the native centroid than unseen real speakers (mode-seeking TTS inversion).
MANIFOLD_SLOPE: float = 0.90
MANIFOLD_OFFSET_Z: float = 1.50
COMPOSITE_MANIFOLD_WEIGHT: float = 0.0
COMPOSITE_PROBE_WEIGHT: float = 1.0

# Provisional Wave 4 promotion threshold (calibrated empirically on Colab controls)
PROVISIONAL_PROMOTION_THRESHOLD: float = 0.75

# Six Gate-of-the-Gate calibration acceptance thresholds
CALIBRATION_THRESHOLDS: dict[str, float] = {
    "max_higgs_codec_median_shift": 0.05,
    "min_auroc_higgs_real_vs_anglicized": 0.90,
    "min_auroc_raw_real_vs_anglicized": 0.92,
    "min_auroc_real_vs_cross_arch_anglicized": 0.85,
    "min_unseen_native_median": 0.70,
    "max_anglicized_median": 0.45,
    "min_higgs_vs_anglicized_margin": 0.25,
}

# Locked Eval-30 slices (mirrored from stage3_eval_v2 for zero-dependency CPU use)
LOCKED_30_KS: tuple[int, ...] = (
    1, 11, 24, 27, 41, 45, 58, 61, 86, 96,
    100, 102, 106, 116, 124, 125, 137, 138, 153, 159,
    171, 172, 173, 177, 182, 183, 185, 189, 194, 211,
)
FANTE_KS: frozenset[int] = frozenset({11, 27, 96, 137, 138, 159})
FLAT_SPEAKER_KS: frozenset[int] = frozenset({45, 58, 124, 153, 171, 211})
ASANTE_24_KS: tuple[int, ...] = tuple(k for k in LOCKED_30_KS if k not in FANTE_KS)
ASANTE_CLEAN_18_KS: tuple[int, ...] = tuple(k for k in ASANTE_24_KS if k not in FLAT_SPEAKER_KS)
CLEAN_EAR_6_KS: tuple[int, ...] = (100, 102, 106, 172, 182, 189)
EAR_CHECK_7_KS: tuple[int, ...] = (100, 106, 172, 182, 189, 124, 11)

EVAL30_SLICES: dict[str, tuple[int, ...]] = {
    "locked_30": LOCKED_30_KS,
    "asante_24": ASANTE_24_KS,
    "asante_clean_18": ASANTE_CLEAN_18_KS,
    "clean_ear_6": CLEAN_EAR_6_KS,
    "ear_check_7": EAR_CHECK_7_KS,
}

# Strictly held-out identifiers that MUST NEVER appear in Accent Gate fitting splits
WAXAL_AMBIGUOUS_SPEAKER_ALIASES: frozenset[str] = frozenset({"4", "spk4", "speaker_4"})
WAXAL_UNAMBIGUOUS_HELD_OUT_SPEAKERS: frozenset[str] = frozenset({"waxal_s4", "waxal_twi_spk_4"})
HELD_OUT_SPEAKER_IDS: frozenset[str] = WAXAL_AMBIGUOUS_SPEAKER_ALIASES | WAXAL_UNAMBIGUOUS_HELD_OUT_SPEAKERS
HELD_OUT_REF_UTT_IDS: frozenset[str] = frozenset({"twi_898", "twi_50", "twi_968"})
HELD_OUT_SOURCE_TAGS: frozenset[str] = frozenset(
    {"step30", "step31", "step32a", "step32b", "step32c", "vrpo_s300", "vrpo_s200", "raft_s200"}
)


# ---------------------------------------------------------------------------
# Atomic I/O & JSON Helpers
# ---------------------------------------------------------------------------
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_text_atomic(path: Path | str, text: str) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def write_json_atomic(path: Path | str, payload: Any) -> Path:
    return write_text_atomic(
        path,
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )


def write_csv_atomic(path: Path | str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.append(str(k))
        fieldnames = seen
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            safe_r = {k: ("" if v is None else v) for k, v in _json_safe(dict(r)).items()}
            w.writerow(safe_r)
    os.replace(tmp, dst)
    return dst


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_records(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if p.suffix.lower() == ".jsonl":
        out: list[dict[str, Any]] = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if ln:
                out.append(dict(json.loads(ln)))
        return out
    obj = json.loads(raw)
    if isinstance(obj, list):
        return [dict(x) for x in obj]
    if isinstance(obj, dict):
        for key in ("records", "jobs", "clips", "items"):
            if isinstance(obj.get(key), list):
                return [dict(x) for x in obj[key]]
    raise ValueError(f"Unsupported manifest format in {p}")


def _parse_k_from_id(clip_id: str) -> int | None:
    m = re.search(r"(?:^|[_-])k?(\d{1,3})(?:[_-]|$)", str(clip_id))
    if not m:
        return None
    val = int(m.group(1))
    return val if val in LOCKED_30_KS else None


# ---------------------------------------------------------------------------
# 1. Anti-Channel Waveform Front-End
# ---------------------------------------------------------------------------
def _frame_rms_db(y: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(y64)
    if n == 0:
        return np.array([-120.0], dtype=np.float64)
    if n < frame_len:
        rms = float(np.sqrt(np.mean(y64 * y64)))
        return np.array([20.0 * math.log10(max(rms, 1e-6))], dtype=np.float64)
    n_frames = 1 + (n - frame_len) // hop_len
    out = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = y64[i * hop_len : i * hop_len + frame_len]
        out[i] = 20.0 * math.log10(max(float(np.sqrt(np.mean(seg * seg))), 1e-6))
    return out


def _trim_silence_rms(
    y: np.ndarray,
    sr: int,
    *,
    top_db: float = TRIM_TOP_DB,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Trim leading and trailing silence using frame RMS relative to peak frame (deterministic)."""
    if len(y) == 0:
        return y
    frame_len = max(16, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(8, int(round(sr * hop_ms / 1000.0)))
    if len(y) <= frame_len:
        return y
    rms_db = _frame_rms_db(y, frame_len, hop_len)
    peak_db = float(np.max(rms_db))
    if peak_db <= -115.0:
        return y
    active = np.flatnonzero(rms_db >= (peak_db - float(top_db)))
    if len(active) == 0:
        return y
    start = int(active[0]) * hop_len
    stop = min(len(y), int(active[-1]) * hop_len + frame_len)
    return y[start:stop]


def preprocess_for_accent_gate(
    wav: np.ndarray,
    sr: int,
    *,
    target_sr: int = ACCENT_GATE_SR,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    trim_top_db: float = TRIM_TOP_DB,
    active_top_db: float = ACTIVE_TOP_DB,
    target_rms_dbfs: float = TARGET_ACTIVE_RMS_DBFS,
    peak_ceiling_dbfs: float = PEAK_CEILING_DBFS,
) -> dict[str, Any]:
    """Identical anti-channel conditioning for every real, Higgs-RT, or TTS waveform.

    Steps:
      1. Mono fold + resample to 16,000 Hz via `scipy.signal.resample_poly`.
      2. 4th-order zero-phase Butterworth bandpass [80, 7600] Hz (`sosfiltfilt`).
      3. Trim leading/trailing silence (`top_db=35.0`).
      4. Active-speech RMS normalization to `-23.0 dBFS` (strictly over frames > peak - 25 dB)
         with soft peak ceiling at `-1.0 dBFS`.
      5. Compute boolean 50 Hz (20 ms) active-speech frame mask `active_mask_50hz`.
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    if len(arr) == 0 or sr <= 0:
        raise ValueError(f"Invalid waveform for accent gate: len={len(arr)}, sr={sr}")

    # 1. Resample to 16 kHz
    sr_in = int(sr)
    if sr_in != int(target_sr):
        g = math.gcd(sr_in, int(target_sr))
        arr = resample_poly(arr.astype(np.float64), int(target_sr) // g, sr_in // g).astype(np.float32)

    # 2. 4th-order zero-phase Butterworth bandpass [80, 7600] Hz
    nyq = 0.5 * float(target_sr)
    lo = max(10.0, min(float(low_hz), nyq * 0.45))
    hi = min(nyq * 0.98, max(float(high_hz), lo + 100.0))
    sos = butter(BANDPASS_ORDER, [lo, hi], btype="bandpass", fs=float(target_sr), output="sos")
    # sosfiltfilt needs > 3 * (2 * n_sections + 1) samples (~27 samples for 4th order bandpass)
    min_filt_len = 3 * (2 * sos.shape[0] + 1) + 4
    if len(arr) > min_filt_len:
        arr = sosfiltfilt(sos, arr.astype(np.float64)).astype(np.float32)

    # 3. Trim leading/trailing silence
    arr = _trim_silence_rms(arr, int(target_sr), top_db=trim_top_db)
    if len(arr) == 0:
        arr = np.zeros(int(0.1 * target_sr), dtype=np.float32)

    # 4. Active-speech RMS normalization to -23.0 dBFS with -1.0 dBFS ceiling
    frame_20ms = max(16, int(round(float(target_sr) / SSL_FRAME_HZ)))  # 320 samples @ 16 kHz
    rms_db_50hz = _frame_rms_db(arr, frame_20ms, frame_20ms)
    peak_frame_db = float(np.max(rms_db_50hz))
    active_mask = rms_db_50hz > (peak_frame_db - float(active_top_db))
    if not np.any(active_mask):
        active_mask = np.ones_like(active_mask, dtype=bool)

    # Compute active-sample RMS from active frames
    active_samples: list[np.ndarray] = []
    for idx, is_act in enumerate(active_mask):
        if is_act:
            s0 = idx * frame_20ms
            s1 = min(len(arr), s0 + frame_20ms)
            if s1 > s0:
                active_samples.append(arr[s0:s1])
    if active_samples:
        cat = np.concatenate(active_samples).astype(np.float64)
        cur_rms = float(np.sqrt(np.mean(cat * cat)))
    else:
        cur_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    target_lin = 10.0 ** (float(target_rms_dbfs) / 20.0)
    ceiling_lin = 10.0 ** (float(peak_ceiling_dbfs) / 20.0)
    gain = (target_lin / cur_rms) if cur_rms > 1e-6 else 1.0
    arr = (arr.astype(np.float64) * gain).astype(np.float32)

    # Soft ceiling if peak exceeds -1.0 dBFS
    peak_abs = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak_abs > ceiling_lin:
        arr = (arr * (ceiling_lin / peak_abs)).astype(np.float32)

    # Recompute exact 50 Hz active mask & final active RMS
    rms_db_final = _frame_rms_db(arr, frame_20ms, frame_20ms)
    peak_final_db = float(np.max(rms_db_final))
    active_mask_final = rms_db_final > (peak_final_db - float(active_top_db))
    if not np.any(active_mask_final):
        active_mask_final = np.ones_like(active_mask_final, dtype=bool)

    final_active_rms_db = float(
        10.0 * math.log10(max(float(np.mean(10.0 ** (rms_db_final[active_mask_final] / 10.0))), 1e-12))
    )

    return {
        "wav_16k": np.ascontiguousarray(arr, dtype=np.float32),
        "sr": int(target_sr),
        "duration_s": round(float(len(arr)) / float(target_sr), 4),
        "active_mask_50hz": active_mask_final.astype(bool),
        "active_frame_frac": round(float(np.mean(active_mask_final)), 4),
        "active_rms_dbfs": round(final_active_rms_db, 3),
        "peak_dbfs": round(20.0 * math.log10(max(float(np.max(np.abs(arr))), 1e-6)), 3),
    }


def read_and_preprocess_wav(wav_path: Path | str) -> dict[str, Any]:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    return preprocess_for_accent_gate(data, int(sr))


# ---------------------------------------------------------------------------
# 2. Active-Frame SSL Pooling & Feature Extractor (Real + Deterministic Mock)
# ---------------------------------------------------------------------------
def pool_active_frames(hidden_txd: np.ndarray, active_mask_50hz: np.ndarray) -> np.ndarray:
    """Pool `[mean, std]` strictly over active speech frames (excluding pause/silence frames)."""
    h = np.asarray(hidden_txd, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] == 0:
        raise ValueError(f"Expected 2D (T, D) hidden states, got shape {h.shape}")
    t_len = int(h.shape[0])
    mask = np.asarray(active_mask_50hz, dtype=bool).reshape(-1)
    if len(mask) != t_len:
        # Nearest-index resample mask to exact SSL frame count T
        if len(mask) == 0:
            mask = np.ones(t_len, dtype=bool)
        else:
            idx = np.clip(np.round(np.linspace(0, len(mask) - 1, t_len)).astype(int), 0, len(mask) - 1)
            mask = mask[idx]
    if not np.any(mask):
        mask = np.ones(t_len, dtype=bool)
    act = h[mask]
    mu = np.mean(act, axis=0)
    sd = np.std(act, axis=0)
    return np.concatenate([mu, sd], axis=0).astype(np.float64)


def _deterministic_mock_frame_features(wav_16k: np.ndarray, sr: int, dim: int = 32) -> np.ndarray:
    """Pure-NumPy spectral/prosodic frame descriptor (50 Hz) for deterministic CPU unit tests.

    Captures genuine acoustic content (spectral band energies, formant-like spectral centroid/
    bandwidth/rolloff, short-time autocorrelation periodicity) so different synthetic signals
    (e.g. native-like steady monophthongs vs diphthongized/aspirated/English-like signals)
    produce distinct, reproducible frame sequences without torch/transformers.
    """
    hop = max(16, int(round(float(sr) / SSL_FRAME_HZ)))
    win = hop * 2
    y = np.asarray(wav_16k, dtype=np.float64).reshape(-1)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    n_frames = max(1, 1 + (len(y) - win) // hop)
    hann = np.hanning(win)
    n_fft = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    # 16 log-spaced frequency bands between 80 Hz and 7600 Hz
    edges = np.geomspace(80.0, min(7600.0, 0.49 * sr), 17)
    band_masks = [(freqs >= edges[i]) & (freqs < edges[i + 1]) for i in range(16)]

    feats = np.zeros((n_frames, dim), dtype=np.float64)
    for i in range(n_frames):
        seg = y[i * hop : i * hop + win] * hann
        spec = np.abs(np.fft.rfft(seg, n=n_fft)) ** 2 + 1e-12
        log_bands = np.array([math.log(float(np.mean(spec[m])) if np.any(m) else 1e-12) for m in band_masks])
        tot = float(np.sum(spec))
        centroid = float(np.sum(freqs * spec) / tot) / 4000.0
        spread = math.sqrt(float(np.sum(((freqs - centroid * 4000.0) ** 2) * spec) / tot)) / 2000.0
        zcr = float(np.mean(seg[:-1] * seg[1:] < 0.0))
        low_high = float(np.sum(spec[freqs < 1000.0]) / max(float(np.sum(spec[freqs >= 2000.0])), 1e-12))
        extra = np.array([centroid, spread, zcr, math.log(low_high + 1e-6)], dtype=np.float64)
        base = np.concatenate([log_bands, extra])
        if dim <= len(base):
            feats[i] = base[:dim]
        else:
            # Delta / quadratic harmonic summaries to fill requested dim deterministically
            pad = np.zeros(dim - len(base), dtype=np.float64)
            pad[: min(len(pad), len(log_bands))] = log_bands[: min(len(pad), len(log_bands))] ** 2 * 0.05
            feats[i] = np.concatenate([base, pad])
    return feats


class AccentFeatureExtractor:
    """Dual SSL feature extractor (`AfriHuBERT` layers 6–8 + `WavLM-SV` layers 7–9) with
    0-VRAM reuse of an already-loaded `WavLMForXVector` and deterministic CPU mock support."""

    def __init__(
        self,
        *,
        backbone: str = "afrihubert+wavlm",
        device: str = "auto",
        enable_mms_aligner: bool = False,
        wavlm_model: Any | None = None,
        wavlm_fe: Any | None = None,
        afrihubert_model: Any | None = None,
        afrihubert_fe: Any | None = None,
        mock_dim: int = 32,
        custom_embed_fn: Callable[[np.ndarray, int, np.ndarray, Mapping[str, Any]], dict[str, np.ndarray]] | None = None,
    ) -> None:
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone {backbone!r}; valid={SUPPORTED_BACKBONES}")
        self.backbone = backbone
        self.enable_mms_aligner = bool(enable_mms_aligner)
        self.mock_dim = int(mock_dim)
        self._custom_embed_fn = custom_embed_fn

        if device == "auto":
            try:
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = str(device)

        self._wavlm_model = wavlm_model
        self._wavlm_fe = wavlm_fe
        self._wavlm_owned = wavlm_model is None
        self._afri_model = afrihubert_model
        self._afri_fe = afrihubert_fe
        self._afri_owned = afrihubert_model is None
        self._mms_model: Any | None = None
        self._mms_fe: Any | None = None
        self.active_streams: list[str] = self._resolve_stream_names()

    def _resolve_stream_names(self) -> list[str]:
        if self.backbone == "acoustic_only":
            return []
        if self.backbone == "mock":
            return ["mock_afri", "mock_wavlm"]
        streams: list[str] = []
        if "afrihubert" in self.backbone:
            streams.append("afrihubert")
        if "wavlm" in self.backbone:
            streams.append("wavlm")
        if self.enable_mms_aligner:
            streams.append("mms")
        return streams

    def _ensure_models_loaded(self) -> None:
        if self.backbone in ("acoustic_only", "mock") or self._custom_embed_fn is not None:
            return
        import torch
        from transformers import AutoFeatureExtractor, AutoModel, WavLMForXVector

        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
        if "afrihubert" in self.active_streams and self._afri_model is None:
            self._afri_fe = AutoFeatureExtractor.from_pretrained(AFRI_HUBERT_MODEL_ID)
            self._afri_model = AutoModel.from_pretrained(AFRI_HUBERT_MODEL_ID, torch_dtype=dtype).to(self.device).eval()
        if "wavlm" in self.active_streams and self._wavlm_model is None:
            self._wavlm_fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV_MODEL_ID)
            self._wavlm_model = (
                WavLMForXVector.from_pretrained(WAVLM_SV_MODEL_ID, torch_dtype=dtype).to(self.device).eval()
            )
        if "mms" in self.active_streams and self._mms_model is None:
            self._mms_fe = AutoFeatureExtractor.from_pretrained(MMS_ALIGNER_MODEL_ID)
            self._mms_model = AutoModel.from_pretrained(MMS_ALIGNER_MODEL_ID, torch_dtype=dtype).to(self.device).eval()

    def _extract_hf_stream(
        self,
        model: Any,
        fe: Any,
        wav_16k: np.ndarray,
        layers: Sequence[int],
        *,
        inner_attr: str | None = None,
    ) -> np.ndarray:
        import torch

        inputs = fe(wav_16k, sampling_rate=ACCENT_GATE_SR, return_tensors="pt", padding=True)
        model_dtype = next(model.parameters()).dtype
        inputs = {
            k: (v.to(device=self.device, dtype=model_dtype) if v.is_floating_point() else v.to(self.device))
            for k, v in inputs.items()
        }
        target = getattr(model, inner_attr) if (inner_attr and hasattr(model, inner_attr)) else model
        with torch.inference_mode():
            out = target(**inputs, output_hidden_states=True)
        hs = out.hidden_states
        selected = [hs[idx][0].detach().float().cpu().numpy() for idx in layers if idx < len(hs)]
        if not selected:
            selected = [hs[-1][0].detach().float().cpu().numpy()]
        return np.mean(np.stack(selected, axis=0), axis=0)

    def extract_streams(
        self,
        wav_16k: np.ndarray,
        sr: int,
        active_mask_50hz: np.ndarray,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return `{stream_name: pooled_vector}` (e.g. 1536-d `[mean, std]` per SSL stream)."""
        if self._custom_embed_fn is not None:
            return dict(self._custom_embed_fn(wav_16k, sr, active_mask_50hz, meta or {}))
        if self.backbone == "acoustic_only":
            return {}
        if self.backbone == "mock":
            frames = _deterministic_mock_frame_features(wav_16k, sr, dim=self.mock_dim)
            pooled = pool_active_frames(frames, active_mask_50hz)
            # Split cleanly into two complementary views mirroring AfriHuBERT + WavLM streams
            half = max(1, len(pooled) // 2)
            return {
                "mock_afri": pooled.copy(),
                "mock_wavlm": np.concatenate([pooled[half:], pooled[:half]]).copy(),
            }

        self._ensure_models_loaded()
        out: dict[str, np.ndarray] = {}
        if "afrihubert" in self.active_streams:
            h_afri = self._extract_hf_stream(self._afri_model, self._afri_fe, wav_16k, AFRI_HUBERT_LAYERS)
            out["afrihubert"] = pool_active_frames(h_afri, active_mask_50hz)
        if "wavlm" in self.active_streams:
            # Reuse resident WavLMForXVector inner `.wavlm` at 0 incremental VRAM
            h_wlm = self._extract_hf_stream(
                self._wavlm_model,
                self._wavlm_fe,
                wav_16k,
                WAVLM_LAYERS,
                inner_attr="wavlm",
            )
            out["wavlm"] = pool_active_frames(h_wlm, active_mask_50hz)
        if "mms" in self.active_streams:
            h_mms = self._extract_hf_stream(self._mms_model, self._mms_fe, wav_16k, MMS_LAYERS)
            out["mms"] = pool_active_frames(h_mms, active_mask_50hz)
        return out

    def close(self) -> None:
        if self._afri_owned:
            self._afri_model = None
            self._afri_fe = None
        if self._wavlm_owned:
            self._wavlm_model = None
            self._wavlm_fe = None
        self._mms_model = None
        self._mms_fe = None


# ---------------------------------------------------------------------------
# 3. Fit-Set Stream Standardization + PCA + Nuisance Attribute Projection (P_perp)
# ---------------------------------------------------------------------------
class StreamPCAEncoder:
    """Standardizes each SSL stream on the fit set, projects via SVD-PCA to `<= pca_dim`,
    L2-normalizes each stream, and concatenates them into `phi(x)`."""

    def __init__(self, pca_dim: int = DEFAULT_PCA_DIM_PER_BACKBONE) -> None:
        self.pca_dim = int(pca_dim)
        self.stream_names: list[str] = []
        self.means: dict[str, np.ndarray] = {}
        self.stds: dict[str, np.ndarray] = {}
        self.components: dict[str, np.ndarray] = {}

    def fit(self, stream_matrices: Mapping[str, np.ndarray]) -> "StreamPCAEncoder":
        self.stream_names = sorted(stream_matrices.keys())
        self.means = {}
        self.stds = {}
        self.components = {}
        for name in self.stream_names:
            x = np.asarray(stream_matrices[name], dtype=np.float64)
            if x.ndim != 2 or x.shape[0] < 2:
                raise ValueError(f"Stream {name!r} requires at least 2 samples, got shape {x.shape}")
            mu = np.mean(x, axis=0)
            sd = np.std(x, axis=0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            z = (x - mu) / sd
            # Compact SVD for deterministic PCA
            _, _, vt = np.linalg.svd(z, full_matrices=False)
            k = max(1, min(self.pca_dim, int(vt.shape[0]), int(x.shape[0]) - 1))
            comp = vt[:k].copy()
            # Deterministic sign convention (largest abs element positive)
            for row_i in range(comp.shape[0]):
                j = int(np.argmax(np.abs(comp[row_i])))
                if comp[row_i, j] < 0.0:
                    comp[row_i] = -comp[row_i]
            self.means[name] = mu
            self.stds[name] = sd
            self.components[name] = comp
        return self

    def transform_one(self, streams: Mapping[str, np.ndarray]) -> np.ndarray:
        parts: list[np.ndarray] = []
        for name in self.stream_names:
            v = np.asarray(streams[name], dtype=np.float64).reshape(-1)
            z = (v - self.means[name]) / self.stds[name]
            u = self.components[name] @ z
            norm = float(np.linalg.norm(u))
            if norm > 1e-12:
                u = u / norm
            parts.append(u)
        return np.concatenate(parts, axis=0)

    def transform_batch(self, stream_matrices: Mapping[str, np.ndarray]) -> np.ndarray:
        parts: list[np.ndarray] = []
        for name in self.stream_names:
            x = np.asarray(stream_matrices[name], dtype=np.float64)
            z = (x - self.means[name]) / self.stds[name]
            u = z @ self.components[name].T
            norms = np.linalg.norm(u, axis=1, keepdims=True)
            norms = np.where(norms < 1e-12, 1.0, norms)
            parts.append(u / norms)
        return np.concatenate(parts, axis=1)

    @property
    def output_dim(self) -> int:
        return int(sum(int(self.components[n].shape[0]) for n in self.stream_names))


def fit_nuisance_projector(
    phi_native: np.ndarray,
    speaker_ids: Sequence[str],
    *,
    paired_codec_diffs: np.ndarray | None = None,
    k_spk: int = DEFAULT_K_SPK,
    k_codec: int = DEFAULT_K_CODEC,
    max_spk_var_ratio: float = DEFAULT_MAX_SPK_VAR_RATIO,
) -> dict[str, Any]:
    """Fit Nuisance Attribute Projection basis `U_nuis` (`d x r`) removing speaker-ID and
    paired Higgs-codec subspaces strictly from native training vectors."""
    x = np.asarray(phi_native, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D phi_native, got shape {x.shape}")
    d = int(x.shape[1])

    # 1. Speaker-ID subspace U_spk (equal speaker weight)
    by_spk: dict[str, list[np.ndarray]] = {}
    for row, spk in zip(x, speaker_ids):
        by_spk.setdefault(str(spk), []).append(row)
    n_spk = len(by_spk)
    u_spk = np.zeros((d, 0), dtype=np.float64)
    spk_var_explained = 0.0
    if n_spk >= 2 and k_spk > 0:
        centroids = np.stack([np.mean(vs, axis=0) for vs in by_spk.values()], axis=0)
        grand_mean = np.mean(centroids, axis=0)
        centered = centroids - grand_mean
        sb = (centered.T @ centered) / float(n_spk)
        eigvals, eigvecs = np.linalg.eigh(sb)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        tot_var = float(np.sum(eigvals))
        max_k = min(int(k_spk), n_spk - 1, max(1, d // 4))
        chosen = 0
        cum_var = 0.0
        if tot_var > 1e-12:
            for idx in range(max_k):
                if eigvals[idx] <= 1e-10:
                    break
                next_ratio = (cum_var + float(eigvals[idx])) / tot_var
                if chosen > 0 and next_ratio > float(max_spk_var_ratio):
                    break
                cum_var += float(eigvals[idx])
                chosen += 1
            spk_var_explained = cum_var / tot_var
        if chosen > 0:
            u_spk = eigvecs[:, :chosen]

    # 2. Paired Higgs-codec artifact subspace U_codec
    u_codec = np.zeros((d, 0), dtype=np.float64)
    n_codec_pairs = 0
    if paired_codec_diffs is not None and len(paired_codec_diffs) > 0 and k_codec > 0:
        dc = np.asarray(paired_codec_diffs, dtype=np.float64)
        if dc.ndim == 2 and dc.shape[1] == d:
            n_codec_pairs = int(dc.shape[0])
            _, s_vals, vt = np.linalg.svd(dc, full_matrices=False)
            kc = min(int(k_codec), int(np.sum(s_vals > 1e-8)), max(1, d // 4))
            if kc > 0:
                u_codec = vt[:kc].T

    # 3. Combine & orthonormalize via SVD (rank-safe QR equivalent)
    cols = [m for m in (u_spk, u_codec) if m.shape[1] > 0]
    if cols:
        combined = np.concatenate(cols, axis=1)
        u_orth, s_orth, _ = np.linalg.svd(combined, full_matrices=False)
        keep = s_orth > 1e-8
        u_nuis = u_orth[:, keep]
    else:
        u_nuis = np.zeros((d, 0), dtype=np.float64)

    return {
        "u_nuis": np.ascontiguousarray(u_nuis, dtype=np.float64),
        "dim": d,
        "rank": int(u_nuis.shape[1]),
        "k_spk_used": int(u_spk.shape[1]),
        "k_codec_used": int(u_codec.shape[1]),
        "n_speakers": int(n_spk),
        "n_codec_pairs": int(n_codec_pairs),
        "spk_var_explained": round(float(spk_var_explained), 4),
    }


def apply_nuisance_projection(phi: np.ndarray, u_nuis: np.ndarray) -> np.ndarray:
    """Compute `z = P_perp phi = phi - U_nuis (U_nuis^T phi)` for 1D or 2D inputs."""
    arr = np.asarray(phi, dtype=np.float64)
    if u_nuis.size == 0 or u_nuis.shape[1] == 0:
        return arr.copy()
    if arr.ndim == 1:
        return arr - u_nuis @ (u_nuis.T @ arr)
    return arr - (arr @ u_nuis) @ u_nuis.T


# ---------------------------------------------------------------------------
# 4. Axis 1 (One-Class Native Manifold) & Axis 2 (Anti-Shortcut Probe)
# ---------------------------------------------------------------------------
def _equal_speaker_weights(group_ids: Sequence[str]) -> np.ndarray:
    counts: dict[str, int] = {}
    for g in group_ids:
        counts[str(g)] = counts.get(str(g), 0) + 1
    w = np.array([1.0 / float(counts[str(g)]) for g in group_ids], dtype=np.float64)
    s = float(np.sum(w))
    return (w / s) if s > 0 else np.full(len(group_ids), 1.0 / max(1, len(group_ids)), dtype=np.float64)


def _fit_shrinkage_precision(
    z_nat: np.ndarray,
    weights: np.ndarray,
    *,
    alpha: float = DEFAULT_SHRINKAGE_ALPHA,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Speaker-equal-weighted mean + shrinkage covariance precision matrix `Sigma^+`."""
    w = weights / max(float(np.sum(weights)), 1e-12)
    mu = np.sum(z_nat * w[:, None], axis=0)
    xc = z_nat - mu[None, :]
    cov = (xc * w[:, None]).T @ xc
    cov = 0.5 * (cov + cov.T)
    d = cov.shape[0]
    tr_avg = float(np.trace(cov)) / float(max(1, d))
    shrunk = (1.0 - float(alpha)) * cov + float(alpha) * max(tr_avg, float(eig_floor)) * np.eye(d)
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    inv_eigs = np.where(eigvals >= float(eig_floor), 1.0 / np.maximum(eigvals, float(eig_floor)), 0.0)
    precision = (eigvecs * inv_eigs[None, :]) @ eigvecs.T
    precision = 0.5 * (precision + precision.T)
    return mu, precision


def _mahalanobis_distances(z: np.ndarray, mu: np.ndarray, precision: np.ndarray) -> np.ndarray:
    diff = np.atleast_2d(z) - mu[None, :]
    quad = np.einsum("ij,jk,ik->i", diff, precision, diff)
    return np.sqrt(np.maximum(quad, 0.0))


def _make_group_folds(groups: Sequence[str], max_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = sorted(set(str(g) for g in groups))
    n_folds = min(int(max_folds), len(uniq))
    if n_folds < 2:
        n = len(groups)
        idx = np.arange(n)
        return [(idx, idx)]
    group_to_fold = {g: (i % n_folds) for i, g in enumerate(uniq)}
    fold_ids = np.array([group_to_fold[str(g)] for g in groups], dtype=int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        val_idx = np.flatnonzero(fold_ids == f)
        tr_idx = np.flatnonzero(fold_ids != f)
        if len(val_idx) > 0 and len(tr_idx) > 0:
            folds.append((tr_idx, val_idx))
    return folds


def fit_native_manifold(
    z_native: np.ndarray,
    speaker_groups: Sequence[str],
    *,
    alpha: float = DEFAULT_SHRINKAGE_ALPHA,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> dict[str, Any]:
    """Fit Axis 1 one-class native manifold strictly on real/Higgs-RT native clips.

    Computes out-of-fold speaker-held-out Mahalanobis median & IQR for robust z-scoring.
    """
    z = np.asarray(z_native, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 4:
        raise ValueError(f"Axis 1 manifold needs >= 4 native clips, got shape {z.shape}")

    weights = _equal_speaker_weights(speaker_groups)
    mu_full, prec_full = _fit_shrinkage_precision(z, weights, alpha=alpha, eig_floor=eig_floor)

    folds = _make_group_folds(speaker_groups, max_folds=5)
    oof_d = np.full(z.shape[0], np.nan, dtype=np.float64)
    for tr_idx, val_idx in folds:
        if len(tr_idx) < 3:
            continue
        w_tr = _equal_speaker_weights([speaker_groups[i] for i in tr_idx])
        mu_f, prec_f = _fit_shrinkage_precision(z[tr_idx], w_tr, alpha=alpha, eig_floor=eig_floor)
        oof_d[val_idx] = _mahalanobis_distances(z[val_idx], mu_f, prec_f)

    valid_oof = oof_d[np.isfinite(oof_d)]
    if len(valid_oof) < 4:
        valid_oof = _mahalanobis_distances(z, mu_full, prec_full)

    med_d = float(np.median(valid_oof))
    q75, q25 = np.percentile(valid_oof, [75.0, 25.0])
    iqr_sigma = max(float((q75 - q25) / 1.349), 1e-3)
    return {
        "mu_nat": mu_full,
        "precision_nat": prec_full,
        "oof_median_d": med_d,
        "oof_iqr_sigma": iqr_sigma,
        "n_native": int(z.shape[0]),
        "n_groups": int(len(set(str(g) for g in speaker_groups))),
    }


def score_native_manifold(z: np.ndarray, manifold: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    d_m = _mahalanobis_distances(z, manifold["mu_nat"], manifold["precision_nat"])
    z_score = (d_m - float(manifold["oof_median_d"])) / max(float(manifold["oof_iqr_sigma"]), 1e-3)
    # Clipped exponent prevents overflow on extreme outliers
    expo = np.clip(MANIFOLD_SLOPE * (z_score - MANIFOLD_OFFSET_Z), -40.0, 40.0)
    score = 1.0 / (1.0 + np.exp(expo))
    return score, z_score


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _fit_l2_logistic_numpy(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    c_reg: float,
) -> tuple[np.ndarray, float]:
    """Weighted L2-regularized logistic regression via SciPy L-BFGS-B (no sklearn required)."""
    n, d = x.shape
    w_norm = sample_weight / max(float(np.sum(sample_weight)), 1e-12) * float(n)
    lam = 1.0 / max(float(c_reg), 1e-6)

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        coef = params[:d]
        bias = params[d]
        logits = x @ coef + bias
        # Stable log(1 + exp(logits)) - y * logits
        loss_vec = np.logaddexp(0.0, logits) - y * logits
        data_loss = float(np.sum(w_norm * loss_vec))
        reg_loss = 0.5 * lam * float(np.dot(coef, coef))
        probs = _sigmoid(logits)
        diff = w_norm * (probs - y)
        grad_w = x.T @ diff + lam * coef
        grad_b = float(np.sum(diff))
        return data_loss + reg_loss, np.concatenate([grad_w, [grad_b]])

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    params = res.x
    return params[:d].copy(), float(params[d])


def _nll_from_logits(logits: np.ndarray, y: np.ndarray, weights: np.ndarray, temp: float) -> float:
    t = max(float(temp), 1e-3)
    scaled = logits / t
    loss = np.logaddexp(0.0, scaled) - y * scaled
    return float(np.sum(weights * loss) / max(float(np.sum(weights)), 1e-12))


def fit_discriminative_probe(
    z_all: np.ndarray,
    y_all: np.ndarray,
    groups: Sequence[str],
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
) -> dict[str, Any]:
    """Fit Axis 2 speaker-balanced GroupKFold L2 logistic probe + OOF NLL temperature scaling."""
    x = np.asarray(z_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or len(y) != x.shape[0]:
        raise ValueError("Mismatched shapes in fit_discriminative_probe")
    if not (np.any(y == 1.0) and np.any(y == 0.0)):
        raise ValueError("Axis 2 discriminative probe requires both positive (y=1) and negative (y=0) clips")

    # Class-balanced + speaker-equal sample weights
    sw = np.zeros(len(y), dtype=np.float64)
    for cls in (0.0, 1.0):
        mask = y == cls
        cls_groups = [str(groups[i]) for i in np.flatnonzero(mask)]
        sw[mask] = 0.5 * _equal_speaker_weights(cls_groups)

    # Build stratified group folds preserving both classes in train/val whenever possible
    pos_groups = sorted(set(str(groups[i]) for i in np.flatnonzero(y == 1.0)))
    neg_groups = sorted(set(str(groups[i]) for i in np.flatnonzero(y == 0.0)))
    n_folds = min(5, max(1, min(len(pos_groups), len(neg_groups))))
    g_fold: dict[str, int] = {}
    for i, g in enumerate(pos_groups):
        g_fold[g] = i % n_folds
    for i, g in enumerate(neg_groups):
        g_fold[g] = i % n_folds
    fold_ids = np.array([g_fold.get(str(g), 0) for g in groups], dtype=int)

    best_c = float(c_grid[0])
    best_oof_nll = float("inf")
    best_oof_logits = np.zeros(len(y), dtype=np.float64)

    for c_val in c_grid:
        oof_logits = np.zeros(len(y), dtype=np.float64)
        if n_folds >= 2:
            for f in range(n_folds):
                val_idx = np.flatnonzero(fold_ids == f)
                tr_idx = np.flatnonzero(fold_ids != f)
                if len(val_idx) == 0 or len(tr_idx) == 0:
                    continue
                if not (np.any(y[tr_idx] == 1.0) and np.any(y[tr_idx] == 0.0)):
                    continue
                w_f, b_f = _fit_l2_logistic_numpy(x[tr_idx], y[tr_idx], sw[tr_idx], float(c_val))
                oof_logits[val_idx] = x[val_idx] @ w_f + b_f
        else:
            w_f, b_f = _fit_l2_logistic_numpy(x, y, sw, float(c_val))
            oof_logits = x @ w_f + b_f

        nll = _nll_from_logits(oof_logits, y, sw, 1.0)
        if nll < best_oof_nll:
            best_oof_nll = nll
            best_c = float(c_val)
            best_oof_logits = oof_logits

    # Temperature scaling on OOF logits minimizing NLL (retained in metadata for diagnostics/v1 compat)
    temp_res = minimize(
        lambda t_arr: _nll_from_logits(best_oof_logits, y, sw, math.exp(float(t_arr[0]))),
        np.array([0.0], dtype=np.float64),
        method="Nelder-Mead",
    )
    temperature = float(np.clip(math.exp(float(temp_res.x[0])), 0.25, 10.0))
    cal_oof_nll = _nll_from_logits(best_oof_logits, y, sw, temperature)

    # Final refit on all training data with best C
    w_final, b_final = _fit_l2_logistic_numpy(x, y, sw, best_c)

    # v2 calibration: native speaker-held-out OOF positive raw logit median & IQR sigma
    oof_pos_logits = best_oof_logits[y == 1.0]
    oof_pos_logits = oof_pos_logits[np.isfinite(oof_pos_logits)]
    if len(oof_pos_logits) < 4:
        oof_pos_logits = x[y == 1.0] @ w_final + b_final
    oof_pos_median = float(np.median(oof_pos_logits))
    q75_p, q25_p = np.percentile(oof_pos_logits, [75.0, 25.0])
    oof_pos_iqr_sigma = max(float((q75_p - q25_p) / 1.349), PROBE_OOF_SIGMA_FLOOR)

    return {
        "weights": w_final,
        "bias": float(b_final),
        "temperature": temperature,
        "oof_pos_median": oof_pos_median,
        "oof_pos_iqr_sigma": oof_pos_iqr_sigma,
        "oof_slope": PROBE_OOF_SLOPE,
        "oof_offset_z": PROBE_OOF_OFFSET_Z,
        "calibration_mode": "native_oof_logit_z",
        "best_c": best_c,
        "oof_nll_raw": round(float(best_oof_nll), 5),
        "oof_nll_calibrated": round(float(cal_oof_nll), 5),
        "oof_auroc": round(float(compute_auroc(y, best_oof_logits)), 5),
        "n_pos": int(np.sum(y == 1.0)),
        "n_neg": int(np.sum(y == 0.0)),
    }


def score_discriminative_probe(z: np.ndarray, probe: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    z2 = np.atleast_2d(np.asarray(z, dtype=np.float64))
    raw_logits = z2 @ np.asarray(probe["weights"], dtype=np.float64) + float(probe["bias"])
    if probe.get("oof_pos_median") is not None and probe.get("oof_pos_iqr_sigma") is not None:
        oof_med = float(probe["oof_pos_median"])
        oof_sigma = max(float(probe["oof_pos_iqr_sigma"]), PROBE_OOF_SIGMA_FLOOR)
        slope = float(probe.get("oof_slope", PROBE_OOF_SLOPE))
        offset_z = float(probe.get("oof_offset_z", PROBE_OOF_OFFSET_Z))
        logit_z = (raw_logits - oof_med) / oof_sigma
        probs = _sigmoid(slope * (logit_z + offset_z))
        return probs, raw_logits
    # Legacy v1 fallback when OOF native logit-z keys are absent
    temp = max(float(probe["temperature"]), 1e-3)
    logits = raw_logits / temp
    probs = _sigmoid(logits)
    return probs, logits


# ---------------------------------------------------------------------------
# 5. Axis 3 — Interpretable Acoustic-Phonetic & ASR Diagnostic Battery (CPU)
# ---------------------------------------------------------------------------
def hz_to_bark(hz: float) -> float:
    f = max(0.0, float(hz))
    return 13.0 * math.atan(0.00076 * f) + 3.5 * math.atan((f / 7500.0) ** 2)


def _levenshtein_char_alignment(ref: str, hyp: str) -> list[tuple[str | None, str | None]]:
    """Standard dynamic-programming character alignment for asymmetric ATR confusion."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    pairs: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            pairs.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((ref[i - 1], None))
            i -= 1
        else:
            pairs.append((None, hyp[j - 1]))
            j -= 1
    pairs.reverse()
    return pairs


def compute_griot_atr_confusion(untoned_ref: str | None, hyp_griot: str | None) -> dict[str, Any]:
    """Compute asymmetric ATR flattening rate: `#(ɛ->e) + #(ɔ->o)` over `#(ɛ) + #(ɔ)` in ref."""
    if not untoned_ref or not hyp_griot:
        return {
            "griot_atr_eo_conf_rate": None,
            "griot_eps_to_e": 0,
            "griot_eps_total": 0,
            "griot_openo_to_o": 0,
            "griot_openo_total": 0,
        }
    ref_n = unicodedata.normalize("NFC", str(untoned_ref)).lower()
    hyp_n = unicodedata.normalize("NFC", str(hyp_griot)).lower()
    # Strip combining diacritics if any leaked through
    ref_n = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", ref_n) if not unicodedata.combining(c)))
    hyp_n = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", hyp_n) if not unicodedata.combining(c)))

    eps_tot = openo_tot = eps_e = openo_o = 0
    for rc, hc in _levenshtein_char_alignment(ref_n, hyp_n):
        if rc == "ɛ":
            eps_tot += 1
            if hc == "e":
                eps_e += 1
        elif rc == "ɔ":
            openo_tot += 1
            if hc == "o":
                openo_o += 1
    denom = eps_tot + openo_tot
    rate = float((eps_e + openo_o) / denom) if denom > 0 else None
    return {
        "griot_atr_eo_conf_rate": round(rate, 5) if rate is not None else None,
        "griot_eps_to_e": int(eps_e),
        "griot_eps_total": int(eps_tot),
        "griot_openo_to_o": int(openo_o),
        "griot_openo_total": int(openo_tot),
    }


def _npvi(durations_s: Sequence[float]) -> float | None:
    d = [float(x) for x in durations_s if x > 0.0]
    if len(d) < 2:
        return None
    terms = [abs(d[i] - d[i + 1]) / (0.5 * (d[i] + d[i + 1])) for i in range(len(d) - 1)]
    return float(100.0 * np.mean(terms))


def _estimate_voiced_mask_10ms(wav_16k: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Return 10 ms boolean voicing mask and median F0 (Hz) using Parselmouth if installed,
    else pure-NumPy short-time autocorrelation in [65, 400] Hz."""
    try:
        import parselmouth  # type: ignore[import-not-found]

        snd = parselmouth.Sound(wav_16k.astype(np.float64), float(sr))
        p1 = snd.to_pitch_ac(time_step=0.01, pitch_floor=65.0, pitch_ceiling=400.0)
        f1 = p1.selected_array["frequency"]
        voiced1 = f1[f1 > 0.0]
        if len(voiced1) >= 5:
            med = float(np.median(voiced1))
            p2 = snd.to_pitch_ac(
                time_step=0.01,
                pitch_floor=max(65.0, 0.55 * med),
                pitch_ceiling=min(400.0, 2.0 * med),
            )
            f2 = p2.selected_array["frequency"]
            v2 = f2 > 0.0
            med2 = float(np.median(f2[v2])) if np.any(v2) else med
            return v2.astype(bool), med2
        return (f1 > 0.0).astype(bool), float(np.median(voiced1)) if len(voiced1) else 150.0
    except Exception:
        pass

    hop = max(16, int(round(sr * 0.010)))
    win = max(64, int(round(sr * 0.030)))
    min_lag = max(1, int(math.floor(sr / 400.0)))
    max_lag = min(win - 2, int(math.ceil(sr / 65.0)))
    if len(wav_16k) < win or max_lag <= min_lag:
        return np.zeros(max(1, len(wav_16k) // hop), dtype=bool), 150.0
    n_frames = 1 + (len(wav_16k) - win) // hop
    voiced = np.zeros(n_frames, dtype=bool)
    f0s: list[float] = []
    rms_all = float(np.sqrt(np.mean(wav_16k.astype(np.float64) ** 2)))
    thr = max(1e-4, 0.15 * rms_all)
    for i in range(n_frames):
        seg = wav_16k[i * hop : i * hop + win].astype(np.float64)
        seg = seg - float(np.mean(seg))
        e0 = float(np.dot(seg, seg))
        if math.sqrt(e0 / win) < thr or e0 <= 1e-12:
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        sl = ac[min_lag : max_lag + 1]
        best_idx = int(np.argmax(sl))
        if float(sl[best_idx]) / e0 >= 0.35:
            voiced[i] = True
            f0s.append(float(sr) / float(min_lag + best_idx))
    med_f0 = float(np.median(f0s)) if f0s else 150.0
    return voiced, med_f0


def compute_acoustic_diagnostics(
    wav_16k: np.ndarray,
    sr: int = ACCENT_GATE_SR,
    *,
    untoned_text: str | None = None,
    hyp_griot: str | None = None,
) -> dict[str, Any]:
    """Axis 3 interpretable CPU acoustic-phonetic & ASR diagnostics."""
    y = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    voiced_10ms, med_f0 = _estimate_voiced_mask_10ms(y, sr)

    # 1. Voiced segment runs (>= 30 ms -> >= 3 frames) for rhythm_npvi_v & nuclei centers
    voiced_runs: list[tuple[int, int]] = []
    i = 0
    n_fr = len(voiced_10ms)
    while i < n_fr:
        if voiced_10ms[i]:
            j = i
            while j < n_fr and voiced_10ms[j]:
                j += 1
            if (j - i) >= 3:
                voiced_runs.append((i, j))
            i = j
        else:
            i += 1

    # Exclude gaps > 350 ms (35 frames) from consecutive nPVI pairs
    npvi_terms: list[float] = []
    inis: list[float] = []
    for idx in range(len(voiced_runs) - 1):
        s0, e0 = voiced_runs[idx]
        s1, e1 = voiced_runs[idx + 1]
        gap_s = (s1 - e0) * 0.010
        if gap_s <= 0.350:
            d0 = (e0 - s0) * 0.010
            d1 = (e1 - s1) * 0.010
            npvi_terms.append(abs(d0 - d1) / (0.5 * (d0 + d1)))
            c0 = 0.5 * (s0 + e0) * 0.010
            c1 = 0.5 * (s1 + e1) * 0.010
            inis.append(c1 - c0)

    rhythm_npvi_v = round(float(100.0 * np.mean(npvi_terms)), 3) if npvi_terms else None
    rhythm_varco_ini = (
        round(float(100.0 * np.std(inis) / max(float(np.mean(inis)), 1e-6)), 3) if len(inis) >= 2 else None
    )

    # 2. Pre-voicing stop aspiration proxy (unvoiced frames with 2–7 kHz > 0.2–1 kHz right before voiced onset)
    hop_10 = max(16, int(round(sr * 0.010)))
    win_20 = hop_10 * 2
    n_fft = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    hi_band = (freqs >= 2000.0) & (freqs <= 7000.0)
    lo_band = (freqs >= 200.0) & (freqs <= 1000.0)
    hann = np.hanning(win_20)
    asp_durations_ms: list[float] = []
    for s0, _e0 in voiced_runs:
        if s0 == 0:
            continue
        cnt = 0
        for back in range(1, min(13, s0 + 1)):  # up to 120 ms before vowel onset
            fr = s0 - back
            if voiced_10ms[fr]:
                break
            p0 = fr * hop_10
            p1 = p0 + win_20
            if p1 > len(y):
                break
            seg = y[p0:p1].astype(np.float64) * hann
            rms_seg = float(np.sqrt(np.mean(seg * seg)))
            if rms_seg < 1e-3:
                break
            spec = np.abs(np.fft.rfft(seg, n=n_fft)) ** 2
            e_hi = float(np.sum(spec[hi_band]))
            e_lo = float(np.sum(spec[lo_band]))
            if e_hi > e_lo:
                cnt += 1
            else:
                break
        if cnt > 0:
            asp_durations_ms.append(cnt * 10.0)
    stop_aspiration_proxy_ms = round(float(np.median(asp_durations_ms)), 2) if asp_durations_ms else 0.0

    # 3. Vowel diphthongization & dispersion in Bark (Praat Burg formants if available, else LPC/spectral proxy)
    vowel_diphthong_bark: float | None = None
    vowel_dispersion_bark: float | None = None
    try:
        import parselmouth  # type: ignore[import-not-found]

        snd = parselmouth.Sound(y.astype(np.float64), float(sr))
        max_formant = 5500.0 if med_f0 >= 165.0 else 5000.0
        formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant)
        drifts: list[float] = []
        centers: list[tuple[float, float]] = []
        for s0, e0 in voiced_runs:
            dur_s = (e0 - s0) * 0.010
            if dur_s < 0.045:
                continue
            t_start = (s0 * 0.010) + 0.20 * dur_s
            t_end = (s0 * 0.010) + 0.80 * dur_s
            t_mid = 0.5 * (t_start + t_end)
            f1_a = formant.get_value_at_time(1, t_start)
            f2_a = formant.get_value_at_time(2, t_start)
            f1_b = formant.get_value_at_time(1, t_end)
            f2_b = formant.get_value_at_time(2, t_end)
            f1_m = formant.get_value_at_time(1, t_mid)
            f2_m = formant.get_value_at_time(2, t_mid)
            if all(v is not None and math.isfinite(v) and v > 50.0 for v in (f1_a, f2_a, f1_b, f2_b)):
                drift = abs(hz_to_bark(f1_b) - hz_to_bark(f1_a)) + abs(hz_to_bark(f2_b) - hz_to_bark(f2_a))
                drifts.append(drift)
            if all(v is not None and math.isfinite(v) and v > 50.0 for v in (f1_m, f2_m)):
                centers.append((hz_to_bark(f1_m), hz_to_bark(f2_m)))
        if drifts:
            vowel_diphthong_bark = round(float(np.median(drifts)), 4)
        if len(centers) >= 2:
            arr_c = np.array(centers, dtype=np.float64)
            med_c = np.median(arr_c, axis=0)
            vowel_dispersion_bark = round(float(np.mean(np.linalg.norm(arr_c - med_c[None, :], axis=1))), 4)
    except Exception:
        # Pure-NumPy Bark-band spectral-peak proxy for CPU environments without parselmouth
        f1_mask = (freqs >= 220.0) & (freqs <= 950.0)
        f2_mask = (freqs >= 950.0) & (freqs <= 2800.0)

        def _peak_bark(sample_idx: int) -> tuple[float, float] | None:
            p0 = max(0, sample_idx - win_20 // 2)
            p1 = p0 + win_20
            if p1 > len(y):
                return None
            spec = np.abs(np.fft.rfft(y[p0:p1].astype(np.float64) * hann, n=n_fft)) ** 2
            f1_hz = float(freqs[f1_mask][int(np.argmax(spec[f1_mask]))])
            f2_hz = float(freqs[f2_mask][int(np.argmax(spec[f2_mask]))])
            return hz_to_bark(f1_hz), hz_to_bark(f2_hz)

        drifts_np: list[float] = []
        centers_np: list[tuple[float, float]] = []
        for s0, e0 in voiced_runs:
            if (e0 - s0) < 4:
                continue
            ia = int(round((s0 + 0.2 * (e0 - s0)) * hop_10))
            im = int(round((s0 + 0.5 * (e0 - s0)) * hop_10))
            ib = int(round((s0 + 0.8 * (e0 - s0)) * hop_10))
            pa, pm, pb = _peak_bark(ia), _peak_bark(im), _peak_bark(ib)
            if pa and pb:
                drifts_np.append(abs(pb[0] - pa[0]) + abs(pb[1] - pa[1]))
            if pm:
                centers_np.append(pm)
        if drifts_np:
            vowel_diphthong_bark = round(float(np.median(drifts_np)), 4)
        if len(centers_np) >= 2:
            arr_c = np.array(centers_np, dtype=np.float64)
            med_c = np.median(arr_c, axis=0)
            vowel_dispersion_bark = round(float(np.mean(np.linalg.norm(arr_c - med_c[None, :], axis=1))), 4)

    atr_diag = compute_griot_atr_confusion(untoned_text, hyp_griot)
    return {
        "vowel_diphthong_bark": vowel_diphthong_bark,
        "vowel_dispersion_bark": vowel_dispersion_bark,
        "atr_open_close_f1_bark": None,
        "rhythm_npvi_v": rhythm_npvi_v,
        "rhythm_varco_ini": rhythm_varco_ini,
        "stop_aspiration_proxy_ms": stop_aspiration_proxy_ms,
        "diag_cluster_ssl_mahal_z": None,
        "voiced_runs_count": int(len(voiced_runs)),
        "median_f0_hz": round(float(med_f0), 2),
        **atr_diag,
    }


# ---------------------------------------------------------------------------
# 6. Full AccentGateModel Bundle (Fit, Score, Save, Load)
# ---------------------------------------------------------------------------
class AccentGateModel:
    """Frozen Wave 4 Accent Gate combining StreamPCA + P_perp + Axis 1 + Axis 2."""

    def __init__(
        self,
        *,
        backbone: str,
        pca_encoder: StreamPCAEncoder,
        nuisance: dict[str, Any],
        manifold: dict[str, Any],
        probe: dict[str, Any],
        fit_meta: dict[str, Any] | None = None,
    ) -> None:
        self.backbone = str(backbone)
        self.pca_encoder = pca_encoder
        self.nuisance = nuisance
        self.manifold = manifold
        self.probe = probe
        self.fit_meta = dict(fit_meta or {})

    @classmethod
    def fit_from_streams(
        cls,
        *,
        backbone: str,
        stream_records: Sequence[Mapping[str, Any]],
        paired_codec_stream_records: Sequence[
            tuple[Mapping[str, np.ndarray], Mapping[str, np.ndarray]]
            | tuple[Mapping[str, np.ndarray], Mapping[str, np.ndarray], str | None]
        ] = (),
        pca_dim: int = DEFAULT_PCA_DIM_PER_BACKBONE,
        k_spk: int = DEFAULT_K_SPK,
        k_codec: int = DEFAULT_K_CODEC,
        max_spk_var_ratio: float = DEFAULT_MAX_SPK_VAR_RATIO,
        shrinkage_alpha: float = DEFAULT_SHRINKAGE_ALPHA,
        c_grid: Sequence[float] = DEFAULT_C_GRID,
        fit_meta: dict[str, Any] | None = None,
    ) -> "AccentGateModel":
        """Fit full Accent Gate from pre-extracted stream vectors.

        Each item in `stream_records` must provide:
          - `streams`: dict[str, np.ndarray]
          - `label`: 1 (native real or native Higgs-RT) or 0 (non-native / Anglicized)
          - `speaker_id`: str
          - `corpus`: str (optional; combined with speaker_id into group key)
          - `is_tts`: bool (optional; Axis 1 strictly asserts `is_tts` is False for positives!)
        """
        if not stream_records:
            raise ValueError("Cannot fit AccentGateModel on empty stream_records")

        # Verify no TTS output sneaks into Axis 1 positives
        pos_indices: list[int] = []
        neg_indices: list[int] = []
        for idx, rec in enumerate(stream_records):
            lbl = int(rec["label"])
            if lbl == 1:
                if bool(rec.get("is_tts", False)):
                    raise ValueError(
                        f"Anti-overfit violation: Axis 1 positive record {rec.get('id')!r} has is_tts=True"
                    )
                pos_indices.append(idx)
            elif lbl == 0:
                neg_indices.append(idx)
            else:
                raise ValueError(f"Expected binary label 0/1, got {lbl!r}")

        if len(pos_indices) < 4 or len(neg_indices) < 4:
            raise ValueError(
                f"Need >= 4 positive and >= 4 negative records to fit AccentGateModel "
                f"(got pos={len(pos_indices)}, neg={len(neg_indices)})"
            )

        stream_names = sorted(stream_records[0]["streams"].keys())
        all_mats = {
            name: np.stack([np.asarray(r["streams"][name], dtype=np.float64) for r in stream_records], axis=0)
            for name in stream_names
        }
        y_all = np.array([int(r["label"]) for r in stream_records], dtype=np.float64)
        groups_all = [f"{r.get('corpus', 'unknown')}::{r.get('speaker_id', 'spk')}" for r in stream_records]
        spk_nat = [groups_all[i] for i in pos_indices]

        norm_codec_pairs: list[tuple[Mapping[str, np.ndarray], Mapping[str, np.ndarray], str | None]] = []
        for item in paired_codec_stream_records:
            if len(item) == 2:
                raw_s, rt_s = item
                norm_codec_pairs.append((raw_s, rt_s, None))
            elif len(item) == 3:
                raw_s, rt_s, gkey = item
                norm_codec_pairs.append((raw_s, rt_s, str(gkey) if gkey is not None else None))
            else:
                raise ValueError(
                    "paired_codec_stream_records entries must be 2-tuples (raw_s, rt_s) "
                    f"or 3-tuples (raw_s, rt_s, group_key), got len={len(item)}"
                )

        def _subset_mats(indices: Sequence[int]) -> dict[str, np.ndarray]:
            idx_arr = np.asarray(indices, dtype=int)
            return {name: all_mats[name][idx_arr] for name in stream_names}

        def _fit_transform_projection(
            tr_indices: Sequence[int],
            tr_pos_indices: Sequence[int],
            val_indices: Sequence[int],
        ) -> tuple[np.ndarray, np.ndarray, StreamPCAEncoder, dict[str, Any]]:
            tr_mats = _subset_mats(tr_indices)
            pca_local = StreamPCAEncoder(pca_dim=pca_dim).fit(tr_mats)
            phi_tr = pca_local.transform_batch(tr_mats)
            phi_val = pca_local.transform_batch(_subset_mats(val_indices))

            pos_pos_in_tr = {int(orig_i): pos_i for pos_i, orig_i in enumerate(tr_indices)}
            tr_pos_local = [pos_pos_in_tr[int(i)] for i in tr_pos_indices if int(i) in pos_pos_in_tr]
            phi_tr_nat = phi_tr[tr_pos_local]
            spk_tr_nat = [groups_all[int(i)] for i in tr_pos_indices if int(i) in pos_pos_in_tr]
            train_groups = {groups_all[int(i)] for i in tr_indices}

            codec_diffs_local: np.ndarray | None = None
            if norm_codec_pairs:
                matched_pairs = [
                    (raw_s, rt_s)
                    for raw_s, rt_s, gkey in norm_codec_pairs
                    if gkey is None or gkey in train_groups
                ]
                selected_pairs = (
                    matched_pairs
                    if matched_pairs
                    else [(raw_s, rt_s) for raw_s, rt_s, _ in norm_codec_pairs]
                )
                diffs_local = [
                    pca_local.transform_one(rt_s) - pca_local.transform_one(raw_s)
                    for raw_s, rt_s in selected_pairs
                ]
                codec_diffs_local = np.stack(diffs_local, axis=0)

            nuis_local = fit_nuisance_projector(
                phi_tr_nat,
                spk_tr_nat,
                paired_codec_diffs=codec_diffs_local,
                k_spk=k_spk,
                k_codec=k_codec,
                max_spk_var_ratio=max_spk_var_ratio,
            )
            z_tr = apply_nuisance_projection(phi_tr, nuis_local["u_nuis"])
            z_val = apply_nuisance_projection(phi_val, nuis_local["u_nuis"])
            return z_tr, z_val, pca_local, nuis_local

        # 1. Final full-training PCA + P_perp projection (fitted on ALL training speakers)
        all_idx = list(range(len(stream_records)))
        z_all, _, pca, nuisance = _fit_transform_projection(all_idx, pos_indices, all_idx)
        z_nat = z_all[pos_indices]

        # 2. Axis 1 (Native Manifold): fit StreamPCA + P_perp strictly inside each GroupKFold fold
        #    for leak-free OOF oof_median_d / oof_iqr_sigma, then refit precision on all training speakers.
        pos_weights_full = _equal_speaker_weights(spk_nat)
        mu_full, prec_full = _fit_shrinkage_precision(z_nat, pos_weights_full, alpha=shrinkage_alpha)
        pos_folds = _make_group_folds(spk_nat, max_folds=5)
        oof_d = np.full(len(pos_indices), np.nan, dtype=np.float64)
        for tr_p, val_p in pos_folds:
            if len(tr_p) < 3 or len(val_p) == 0:
                continue
            val_spks = {spk_nat[int(j)] for j in val_p}
            fold_tr_all = [i for i in all_idx if groups_all[i] not in val_spks]
            fold_tr_pos = [pos_indices[int(j)] for j in tr_p]
            fold_val_pos = [pos_indices[int(j)] for j in val_p]
            w_tr = _equal_speaker_weights([spk_nat[int(j)] for j in tr_p])
            try:
                if len(fold_tr_all) < 4 or len(fold_tr_pos) < 3:
                    raise ValueError("tiny fold")
                z_tr_f, z_val_f, _, _ = _fit_transform_projection(fold_tr_all, fold_tr_pos, fold_val_pos)
                tr_pos_lookup = {int(orig_i): pos_i for pos_i, orig_i in enumerate(fold_tr_all)}
                z_tr_pos_f = z_tr_f[[tr_pos_lookup[int(i)] for i in fold_tr_pos]]
                mu_f, prec_f = _fit_shrinkage_precision(z_tr_pos_f, w_tr, alpha=shrinkage_alpha)
                oof_d[val_p] = _mahalanobis_distances(z_val_f, mu_f, prec_f)
            except Exception:
                # Safe fallback on tiny folds
                mu_f, prec_f = _fit_shrinkage_precision(z_nat[tr_p], w_tr, alpha=shrinkage_alpha)
                oof_d[val_p] = _mahalanobis_distances(z_nat[val_p], mu_f, prec_f)

        valid_oof = oof_d[np.isfinite(oof_d)]
        if len(valid_oof) < 4:
            valid_oof = _mahalanobis_distances(z_nat, mu_full, prec_full)
        med_d = float(np.median(valid_oof))
        q75, q25 = np.percentile(valid_oof, [75.0, 25.0])
        iqr_sigma = max(float((q75 - q25) / 1.349), 1e-3)
        manifold = {
            "mu_nat": mu_full,
            "precision_nat": prec_full,
            "oof_median_d": med_d,
            "oof_iqr_sigma": iqr_sigma,
            "n_native": int(z_nat.shape[0]),
            "n_groups": int(len(set(spk_nat))),
            "nested_oof_projection": True,
        }

        # 3. Axis 2 (Discriminative Probe): fit StreamPCA + P_perp strictly inside each stratified
        #    GroupKFold fold for leak-free OOF C selection & temperature calibration, then refit on all.
        sw = np.zeros(len(y_all), dtype=np.float64)
        for cls_v in (0.0, 1.0):
            mask = y_all == cls_v
            cls_groups = [groups_all[int(i)] for i in np.flatnonzero(mask)]
            sw[mask] = 0.5 * _equal_speaker_weights(cls_groups)

        pos_groups = sorted(set(groups_all[int(i)] for i in np.flatnonzero(y_all == 1.0)))
        neg_groups = sorted(set(groups_all[int(i)] for i in np.flatnonzero(y_all == 0.0)))
        n_folds = min(5, max(1, min(len(pos_groups), len(neg_groups))))
        g_fold: dict[str, int] = {}
        for i, g in enumerate(pos_groups):
            g_fold[g] = i % n_folds
        for i, g in enumerate(neg_groups):
            g_fold[g] = i % n_folds
        fold_ids = np.array([g_fold.get(g, 0) for g in groups_all], dtype=int)

        fold_projections: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if n_folds >= 2:
            for f in range(n_folds):
                val_idx = np.flatnonzero(fold_ids == f)
                tr_idx = np.flatnonzero(fold_ids != f)
                if len(val_idx) == 0 or len(tr_idx) == 0:
                    continue
                if not (np.any(y_all[tr_idx] == 1.0) and np.any(y_all[tr_idx] == 0.0)):
                    continue
                tr_pos_f = [int(i) for i in tr_idx if y_all[int(i)] == 1.0]
                try:
                    if len(tr_idx) < 4 or len(tr_pos_f) < 2:
                        raise ValueError("tiny fold")
                    z_tr_f, z_val_f, _, _ = _fit_transform_projection(
                        [int(i) for i in tr_idx],
                        tr_pos_f,
                        [int(i) for i in val_idx],
                    )
                except Exception:
                    z_tr_f, z_val_f = z_all[tr_idx], z_all[val_idx]
                fold_projections.append((tr_idx, val_idx, z_tr_f, z_val_f))

        best_c = float(c_grid[0])
        best_oof_nll = float("inf")
        best_oof_logits = np.zeros(len(y_all), dtype=np.float64)
        for c_val in c_grid:
            oof_logits = np.zeros(len(y_all), dtype=np.float64)
            if fold_projections:
                for tr_idx, val_idx, z_tr_f, z_val_f in fold_projections:
                    w_f, b_f = _fit_l2_logistic_numpy(z_tr_f, y_all[tr_idx], sw[tr_idx], float(c_val))
                    oof_logits[val_idx] = z_val_f @ w_f + b_f
            else:
                w_f, b_f = _fit_l2_logistic_numpy(z_all, y_all, sw, float(c_val))
                oof_logits = z_all @ w_f + b_f

            nll = _nll_from_logits(oof_logits, y_all, sw, 1.0)
            if nll < best_oof_nll:
                best_oof_nll = nll
                best_c = float(c_val)
                best_oof_logits = oof_logits

        temp_res = minimize(
            lambda t_arr: _nll_from_logits(best_oof_logits, y_all, sw, math.exp(float(t_arr[0]))),
            np.array([0.0], dtype=np.float64),
            method="Nelder-Mead",
        )
        temperature = float(np.clip(math.exp(float(temp_res.x[0])), 0.25, 10.0))
        cal_oof_nll = _nll_from_logits(best_oof_logits, y_all, sw, temperature)
        w_final, b_final = _fit_l2_logistic_numpy(z_all, y_all, sw, best_c)

        # v2 calibration: nested speaker-held-out OOF positive raw logit median & IQR sigma
        oof_pos_logits = best_oof_logits[y_all == 1.0]
        oof_pos_logits = oof_pos_logits[np.isfinite(oof_pos_logits)]
        if len(oof_pos_logits) < 4:
            oof_pos_logits = z_all[y_all == 1.0] @ w_final + b_final
        oof_pos_median = float(np.median(oof_pos_logits))
        q75_p, q25_p = np.percentile(oof_pos_logits, [75.0, 25.0])
        oof_pos_iqr_sigma = max(float((q75_p - q25_p) / 1.349), PROBE_OOF_SIGMA_FLOOR)

        probe = {
            "weights": w_final,
            "bias": float(b_final),
            "temperature": temperature,
            "oof_pos_median": oof_pos_median,
            "oof_pos_iqr_sigma": oof_pos_iqr_sigma,
            "oof_slope": PROBE_OOF_SLOPE,
            "oof_offset_z": PROBE_OOF_OFFSET_Z,
            "calibration_mode": "native_oof_logit_z",
            "best_c": best_c,
            "oof_nll_raw": round(float(best_oof_nll), 5),
            "oof_nll_calibrated": round(float(cal_oof_nll), 5),
            "oof_auroc": round(float(compute_auroc(y_all, best_oof_logits)), 5),
            "n_pos": int(np.sum(y_all == 1.0)),
            "n_neg": int(np.sum(y_all == 0.0)),
            "nested_oof_projection": True,
        }

        return cls(
            backbone=backbone,
            pca_encoder=pca,
            nuisance=nuisance,
            manifold=manifold,
            probe=probe,
            fit_meta=fit_meta,
        )

    def score_streams(self, streams: Mapping[str, np.ndarray]) -> dict[str, float | None]:
        phi = self.pca_encoder.transform_one(streams)
        z = apply_nuisance_projection(phi, self.nuisance["u_nuis"])
        m_score, m_z = score_native_manifold(z, self.manifold)
        p_prob, p_logit = score_discriminative_probe(z, self.probe)
        ms = float(m_score[0])
        mz = float(m_z[0])
        pp = float(p_prob[0])
        pl = float(p_logit[0])
        if self.probe.get("oof_pos_median") is not None and self.probe.get("oof_pos_iqr_sigma") is not None:
            oof_sigma = max(float(self.probe["oof_pos_iqr_sigma"]), PROBE_OOF_SIGMA_FLOOR)
            pl_z: float | None = round(float((pl - float(self.probe["oof_pos_median"])) / oof_sigma), 4)
        else:
            pl_z = None
        composite = COMPOSITE_MANIFOLD_WEIGHT * ms + COMPOSITE_PROBE_WEIGHT * pp
        return {
            "native_accent_score": round(float(composite), 5),
            "native_manifold_score": round(ms, 5),
            "native_mahal_z": round(mz, 4),
            "accent_native_prob": round(pp, 5),
            "accent_logit": round(pl, 4),
            "accent_logit_z": pl_z,
        }

    def score_wav(
        self,
        wav_path: Path | str,
        extractor: AccentFeatureExtractor,
        *,
        untoned_text: str | None = None,
        hyp_griot: str | None = None,
        clip_meta: Mapping[str, Any] | None = None,
        griot_lookup: Mapping[str, Mapping[Any, Mapping[str, str]]] | None = None,
    ) -> dict[str, Any]:
        eff_untoned = untoned_text
        eff_hyp = hyp_griot
        if griot_lookup is not None and (not eff_hyp or not eff_untoned):
            meta_rec: dict[str, Any] = dict(clip_meta) if clip_meta else {}
            if eff_untoned:
                meta_rec.setdefault("untoned_text", eff_untoned)
            if eff_hyp:
                meta_rec.setdefault("hyp_griot", eff_hyp)
            res_u, res_h, _ = resolve_griot_transcript(
                meta_rec,
                griot_lookup,
                wav_path=wav_path,
            )
            if not eff_untoned:
                eff_untoned = res_u
            if not eff_hyp:
                eff_hyp = res_h
        prep = read_and_preprocess_wav(wav_path)
        diag = compute_acoustic_diagnostics(
            prep["wav_16k"],
            prep["sr"],
            untoned_text=eff_untoned,
            hyp_griot=eff_hyp,
        )
        scores: dict[str, Any] = {
            "native_accent_score": None,
            "native_manifold_score": None,
            "native_mahal_z": None,
            "accent_native_prob": None,
            "accent_logit": None,
            "accent_logit_z": None,
        }
        if extractor.backbone != "acoustic_only":
            streams = extractor.extract_streams(prep["wav_16k"], prep["sr"], prep["active_mask_50hz"], clip_meta)
            scores = self.score_streams(streams)
        return {
            **scores,
            "duration_s": prep["duration_s"],
            "active_frame_frac": prep["active_frame_frac"],
            "active_rms_dbfs": prep["active_rms_dbfs"],
            **diag,
        }

    def save(self, out_dir: Path | str) -> dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        npz_path = out_p / "accent_gate_model.npz"
        arrays: dict[str, np.ndarray] = {
            "u_nuis": self.nuisance["u_nuis"],
            "mu_nat": self.manifold["mu_nat"],
            "precision_nat": self.manifold["precision_nat"],
            "probe_weights": self.probe["weights"],
        }
        for name in self.pca_encoder.stream_names:
            arrays[f"pca_mean__{name}"] = self.pca_encoder.means[name]
            arrays[f"pca_std__{name}"] = self.pca_encoder.stds[name]
            arrays[f"pca_comp__{name}"] = self.pca_encoder.components[name]

        tmp_npz = out_p / f"accent_gate_model.tmp.{os.getpid()}.npz"
        np.savez(str(tmp_npz), **arrays)
        os.replace(tmp_npz, npz_path)
        npz_sha = sha256_file(npz_path)

        meta = {
            "schema_version": ACCENT_GATE_SCHEMA_VERSION,
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backbone": self.backbone,
            "stream_names": list(self.pca_encoder.stream_names),
            "pca_dim": int(self.pca_encoder.pca_dim),
            "output_dim": int(self.pca_encoder.output_dim),
            "nuisance": {k: v for k, v in self.nuisance.items() if k != "u_nuis"},
            "manifold": {k: v for k, v in self.manifold.items() if k not in ("mu_nat", "precision_nat")},
            "probe": {k: v for k, v in self.probe.items() if k != "weights"},
            "composite_weights": {
                "native_manifold_score": COMPOSITE_MANIFOLD_WEIGHT,
                "accent_native_prob": COMPOSITE_PROBE_WEIGHT,
            },
            "provisional_promotion_threshold": PROVISIONAL_PROMOTION_THRESHOLD,
            "model_npz_sha256": npz_sha,
            "fit_meta": self.fit_meta,
        }
        meta_path = write_json_atomic(out_p / "accent_gate_meta.json", meta)
        return {"npz_path": str(npz_path), "meta_path": str(meta_path), "sha256": npz_sha}

    @classmethod
    def load(cls, model_dir: Path | str, *, verify_sha256: bool = True) -> "AccentGateModel":
        d = Path(model_dir)
        meta = json.loads((d / "accent_gate_meta.json").read_text(encoding="utf-8"))
        npz_path = d / "accent_gate_model.npz"
        if verify_sha256 and meta.get("model_npz_sha256"):
            actual = sha256_file(npz_path)
            if actual != meta["model_npz_sha256"]:
                raise ValueError(
                    f"AccentGateModel SHA-256 mismatch: {actual} != {meta['model_npz_sha256']}"
                )
        data = np.load(str(npz_path), allow_pickle=False)
        pca = StreamPCAEncoder(pca_dim=int(meta["pca_dim"]))
        pca.stream_names = list(meta["stream_names"])
        for name in pca.stream_names:
            pca.means[name] = np.asarray(data[f"pca_mean__{name}"], dtype=np.float64)
            pca.stds[name] = np.asarray(data[f"pca_std__{name}"], dtype=np.float64)
            pca.components[name] = np.asarray(data[f"pca_comp__{name}"], dtype=np.float64)

        nuisance = dict(meta["nuisance"])
        nuisance["u_nuis"] = np.asarray(data["u_nuis"], dtype=np.float64)
        manifold = dict(meta["manifold"])
        manifold["mu_nat"] = np.asarray(data["mu_nat"], dtype=np.float64)
        manifold["precision_nat"] = np.asarray(data["precision_nat"], dtype=np.float64)
        probe = dict(meta["probe"])
        probe["weights"] = np.asarray(data["probe_weights"], dtype=np.float64)

        return cls(
            backbone=str(meta["backbone"]),
            pca_encoder=pca,
            nuisance=nuisance,
            manifold=manifold,
            probe=probe,
            fit_meta=meta.get("fit_meta") or {},
        )


# ---------------------------------------------------------------------------
# 7. Anti-Shortcut Split Disjointness & 6-Check Gate-of-the-Gate Calibration
# ---------------------------------------------------------------------------
def compute_auroc(y_true: Sequence[int | float], y_score: Sequence[float]) -> float:
    """Exact Mann-Whitney U AUROC (handles ties via average ranks, zero sklearn dependency)."""
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    valid = np.isfinite(ys)
    yt, ys = yt[valid], ys[valid]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys)
    sorted_s = ys[order]
    sorted_y = yt[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[sorted_y == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _norm_leak_text(text: str) -> str:
    t = unicodedata.normalize("NFD", str(text or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"[^\w\s']", " ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def assert_split_disjointness(
    fit_records: Sequence[Mapping[str, Any]],
    *,
    heldout_eval_texts: Sequence[str] = (),
    heldout_speakers: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify strict speaker, ref-ID, Wave 3 run, and Eval-30/CF-40 text disjointness for fit.

    - Explicit `heldout_speakers` are enforced unconditionally across ALL corpora.
    - Unambiguous WAXAL speaker-4 IDs (`waxal_s4`, `waxal_twi_spk_4`) are enforced unconditionally.
    - Short ambiguous WAXAL aliases (`4`, `spk4`, `speaker_4`) are scoped strictly to WAXAL corpora.
    """
    explicit_heldout_spks = {str(s).strip().lower() for s in heldout_speakers if str(s).strip()}
    waxal_ambiguous = {s.lower() for s in WAXAL_AMBIGUOUS_SPEAKER_ALIASES}
    waxal_unambiguous = {s.lower() for s in WAXAL_UNAMBIGUOUS_HELD_OUT_SPEAKERS}
    banned_spks = explicit_heldout_spks | waxal_ambiguous | waxal_unambiguous
    banned_texts = {_norm_leak_text(t) for t in heldout_eval_texts if _norm_leak_text(t)}
    violations: list[str] = []

    for rec in fit_records:
        rid = str(rec.get("id") or rec.get("clip_id") or "")
        spk = str(rec.get("speaker_id") or "").strip().lower()
        corpus = str(rec.get("corpus") or "").strip().lower()
        is_waxal = ("waxal" in corpus) or ("waxal" in spk)
        if spk and spk in explicit_heldout_spks:
            violations.append(f"Held-out speaker in fit: id={rid!r}, spk={spk!r}, corpus={corpus!r}")
        elif spk in waxal_unambiguous or (is_waxal and spk in waxal_ambiguous):
            violations.append(f"Held-out WAXAL speaker in fit: id={rid!r}, spk={spk!r}")
        if rid in HELD_OUT_REF_UTT_IDS or any(u in rid for u in HELD_OUT_REF_UTT_IDS):
            violations.append(f"Held-out reference utterance ID in fit: id={rid!r}")
        if any(tag in corpus or tag in rid.lower() for tag in HELD_OUT_SOURCE_TAGS):
            violations.append(f"Held-out Wave 3 artifact in fit: id={rid!r}, corpus={corpus!r}")
        txt = _norm_leak_text(str(rec.get("text") or rec.get("untoned_text") or ""))
        if txt and txt in banned_texts:
            violations.append(f"Eval-30/CF-40 text leaked into fit: id={rid!r}")

    if violations:
        raise ValueError("Accent Gate split disjointness failed: " + "; ".join(violations[:5]))
    return {
        "ok": True,
        "n_fit_checked": len(fit_records),
        "n_banned_texts": len(banned_texts),
        "n_banned_speakers": len(banned_spks),
    }


def evaluate_calibration_gate(
    control_scores: Mapping[str, Sequence[float]],
    *,
    paired_a1_b_deltas: Sequence[float] | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run the 6 mandatory Gate-of-the-Gate calibration checks before Wave 4 activation.

    Expected keys in `control_scores`:
      - `control_a1_waxal_s4_raw`: held-out WAXAL Speaker 4 raw real clips
      - `control_b_waxal_s4_higgs_rt`: EXACT Control A1 clips after Higgs encode->decode
      - `control_c_anglicized_32c`: held-out known-Anglicized Step 3.2c / Wave 3 OmniVoice clips
      - `control_a2_multi_native` (optional): held-out multi-corpus native real clips
      - `control_d_f5_anglicized` (optional): cross-architecture F5 Anglicized TTS clips
      - `control_e_voxcpm_native` (optional): informational cross-arch native sanity check
    """
    thr = dict(CALIBRATION_THRESHOLDS)
    if thresholds:
        thr.update({str(k): float(v) for k, v in thresholds.items()})

    def _arr(key: str) -> np.ndarray:
        vals = [float(x) for x in (control_scores.get(key) or []) if x is not None and math.isfinite(float(x))]
        return np.array(vals, dtype=np.float64)

    a1 = _arr("control_a1_waxal_s4_raw")
    a2_parts = [
        arr
        for arr in (_arr("control_a2_multi_native"), _arr("control_a2_unseen_native"))
        if len(arr) > 0
    ]
    a2 = np.concatenate(a2_parts) if a2_parts else np.array([], dtype=np.float64)
    b = _arr("control_b_waxal_s4_higgs_rt")
    c = _arr("control_c_anglicized_32c")
    d = _arr("control_d_f5_anglicized")
    e = _arr("control_e_voxcpm_native")

    if len(a1) == 0 or len(b) == 0 or len(c) == 0:
        raise ValueError(
            "Calibration gate requires non-empty control_a1_waxal_s4_raw, "
            "control_b_waxal_s4_higgs_rt, and control_c_anglicized_32c"
        )

    med_a1 = float(np.median(a1))
    med_b = float(np.median(b))
    med_c = float(np.median(c))
    raw_native = np.concatenate([a1, a2]) if len(a2) > 0 else a1

    if paired_a1_b_deltas is not None and len(paired_a1_b_deltas) > 0:
        codec_shift = float(abs(np.median(np.asarray(paired_a1_b_deltas, dtype=np.float64))))
    else:
        codec_shift = abs(med_a1 - med_b)

    auroc_b_vs_c = compute_auroc(
        np.concatenate([np.ones(len(b), dtype=int), np.zeros(len(c), dtype=int)]),
        np.concatenate([b, c]),
    )
    auroc_raw_vs_c = compute_auroc(
        np.concatenate([np.ones(len(raw_native), dtype=int), np.zeros(len(c), dtype=int)]),
        np.concatenate([raw_native, c]),
    )
    auroc_real_vs_d = (
        compute_auroc(
            np.concatenate([np.ones(len(raw_native), dtype=int), np.zeros(len(d), dtype=int)]),
            np.concatenate([raw_native, d]),
        )
        if len(d) > 0
        else None
    )
    margin_b_c = med_b - med_c

    checks = {
        "check1_higgs_codec_invariance": {
            "passed": bool(codec_shift <= thr["max_higgs_codec_median_shift"]),
            "value": round(codec_shift, 5),
            "threshold": f"<= {thr['max_higgs_codec_median_shift']:.3f}",
        },
        "check2_auroc_higgs_real_vs_anglicized": {
            "passed": bool(math.isfinite(auroc_b_vs_c) and auroc_b_vs_c >= thr["min_auroc_higgs_real_vs_anglicized"]),
            "value": round(auroc_b_vs_c, 5),
            "threshold": f">= {thr['min_auroc_higgs_real_vs_anglicized']:.2f}",
        },
        "check3_auroc_raw_real_vs_anglicized": {
            "passed": bool(math.isfinite(auroc_raw_vs_c) and auroc_raw_vs_c >= thr["min_auroc_raw_real_vs_anglicized"]),
            "value": round(auroc_raw_vs_c, 5),
            "threshold": f">= {thr['min_auroc_raw_real_vs_anglicized']:.2f}",
        },
        "check4_cross_arch_anglicized_rejection": {
            "passed": True
            if auroc_real_vs_d is None
            else bool(math.isfinite(auroc_real_vs_d) and auroc_real_vs_d >= thr["min_auroc_real_vs_cross_arch_anglicized"]),
            "value": round(auroc_real_vs_d, 5) if auroc_real_vs_d is not None else None,
            "threshold": f">= {thr['min_auroc_real_vs_cross_arch_anglicized']:.2f}",
            "skipped": auroc_real_vs_d is None,
        },
        "check5_unseen_speaker_native_floor": {
            "passed": bool(med_a1 >= thr["min_unseen_native_median"] and med_b >= thr["min_unseen_native_median"]),
            "value": {"median_a1": round(med_a1, 5), "median_b": round(med_b, 5)},
            "threshold": f">= {thr['min_unseen_native_median']:.2f}",
        },
        "check6_anglicized_ceiling_and_margin": {
            "passed": bool(med_c <= thr["max_anglicized_median"] and margin_b_c >= thr["min_higgs_vs_anglicized_margin"]),
            "value": {"median_c": round(med_c, 5), "margin_b_minus_c": round(margin_b_c, 5)},
            "threshold": f"median_c <= {thr['max_anglicized_median']:.2f} and margin >= {thr['min_higgs_vs_anglicized_margin']:.2f}",
        },
    }

    all_passed = all(bool(item["passed"]) for item in checks.values())
    recommended_threshold = round(float(np.clip(med_c + 0.65 * margin_b_c, 0.55, 0.85)), 3)

    return {
        "gate_of_the_gate_passed": all_passed,
        "verdict": "CALIBRATED_PASS" if all_passed else "CALIBRATION_FAILED",
        "checks": checks,
        "control_medians": {
            "control_a1_waxal_s4_raw": round(med_a1, 5),
            "control_a2_multi_native": round(float(np.median(a2)), 5) if len(a2) > 0 else None,
            "control_b_waxal_s4_higgs_rt": round(med_b, 5),
            "control_c_anglicized_32c": round(med_c, 5),
            "control_d_f5_anglicized": round(float(np.median(d)), 5) if len(d) > 0 else None,
            "control_e_voxcpm_native": round(float(np.median(e)), 5) if len(e) > 0 else None,
        },
        "control_counts": {
            "control_a1_waxal_s4_raw": int(len(a1)),
            "control_a2_multi_native": int(len(a2)),
            "control_b_waxal_s4_higgs_rt": int(len(b)),
            "control_c_anglicized_32c": int(len(c)),
            "control_d_f5_anglicized": int(len(d)),
            "control_e_voxcpm_native": int(len(e)),
        },
        "recommended_promotion_threshold": recommended_threshold,
    }


# ---------------------------------------------------------------------------
# 8. Higgs-Codec Roundtrip Control Helper
# ---------------------------------------------------------------------------
def run_higgs_roundtrip_batch(
    wav_paths: Sequence[Path | str],
    out_dir: Path | str,
    *,
    codec_fn: Callable[[np.ndarray, int], tuple[np.ndarray, int]] | None = None,
    higgs_tokenizer_id: str = "bosonai/higgs-audio-v2-tokenizer",
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Encode->decode real WAVs through OmniVoice's Higgs 8-codebook 25 Hz codec (or an
    injected `codec_fn` for CPU tests) to produce paired Control B / `U_codec` training clips."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tok = None

    if codec_fn is None:
        import torch
        from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        fe = AutoFeatureExtractor.from_pretrained(higgs_tokenizer_id)
        tok = HiggsAudioV2TokenizerModel.from_pretrained(higgs_tokenizer_id).to(dev).eval()
        sr_tok = int(
            getattr(fe, "sampling_rate", None)
            or getattr(getattr(tok, "config", None), "sample_rate", None)
            or 24000
        )

        def _higgs_rt(wav_f32: np.ndarray, sr_in: int) -> tuple[np.ndarray, int]:
            y = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
            if sr_in != sr_tok:
                g = math.gcd(sr_in, sr_tok)
                y = resample_poly(y.astype(np.float64), sr_tok // g, sr_in // g).astype(np.float32)
            inputs = fe(raw_audio=y, sampling_rate=sr_tok, return_tensors="pt")
            input_values = inputs["input_values"].to(dev)
            if input_values.ndim == 2:
                input_values = input_values.unsqueeze(1)
            with torch.inference_mode():
                enc = tok.encode(input_values)
                codes = enc.audio_codes if hasattr(enc, "audio_codes") else enc
                dec = tok.decode(codes)
                recon = dec.audio_values if hasattr(dec, "audio_values") else dec
            arr = recon.detach().float().cpu().numpy().reshape(-1)
            return np.ascontiguousarray(arr, dtype=np.float32), sr_tok

        codec_fn = _higgs_rt

    records: list[dict[str, Any]] = []
    for raw_p in wav_paths:
        src = Path(raw_p)
        dst = out_p / f"{src.stem}_higgs_rt.wav"
        data, sr = sf.read(str(src), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32)
        recon, sr_out = codec_fn(np.ascontiguousarray(data, dtype=np.float32), int(sr))
        tmp = dst.with_name(f"{dst.stem}.tmp.{os.getpid()}.wav")
        sf.write(str(tmp), recon, int(sr_out), subtype="PCM_16")
        os.replace(tmp, dst)
        records.append(
            {
                "id": src.stem,
                "raw_wav": str(src),
                "higgs_rt_wav": str(dst),
                "sr_out": int(sr_out),
                "duration_s": round(len(recon) / float(sr_out), 4),
            }
        )
    return records


# ---------------------------------------------------------------------------
# 9. Batch Scoring & Eval-30 Slice Aggregation
# ---------------------------------------------------------------------------
def _aggregate_numeric(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, float | None]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    if not vals:
        return {"mean": None, "median": None, "min": None, "max": None, "n": 0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "median": round(float(np.median(arr)), 5),
        "min": round(float(np.min(arr)), 5),
        "max": round(float(np.max(arr)), 5),
        "n": int(len(vals)),
    }


def summarize_scored_clips(
    rows: Sequence[Mapping[str, Any]],
    *,
    promotion_threshold: float = PROVISIONAL_PROMOTION_THRESHOLD,
) -> dict[str, Any]:
    metric_keys = (
        "native_accent_score",
        "native_manifold_score",
        "native_mahal_z",
        "accent_native_prob",
        "accent_logit",
        "accent_logit_z",
        "vowel_diphthong_bark",
        "vowel_dispersion_bark",
        "rhythm_npvi_v",
        "rhythm_varco_ini",
        "stop_aspiration_proxy_ms",
        "griot_atr_eo_conf_rate",
    )

    def _agg_block(sub_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        block = {"n_clips": int(len(sub_rows))}
        for k in metric_keys:
            block[k] = _aggregate_numeric(sub_rows, k)
        nas_vals = [
            float(r["native_accent_score"])
            for r in sub_rows
            if r.get("native_accent_score") is not None and math.isfinite(float(r["native_accent_score"]))
        ]
        block["pass_rate_provisional"] = (
            round(float(np.mean([v >= promotion_threshold for v in nas_vals])), 4) if nas_vals else None
        )
        return block

    summary: dict[str, Any] = {
        "n_clips": int(len(rows)),
        "promotion_threshold": float(promotion_threshold),
        "overall": _agg_block(rows),
        "slices": {},
    }
    by_k: dict[int, list[Mapping[str, Any]]] = {}
    for r in rows:
        k_val = r.get("k")
        if k_val is None:
            k_val = _parse_k_from_id(str(r.get("id") or r.get("clip_id") or Path(str(r.get("wav_path", ""))).stem))
        if k_val is not None:
            by_k.setdefault(int(k_val), []).append(r)

    if by_k:
        for sname, ks in EVAL30_SLICES.items():
            sub = [r for k in ks for r in by_k.get(k, [])]
            if sub:
                summary["slices"][sname] = _agg_block(sub)

    return summary


# ---------------------------------------------------------------------------
# 10. CLI Subcommands
# ---------------------------------------------------------------------------
def cmd_fit(args: argparse.Namespace) -> int:
    records = load_manifest_records(args.manifest)
    banned_texts: list[str] = []
    for ef in args.exclude_text_json or []:
        p = Path(ef)
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                items = obj.get("records") or obj.get("pairs") or obj.get("items") or []
            else:
                items = obj
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict):
                        for k in ("text", "twi_text", "untoned_text", "original_text", "counterfactual_text"):
                            if it.get(k):
                                banned_texts.append(str(it[k]))
                    elif isinstance(it, str) and it.strip():
                        banned_texts.append(it)

    heldout_spks: list[str] = list(getattr(args, "heldout_speaker", None) or [])
    if getattr(args, "heldout_speakers_json", None):
        hp = Path(args.heldout_speakers_json)
        if hp.is_file():
            hobj = json.loads(hp.read_text(encoding="utf-8"))
            if isinstance(hobj, list):
                heldout_spks.extend(str(s) for s in hobj)
            elif isinstance(hobj, dict):
                heldout_spks.extend(str(s) for s in (hobj.get("heldout_speakers") or hobj.get("speakers") or []))

    disjoint = assert_split_disjointness(
        records,
        heldout_eval_texts=banned_texts,
        heldout_speakers=heldout_spks,
    )
    extractor = AccentFeatureExtractor(
        backbone=args.backbone,
        device=args.device,
        enable_mms_aligner=bool(args.enable_mms_aligner),
    )

    stream_recs: list[dict[str, Any]] = []
    for rec in records:
        wav_p = rec.get("wav_path") or rec.get("audio_path") or rec.get("wav")
        if not wav_p:
            raise ValueError(f"Record missing wav_path: {rec}")
        prep = read_and_preprocess_wav(wav_p)
        streams = extractor.extract_streams(prep["wav_16k"], prep["sr"], prep["active_mask_50hz"], rec)
        stream_recs.append({**rec, "streams": streams})

    group_by_id: dict[str, str] = {}
    group_by_wav: dict[str, str] = {}
    for rec in records:
        gkey = f"{rec.get('corpus', 'unknown')}::{rec.get('speaker_id', 'spk')}"
        rid = str(rec.get("id") or rec.get("clip_id") or "").strip()
        if rid:
            group_by_id[rid] = gkey
        wav_p = rec.get("wav_path") or rec.get("audio_path") or rec.get("wav")
        if wav_p:
            group_by_wav[str(Path(wav_p).resolve())] = gkey

    paired_codec: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray], str | None]] = []
    if args.codec_pairs_manifest:
        for pair in load_manifest_records(args.codec_pairs_manifest):
            p_raw = read_and_preprocess_wav(pair["raw_wav"])
            p_rt = read_and_preprocess_wav(pair["higgs_rt_wav"])
            s_raw = extractor.extract_streams(p_raw["wav_16k"], p_raw["sr"], p_raw["active_mask_50hz"], pair)
            s_rt = extractor.extract_streams(p_rt["wav_16k"], p_rt["sr"], p_rt["active_mask_50hz"], pair)
            pair_gkey: str | None = None
            if pair.get("group_key"):
                pair_gkey = str(pair["group_key"])
            elif pair.get("speaker_id") is not None:
                pair_gkey = f"{pair.get('corpus', 'unknown')}::{pair['speaker_id']}"
            else:
                pid = str(pair.get("id") or "").strip()
                raw_res = str(Path(pair["raw_wav"]).resolve()) if pair.get("raw_wav") else ""
                rt_res = str(Path(pair["higgs_rt_wav"]).resolve()) if pair.get("higgs_rt_wav") else ""
                pair_gkey = (
                    group_by_wav.get(raw_res)
                    or group_by_wav.get(rt_res)
                    or group_by_id.get(pid)
                    or group_by_id.get(f"{pid}_higgs_rt")
                    or (group_by_id.get(Path(pair["raw_wav"]).stem) if pair.get("raw_wav") else None)
                )
            paired_codec.append((s_raw, s_rt, pair_gkey))

    model = AccentGateModel.fit_from_streams(
        backbone=args.backbone,
        stream_records=stream_recs,
        paired_codec_stream_records=paired_codec,
        pca_dim=args.pca_dim,
        k_spk=args.k_spk,
        k_codec=args.k_codec,
        fit_meta={
            "manifest": str(args.manifest),
            "codec_pairs_manifest": str(args.codec_pairs_manifest) if args.codec_pairs_manifest else None,
            "disjointness": disjoint,
        },
    )
    saved = model.save(args.out_dir)
    extractor.close()
    print(json.dumps({"status": "ok", **saved, "probe_oof_auroc": model.probe["oof_auroc"]}, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    model = AccentGateModel.load(args.model_dir)
    extractor = AccentFeatureExtractor(
        backbone=args.backbone or model.backbone,
        device=args.device,
        enable_mms_aligner=bool(args.enable_mms_aligner),
    )
    controls = load_manifest_records(args.controls_manifest)
    scores_by_ctrl: dict[str, list[float]] = {}
    score_by_id: dict[tuple[str, str], float] = {}
    per_clip: list[dict[str, Any]] = []

    for rec in controls:
        ctrl = str(rec["control_group"])
        cid = str(rec.get("id") or Path(str(rec["wav_path"])).stem)
        res = model.score_wav(
            rec["wav_path"],
            extractor,
            untoned_text=rec.get("untoned_text") or rec.get("text"),
            hyp_griot=rec.get("hyp_griot"),
            clip_meta=rec,
        )
        nas = res["native_accent_score"]
        if nas is not None:
            scores_by_ctrl.setdefault(ctrl, []).append(float(nas))
            score_by_id[(ctrl, cid)] = float(nas)
        per_clip.append({"id": cid, "control_group": ctrl, "wav_path": str(rec["wav_path"]), **res})

    paired_deltas: list[float] = []
    for (ctrl, cid), val_a1 in score_by_id.items():
        if ctrl == "control_a1_waxal_s4_raw" and ("control_b_waxal_s4_higgs_rt", cid) in score_by_id:
            paired_deltas.append(val_a1 - score_by_id[("control_b_waxal_s4_higgs_rt", cid)])

    report = evaluate_calibration_gate(scores_by_ctrl, paired_a1_b_deltas=paired_deltas or None)
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_p / "calibration_report.json", report)
    write_csv_atomic(out_p / "calibration_per_clip.csv", per_clip)
    md_lines = [
        f"# Wave 4 Accent Gate Calibration Report (`{report['verdict']}`)",
        "",
        f"- Recommended promotion threshold: `{report['recommended_promotion_threshold']}`",
        "",
        "| Check | Passed | Value | Threshold |",
        "|---|---|---|---|",
    ]
    for cname, cinfo in report["checks"].items():
        md_lines.append(f"| `{cname}` | `{cinfo['passed']}` | `{cinfo['value']}` | `{cinfo['threshold']}` |")
    write_text_atomic(out_p / "calibration_report.md", "\n".join(md_lines) + "\n")
    extractor.close()
    print(json.dumps(report, indent=2))
    return 0 if report["gate_of_the_gate_passed"] else 2


_GRIOT_HYP_KEYS: tuple[str, ...] = ("hyp_griot", "griot_hyp", "asr_hyp", "hypothesis", "hyp")
_GRIOT_REF_KEYS: tuple[str, ...] = ("untoned_text", "ref_text", "text")


def _griot_row_priority(row: Mapping[str, Any]) -> int:
    """Priority for multi-slot candidate tables: explicit winner > slot 0 > other slots."""
    raw_win = row.get("is_winner")
    if isinstance(raw_win, bool):
        if raw_win:
            return 3
    elif raw_win is not None and str(raw_win).strip().lower() in ("1", "true", "yes"):
        return 3
    raw_slot = row.get("slot")
    if raw_slot is not None and str(raw_slot).strip() != "":
        try:
            if int(raw_slot) == 0:
                return 2
        except (TypeError, ValueError):
            pass
    return 1


def _parse_int_or_none(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def load_griot_transcript_lookup(path: Path | str) -> dict[str, dict[Any, dict[str, str]]]:
    """Load Griot ASR hypotheses from CSV/TSV/JSON/JSONL into multi-key lookup tables.

    Supported inputs include `wave3_score_batch.py`'s `bo8_winners.csv` /
    `bo8_all_candidates.csv`, JSON lists/dicts (`records`/`jobs`/`clips`/`items`),
    and JSONL files. Resolution precedence: `job_id` -> `wav_stem` -> `wav_path` -> `k`.
    For multi-slot tables, `is_winner` and `slot == 0` rows take precedence.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Griot transcripts file not found: {p}")

    suf = p.suffix.lower()
    if suf in (".csv", ".tsv"):
        delim = "\t" if suf == ".tsv" else ","
        with open(p, "r", encoding="utf-8", newline="") as fh:
            raw_rows = [dict(r) for r in csv.DictReader(fh, delimiter=delim)]
    else:
        raw_rows = load_manifest_records(p)

    by_job_id: dict[str, dict[str, str]] = {}
    by_job_prio: dict[str, int] = {}
    by_wav_stem: dict[str, dict[str, str]] = {}
    by_stem_prio: dict[str, int] = {}
    by_wav_path: dict[str, dict[str, str]] = {}
    by_path_prio: dict[str, int] = {}
    by_k: dict[int, dict[str, str]] = {}
    by_k_prio: dict[int, int] = {}

    def _put(store: dict[Any, dict[str, str]], prio_map: dict[Any, int], key: Any, entry: dict[str, str], prio: int) -> None:
        if key not in store or prio > prio_map.get(key, -1):
            store[key] = entry
            prio_map[key] = prio

    for row in raw_rows:
        hyp = ""
        for hk in _GRIOT_HYP_KEYS:
            v = row.get(hk)
            if v is not None and str(v).strip():
                hyp = str(v).strip()
                break
        if not hyp:
            continue

        ref_t = ""
        for rk in _GRIOT_REF_KEYS:
            v = row.get(rk)
            if v is not None and str(v).strip():
                ref_t = str(v).strip()
                break

        entry = {"hyp_griot": hyp, "untoned_text": ref_t}
        prio = _griot_row_priority(row)

        for idk in ("job_id", "id", "clip_id"):
            raw_id = row.get(idk)
            if raw_id is not None and str(raw_id).strip():
                _put(by_job_id, by_job_prio, str(raw_id).strip(), entry, prio)

        wav_raw = row.get("wav_path") or row.get("wav")
        wav_stem = ""
        if wav_raw is not None and str(wav_raw).strip():
            ws = str(wav_raw).strip()
            wp = Path(ws)
            wav_stem = wp.stem
            if wav_stem:
                _put(by_wav_stem, by_stem_prio, wav_stem, entry, prio)
            _put(by_wav_path, by_path_prio, ws, entry, prio)
            _put(by_wav_path, by_path_prio, wp.as_posix(), entry, prio)

        k_val = _parse_int_or_none(row.get("k"))
        if k_val is None:
            for cand in (row.get("job_id"), row.get("id"), row.get("prompt_id"), wav_stem):
                if cand:
                    k_val = _parse_k_from_id(str(cand))
                    if k_val is not None:
                        break
        if k_val is not None:
            _put(by_k, by_k_prio, int(k_val), entry, prio)

    return {
        "by_job_id": by_job_id,
        "by_wav_stem": by_wav_stem,
        "by_wav_path": by_wav_path,
        "by_k": by_k,
    }


def resolve_griot_transcript(
    rec: Mapping[str, Any],
    lookup: Mapping[str, Mapping[Any, Mapping[str, str]]] | None,
    *,
    clip_id: str | None = None,
    wav_path: Path | str | None = None,
    k_val: int | None = None,
) -> tuple[str | None, str | None, bool]:
    """Resolve `(untoned_text, hyp_griot, matched_from_lookup)` for a clip record.

    Preserves inline `rec["hyp_griot"]` if already present; otherwise joins `lookup`
    with precedence `job_id -> wav_stem -> wav_path -> k`. Falls back to the matched
    lookup row's `untoned_text` only when `rec` has no `untoned_text`/`text`.
    """
    untoned_t: str | None = None
    for rk in ("untoned_text", "text", "ref_text"):
        v = rec.get(rk)
        if v is not None and str(v).strip():
            untoned_t = str(v).strip()
            break

    inline_hyp: str | None = None
    for hk in _GRIOT_HYP_KEYS:
        v = rec.get(hk)
        if v is not None and str(v).strip():
            inline_hyp = str(v).strip()
            break
    if inline_hyp is not None:
        return untoned_t, inline_hyp, False

    if not lookup:
        return untoned_t, None, False

    matched: Mapping[str, str] | None = None
    by_job_id = lookup.get("by_job_id") or {}
    by_wav_stem = lookup.get("by_wav_stem") or {}
    by_wav_path = lookup.get("by_wav_path") or {}
    by_k = lookup.get("by_k") or {}

    for idk in (rec.get("job_id"), rec.get("id"), rec.get("clip_id"), clip_id):
        if idk is not None and str(idk).strip() in by_job_id:
            matched = by_job_id[str(idk).strip()]
            break

    eff_wav = wav_path or rec.get("wav_path") or rec.get("wav")
    if matched is None and eff_wav:
        wp = Path(str(eff_wav))
        if wp.stem in by_wav_stem:
            matched = by_wav_stem[wp.stem]
        elif str(eff_wav) in by_wav_path:
            matched = by_wav_path[str(eff_wav)]
        elif wp.as_posix() in by_wav_path:
            matched = by_wav_path[wp.as_posix()]

    if matched is None:
        eff_k = k_val if k_val is not None else _parse_int_or_none(rec.get("k"))
        if eff_k is None and clip_id:
            eff_k = _parse_k_from_id(clip_id)
        if eff_k is None and eff_wav:
            eff_k = _parse_k_from_id(Path(str(eff_wav)).stem)
        if eff_k is not None and int(eff_k) in by_k:
            matched = by_k[int(eff_k)]

    if matched is None:
        return untoned_t, None, False

    ext_hyp = str(matched.get("hyp_griot") or "").strip() or None
    if not untoned_t:
        ext_ref = str(matched.get("untoned_text") or "").strip()
        if ext_ref:
            untoned_t = ext_ref
    return untoned_t, ext_hyp, ext_hyp is not None


def cmd_score(args: argparse.Namespace) -> int:
    model = AccentGateModel.load(args.model_dir) if args.model_dir else None
    backbone = args.backbone or (model.backbone if model is not None else "acoustic_only")
    extractor = AccentFeatureExtractor(
        backbone=backbone,
        device=args.device,
        enable_mms_aligner=bool(args.enable_mms_aligner),
    )

    griot_lookup = (
        load_griot_transcript_lookup(args.griot_transcripts)
        if getattr(args, "griot_transcripts", None)
        else None
    )

    items: list[dict[str, Any]] = []
    if args.manifest:
        items = load_manifest_records(args.manifest)
    elif args.wav_dir:
        for wp in sorted(Path(args.wav_dir).glob("*.wav")):
            items.append({"id": wp.stem, "wav_path": str(wp), "k": _parse_k_from_id(wp.stem)})
    else:
        raise SystemExit("error: provide --manifest or --wav-dir")

    per_clip: list[dict[str, Any]] = []
    n_griot_matched = 0
    for rec in items:
        wav_p = rec.get("wav_path") or rec.get("wav")
        cid = str(rec.get("id") or rec.get("job_id") or Path(str(wav_p)).stem)
        k_val = rec.get("k")
        if k_val is None:
            k_val = _parse_k_from_id(cid)
        untoned_t, hyp_g, matched_ext = resolve_griot_transcript(
            rec,
            griot_lookup,
            clip_id=cid,
            wav_path=wav_p,
            k_val=k_val,
        )
        if matched_ext:
            n_griot_matched += 1
        if model is not None:
            res = model.score_wav(
                wav_p,
                extractor,
                untoned_text=untoned_t,
                hyp_griot=hyp_g,
                clip_meta=rec,
            )
        else:
            prep = read_and_preprocess_wav(wav_p)
            diag = compute_acoustic_diagnostics(
                prep["wav_16k"],
                prep["sr"],
                untoned_text=untoned_t,
                hyp_griot=hyp_g,
            )
            res = {
                "native_accent_score": None,
                "native_manifold_score": None,
                "native_mahal_z": None,
                "accent_native_prob": None,
                "accent_logit": None,
                "accent_logit_z": None,
                "duration_s": prep["duration_s"],
                "active_frame_frac": prep["active_frame_frac"],
                "active_rms_dbfs": prep["active_rms_dbfs"],
                **diag,
            }
        per_clip.append({"id": cid, "k": k_val, "wav_path": str(wav_p), **res})

    summary = summarize_scored_clips(per_clip, promotion_threshold=float(args.promotion_threshold))
    summary["backbone"] = backbone
    summary["model_dir"] = str(args.model_dir) if args.model_dir else None
    if getattr(args, "griot_transcripts", None):
        summary["griot_transcripts_source"] = str(args.griot_transcripts)
        summary["griot_transcripts_matched"] = int(n_griot_matched)

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv_atomic(out_p / "accent_gate_per_clip.csv", per_clip)
    json_path = write_json_atomic(out_p / "accent_gate_summary.json", summary)
    extractor.close()
    print(json.dumps({"status": "ok", "csv": str(csv_path), "json": str(json_path), "overall": summary["overall"]}, indent=2))
    return 0


def cmd_higgs_roundtrip(args: argparse.Namespace) -> int:
    wavs = sorted(Path(args.in_dir).glob("*.wav"))
    if args.limit and args.limit > 0:
        wavs = wavs[: int(args.limit)]
    recs = run_higgs_roundtrip_batch(
        wavs,
        args.out_dir,
        higgs_tokenizer_id=args.higgs_tokenizer_id,
        device=args.device,
    )
    out_manifest = Path(args.out_dir) / "higgs_roundtrip_pairs.jsonl"
    write_text_atomic(
        out_manifest,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
    )
    print(json.dumps({"status": "ok", "n_pairs": len(recs), "manifest": str(out_manifest)}, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fit", help="Fit Wave 4 Accent Gate model bundle (PCA + P_perp + Axis 1 + Axis 2)")
    pf.add_argument("--manifest", required=True, help="Training manifest (.jsonl/.json) with wav_path, label, speaker_id")
    pf.add_argument("--codec-pairs-manifest", default=None, help="Optional paired raw/Higgs-RT JSONL for U_codec")
    pf.add_argument("--exclude-text-json", action="append", default=[], help="Eval-30/CF-40 JSONs banned from fit")
    pf.add_argument("--heldout-speaker", action="append", default=[], help="Speaker ID(s) unconditionally banned from fit")
    pf.add_argument("--heldout-speakers-json", default=None, help="JSON list/object of speaker IDs banned from fit")
    pf.add_argument("--out-dir", required=True, help="Output directory for accent_gate_model.npz & meta.json")
    pf.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="afrihubert+wavlm")
    pf.add_argument("--device", default="auto")
    pf.add_argument("--pca-dim", type=int, default=DEFAULT_PCA_DIM_PER_BACKBONE)
    pf.add_argument("--k-spk", type=int, default=DEFAULT_K_SPK)
    pf.add_argument("--k-codec", type=int, default=DEFAULT_K_CODEC)
    pf.add_argument("--enable-mms-aligner", action="store_true")

    pc = sub.add_parser("calibrate", help="Run 6-check Gate-of-the-Gate calibration on held-out controls")
    pc.add_argument("--model-dir", required=True, help="Directory with fitted accent_gate_model.npz & meta.json")
    pc.add_argument("--controls-manifest", required=True, help="Held-out controls JSONL with control_group & wav_path")
    pc.add_argument("--out-dir", required=True, help="Output directory for calibration_report.json/.md")
    pc.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default=None)
    pc.add_argument("--device", default="auto")
    pc.add_argument("--enable-mms-aligner", action="store_true")

    ps = sub.add_parser("score", help="Score candidate WAVs with Wave 4 Accent Gate + Axis 3 diagnostics")
    ps.add_argument("--model-dir", default=None, help="Fitted Accent Gate model dir (optional for acoustic_only)")
    ps.add_argument("--manifest", default=None, help="Candidate manifest (.jsonl/.json) with wav_path")
    ps.add_argument("--wav-dir", default=None, help="Directory of .wav files to score")
    ps.add_argument("--out-dir", required=True, help="Output directory for accent_gate_per_clip.csv & summary.json")
    ps.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default=None)
    ps.add_argument("--device", default="auto")
    ps.add_argument("--promotion-threshold", type=float, default=PROVISIONAL_PROMOTION_THRESHOLD)
    ps.add_argument("--enable-mms-aligner", action="store_true")
    ps.add_argument(
        "--griot-transcripts",
        default=None,
        help=(
            "Optional CSV/TSV/JSON/JSONL with Griot ASR hypotheses (e.g. wave3_score_batch "
            "bo8_winners.csv / bo8_all_candidates.csv) joined by job_id -> wav_stem -> wav_path -> k"
        ),
    )

    ph = sub.add_parser("higgs-roundtrip", help="Encode->decode real WAVs through Higgs codec for Control B / U_codec")
    ph.add_argument("--in-dir", required=True, help="Input directory of real native WAVs")
    ph.add_argument("--out-dir", required=True, help="Output directory for *_higgs_rt.wav & manifest")
    ph.add_argument("--higgs-tokenizer-id", default="bosonai/higgs-audio-v2-tokenizer")
    ph.add_argument("--device", default="auto")
    ph.add_argument("--limit", type=int, default=0)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "fit":
        return cmd_fit(args)
    if args.cmd == "calibrate":
        return cmd_calibrate(args)
    if args.cmd == "score":
        return cmd_score(args)
    if args.cmd == "higgs-roundtrip":
        return cmd_higgs_roundtrip(args)
    raise SystemExit(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
