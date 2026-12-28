#!/usr/bin/env python3
"""Stage 3 Wave 3 Step 3.0 — Single-Load Batch Scorer, Reference-Free Bo8 Selector & Support Gate.

Runs in base Colab Python (zero OmniVoice venv conflict). Provides:
  1. Single-load scoring pipeline over Step 3.0 manifests (Ref Sweep, Knob Sweep, Eval-30 Bo8, CF-40):
     - Primary Griot-Nano-1 ASR (`compare_asr.Griot` + `stage3_bakeoff.score_asr_griot(..., transcribe_fn=...)`)
       plus `len_ratio`, `last_3_word_recall`, `max_bigram_repeat_excess`, and `compute_opening_drop_metrics`.
     - Optional secondary cross-family ASR (`--secondary-asr mms|none`) with graceful fallback.
     - Tier-4 acoustic guardrail (`stage3_eval_v2.tier4_guardrail`) + 24 kHz timbre/pacing forensics:
       `octave_jump_count` (`|ΔF0| >= 9 st`), `hf412_to_mid_db`, `tail_max_20ms_drop_db`,
       `pause_ratio`, `fast_burst_pct` (`<140 ms` INI), `voiced_frac`, `tier4_pass_count`.
     - Reference-free commanded-tone adherence (`score_commanded_tone_alignment(wav, sr, toned_text)`):
       parses V3 2-class H/L TBUs, extracts 2-pass adaptive F0 nuclei, monotonically aligns them,
       and outputs `cmd_tone_bacc_2class` and `cmd_hl_delta_st`.
     - Optional neural voice quality & speaker similarity (`audiobox-aesthetics` PQ/CE,
       `microsoft/wavlm-base-plus-sv` cosine vs ref, diagnostic-only `UTMOSv2`), each wrapped
       in graceful try/except logging `active_scorers`.
  2. Strict Anti-Leakage Reference-Free Bo8 Hard-Filter + Within-Group Rank Selector:
     - Explicitly strips/ignores ALL paired real-audio `eval_v2` columns before eligibility & ranking.
     - Applies all 13 hard eligibility gates (soft-penalty fallback ONLY if 0/8 survive).
     - Ranks eligible candidates with weights: `0.25` ASR/completeness + `0.30` commanded-tone +
       `0.25` voice quality/SV + `0.20` pacing naturalness.
  3. Post-hoc Eval-30 & CF-40 Evaluation + Support Gate + 7 Ear-Check WAV Export:
     - Scores (a) winning single-take baseline, (b) Reference-free Bo8 winner, and
       (c) diagnostic-only Oracle Bo8 upper-bound via paired `stage3_eval_v2.score_pair_v2`
       against real `aka-test-00000.parquet`.
     - Scores CF-40 (single-take + BoN if present).
     - Emits `step30_summary.json` & `step30_summary.md` with `STRONG_SUPPORT` /
       `ORACLE_ONLY_SUPPORT` / `NO_SUPPORT` verdict vs locked Arm D `s300` baselines.
     - Exports all 7 matched ear-check WAVs (`k100, k106, k172, k182, k189, k124, k011`) to `ear_test_wavs/`.

All heavy ML imports (`torch`, `transformers`, `audiobox_aesthetics`, `utmosv2`) are strictly lazy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import compare_asr as ASR  # noqa: E402
import stage3_bakeoff as B  # noqa: E402
import stage3_eval_gate as G  # noqa: E402
import stage3_eval_v2 as EV2  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402


# ---------------------------------------------------------------------------
# Constants: Baselines, Support Gate Thresholds, Hard Gates & Anti-Leakage
# ---------------------------------------------------------------------------
EAR_CHECK_KS_STEP30: tuple[int, ...] = (100, 106, 172, 182, 189, 124, 11)
SCREEN_10_KS: tuple[int, ...] = (1, 41, 100, 102, 106, 124, 172, 182, 189, 194)

ARM_D_S300_BASELINE: dict[str, Any] = {
    "label": "Arm D s300 (Wave 2 Step 2.3 v2.2 winner, single-take, waxal_s4_twi_968)",
    "tone_bacc_2class": 0.7128,
    "unit_r": 0.4625,
    "frame_r": 0.3891,
    "trans_r": 0.4159,
    "big_sign_acc": 0.7431,
    "cer_pct": 9.29,
    "wer_pct": 32.93,
    "hnr_db": 15.73,
    "pitch_glitch_rate": 0.00358,
    "tier4_on_means_pass": 6,
    "tier4_clip_all_pass_rate": 0.10,
    "pause_ratio": 0.156,
    "cf40_flip_accuracy": 0.7222,
    "cf40_valid_pairs": 36,
    "cf40_total_pairs": 40,
    "cf40_no_voiced_f0": 4,
}

SUPPORT_GATE_THRESHOLDS: dict[str, float] = {
    "min_tone_bacc_2class": 0.725,
    "min_unit_r": 0.49,
    "max_cer_pct": 8.0,
    "min_tier4_clip_all_pass_rate": 0.50,
}

# Paired real-audio columns that MUST NEVER be read by the reference-free Bo8 selector
FORBIDDEN_PAIRED_EVAL_COLS: frozenset[str] = frozenset(
    {
        "tone_bacc_2class",
        "v2_tone_bacc_3class",
        "unit_r",
        "frame_r",
        "trans_r",
        "big_sign_acc",
        "coverage",
        "n_units",
        "n_transitions",
        "n_big_transitions",
        "v2_gold_H",
        "v2_gold_M",
        "v2_gold_L",
        "locked_n_units",
        "locked_coverage",
        "locked_tone_bacc",
        "locked_unit_r",
        "locked_frame_r",
        "locked_gold_H",
        "locked_gold_M",
        "locked_gold_L",
        "oracle_score",
    }
)

# Counterfactual pair-delta columns that MUST NEVER be read during CF-40 matched-slot selection
FORBIDDEN_CF40_PAIR_COLS: frozenset[str] = frozenset(
    {
        "signed_delta_f0_st",
        "raw_delta_f0_st",
        "carrier_delta_f0_st",
        "flip_direction_correct",
        "exceeds_threshold",
        "delta_f0_st",
        "f0_delta_st",
        "cf_delta_f0_st",
        "flip_accuracy",
        "oracle_cf_score",
    }
)

BO8_HARD_GATES: dict[str, Any] = {
    "cer_abs_max": 12.0,
    "cer_rel_margin": 4.0,
    "len_ratio_range": (0.85, 1.15),
    "last_3_word_recall_min": 0.67,
    "max_bigram_repeat_excess_max": 0,
    "pitch_glitch_rate_max": 0.0040,
    "octave_jump_count_max": 0,
    "hnr_db_min": 14.5,
    "spectral_slope_range": (-7.2, -5.0),
    "tail_max_20ms_drop_db_max": 25.0,
    "artic_rate_range": (4.2, 5.4),
    "rf_range_st_range": (11.0, 15.5),
    "rf_resid_sd_range": (3.2, 4.5),
    "voiced_frac_min": 0.45,
}

BO8_RANK_WEIGHTS: dict[str, float] = {
    "asr": 0.25,
    "commanded_tone": 0.30,
    "voice_quality_sv": 0.25,
    "pacing": 0.20,
}

OCTAVE_JUMP_THRESHOLD_ST: float = 9.0
FAST_BURST_INI_THRESHOLD_S: float = 0.140


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _to_float_or_none(val: Any) -> float | None:
    if not _is_finite(val):
        return None
    return float(val)


def _norm_words(text: str) -> list[str]:
    norm = ASR.normalize(W2.strip_surface_tones(str(text or "")))
    return [w for w in norm.split() if w]


def _load_audio_16k_trimmed(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono waveform to 16 kHz via `scipy.signal.resample_poly` (NumPy 2.x safe) and trim."""
    from scipy.signal import resample_poly

    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    sr_i = int(sr)
    if sr_i != EV2.SR and len(y) > 0 and sr_i > 0:
        g = math.gcd(sr_i, EV2.SR)
        y = resample_poly(y.astype(np.float64), EV2.SR // g, sr_i // g).astype(np.float32)
    if len(y) > 0:
        y, _ = librosa.effects.trim(y, top_db=35)
    return np.ascontiguousarray(y, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. ASR Completeness, Repetition, 24 kHz Timbre & Pacing Metrics
# ---------------------------------------------------------------------------
def compute_asr_completeness_metrics(ref_text: str, hyp_text: str) -> dict[str, Any]:
    """Compute opening drop, len_ratio, last_3_word_recall, and max_bigram_repeat_excess."""
    open_m = W2.compute_opening_drop_metrics(ref_text, hyp_text)
    ref_words = _norm_words(ref_text)
    hyp_words = _norm_words(hyp_text)

    if not ref_words:
        last_3_recall = 1.0
    elif not hyp_words:
        last_3_recall = 0.0
    else:
        tail_ref = ref_words[-min(3, len(ref_words)) :]
        tail_hyp = hyp_words[-min(max(6, len(tail_ref) * 2), len(hyp_words)) :]
        # Multiset-safe recall so duplicated words in hyp don't over-credit
        rem = Counter(tail_hyp)
        matched = 0
        for w in tail_ref:
            if rem[w] > 0:
                matched += 1
                rem[w] -= 1
        last_3_recall = float(matched) / float(len(tail_ref))

    # Bigram repetition excess: detects mid-clip loops (like k41) while allowing legitimate ref repeats
    ref_bg = Counter(zip(ref_words, ref_words[1:])) if len(ref_words) >= 2 else Counter()
    hyp_bg = Counter(zip(hyp_words, hyp_words[1:])) if len(hyp_words) >= 2 else Counter()
    max_excess = 0
    for bg, cnt in hyp_bg.items():
        allowed = max(1, int(ref_bg.get(bg, 0)))
        if cnt > allowed:
            max_excess = max(max_excess, int(cnt - allowed))

    return {
        "len_ratio": float(open_m["len_ratio"]),
        "opening_word_recall": float(open_m["opening_word_recall"]),
        "opening_dropped": bool(open_m["opening_dropped"]),
        "last_3_word_recall": round(float(last_3_recall), 4),
        "max_bigram_repeat_excess": int(max_excess),
        "ref_word_count": int(len(ref_words)),
        "hyp_word_count": int(len(hyp_words)),
    }


def compute_native_acoustic_extras(
    wav_native: np.ndarray,
    sr_native: int,
    y16_trimmed: np.ndarray,
    *,
    adaptive: bool = True,
) -> dict[str, Any]:
    """Compute octave_jump_count (`|ΔF0| >= 9 st`), native 24 kHz `hf412_to_mid_db`,
    `tail_max_20ms_drop_db`, and `fast_burst_pct` (`< 140 ms` INI share)."""
    f0_st = EV2.f0_st_v2(y16_trimmed, adaptive=adaptive)
    if len(f0_st) >= 2:
        df = np.abs(np.diff(f0_st))
        ok_df = np.isfinite(df)
        octave_jump_count = int(np.sum(df[ok_df] >= OCTAVE_JUMP_THRESHOLD_ST)) if np.any(ok_df) else 0
    else:
        octave_jump_count = 0

    # Fast syllable burst percentage: % of consecutive nucleus intervals < 140 ms
    pk = EV2._safe_nuclei(y16_trimmed, f0_st)
    if len(pk) >= 2:
        inis_s = np.diff(pk).astype(np.float64) * (EV2.HOP / float(EV2.SR))
        fast_burst_pct = float(100.0 * np.mean(inis_s < FAST_BURST_INI_THRESHOLD_S))
        ini_median_ms = float(1000.0 * np.median(inis_s))
    else:
        fast_burst_pct = 0.0
        ini_median_ms = float("nan")

    # Native 24 kHz high-band presence: 4–12 kHz vs 0.3–3.4 kHz power ratio (dB)
    y_nat = np.asarray(wav_native, dtype=np.float32).reshape(-1)
    hf412_to_mid_db = float("nan")
    if len(y_nat) >= 256 and int(sr_native) > 8000 and np.any(np.abs(y_nat) > 0):
        n_fft = 1024 if len(y_nat) >= 1024 else 2 ** int(math.floor(math.log2(len(y_nat))))
        hop_nat = max(1, int(round(float(sr_native) * 0.010)))
        S2 = np.abs(librosa.stft(y_nat, n_fft=n_fft, hop_length=hop_nat)) ** 2
        freqs = librosa.fft_frequencies(sr=int(sr_native), n_fft=n_fft)
        # Active frame mask (-25 dB from peak frame energy)
        frm_e = np.sum(S2, axis=0)
        frm_db = 10.0 * np.log10(np.maximum(frm_e, 1e-18))
        act = frm_db >= (float(np.max(frm_db)) - 25.0) if len(frm_db) else np.zeros(0, dtype=bool)
        if not np.any(act):
            act = np.ones(S2.shape[1], dtype=bool)
        mean_psd = np.mean(S2[:, act], axis=1)
        mid_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        hi_top = min(12000.0, 0.5 * float(sr_native))
        hi_mask = (freqs >= 4000.0) & (freqs <= hi_top)
        if np.any(mid_mask) and np.any(hi_mask):
            p_mid = float(np.mean(mean_psd[mid_mask]))
            p_hi = float(np.mean(mean_psd[hi_mask]))
            if p_mid > 1e-18:
                hf412_to_mid_db = float(10.0 * math.log10(max(p_hi, 1e-18) / p_mid))

    tail_info = W2.measure_tail_cliff_db(y_nat, int(sr_native))

    return {
        "octave_jump_count": octave_jump_count,
        "hf412_to_mid_db": round(hf412_to_mid_db, 4) if math.isfinite(hf412_to_mid_db) else float("nan"),
        "tail_max_20ms_drop_db": float(tail_info["tail_max_20ms_drop_db"]),
        "tail_last_active_db": float(tail_info["tail_last_active_db"]),
        "tail_post_drop_db": float(tail_info["tail_post_drop_db"]),
        "is_hard_tail_cliff": bool(tail_info["is_hard_tail_cliff"]),
        "fast_burst_pct": round(fast_burst_pct, 3),
        "ini_median_ms": round(ini_median_ms, 2) if math.isfinite(ini_median_ms) else float("nan"),
    }


# ---------------------------------------------------------------------------
# 2. Reference-Free Commanded-Tone Adherence
# ---------------------------------------------------------------------------
def score_commanded_tone_alignment(
    wav: np.ndarray,
    sr: int,
    toned_text: str,
    *,
    adaptive: bool = True,
) -> dict[str, Any]:
    """Measure reference-free alignment between commanded V3 2-class H/L TBUs and produced F0 nuclei.

    Steps:
      1. Parse V3 2-class H/L sequence from `toned_text` (`!H` -> `H`, unmarked TBUs skipped).
      2. Extract 2-pass adaptive F0 (`EV2.f0_st_v2`) and voiced syllable nuclei (`EV2._safe_nuclei`)
         and compute declination-residualized nucleus F0 (`G.dundun_labels`).
      3. Monotonically align the M commanded TBUs to the N finite F0 nuclei:
         - Exact 1-to-1 when `M == N`.
         - When `N > M`: partition nuclei monotonically into M equal-progress bins and take median F0.
         - When `N < M`: map each nucleus `j` monotonically to TBU bin `round(j * (M - 1) / max(1, N - 1))`
           (or evaluate each TBU `i` at its monotonic interpolated nucleus `round(i * (N - 1) / max(1, M - 1))`).
      4. Compute 2-class H/L balanced accuracy (`cmd_tone_bacc_2class`) and signed mean ΔF0 on
         commanded H↔L transitions (`cmd_hl_delta_st`).
    """
    parsed = W2.extract_surface_tones(str(toned_text or ""))
    cmd_tones: list[str] = []
    for t in parsed.get("tbu_tones") or []:
        if t in ("H", "!H"):
            cmd_tones.append("H")
        elif t == "L":
            cmd_tones.append("L")

    y_arr = np.asarray(wav, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = y_arr.mean(axis=1)
    y16 = _load_audio_16k_trimmed(y_arr, int(sr))
    # Pad 40 ms on both edges so utterance-initial/final Twi vowel TBUs have clean intensity peaks
    if len(y16) > 0:
        edge_pad = np.zeros(int(round(0.040 * EV2.SR)), dtype=np.float32)
        y16 = np.concatenate([edge_pad, y16, edge_pad])
    f0_st = EV2.f0_st_v2(y16, adaptive=adaptive)
    pk = EV2._safe_nuclei(y16, f0_st)
    if len(pk) == 0 or len(cmd_tones) == 0:
        return {
            "cmd_tone_bacc_2class": float("nan"),
            "cmd_hl_delta_st": float("nan"),
            "cmd_mean_h_minus_l_st": float("nan"),
            "n_cmd_tbus": int(len(cmd_tones)),
            "n_nuclei_valid": 0,
            "n_hl_transitions": 0,
        }

    v_units = G.unit_vals(f0_st, [np.arange(p, min(p + 7, len(f0_st))) for p in pk])
    res_all, _ = G.dundun_labels(v_units, pk * EV2.HOP / float(EV2.SR))
    valid_mask = np.isfinite(res_all)
    res_valid = res_all[valid_mask]
    n_nuc = len(res_valid)
    m_tbu = len(cmd_tones)

    if n_nuc < 2 or m_tbu < 2:
        return {
            "cmd_tone_bacc_2class": float("nan"),
            "cmd_hl_delta_st": float("nan"),
            "cmd_mean_h_minus_l_st": float("nan"),
            "n_cmd_tbus": int(m_tbu),
            "n_nuclei_valid": int(n_nuc),
            "n_hl_transitions": 0,
        }

    # Monotonic alignment between m_tbu commanded TBUs and n_nuc finite F0 nuclei
    aligned_f0 = np.empty(m_tbu, dtype=np.float64)
    if n_nuc == m_tbu:
        aligned_f0[:] = res_valid
    elif n_nuc > m_tbu:
        for i in range(m_tbu):
            j0 = int(math.floor(i * n_nuc / float(m_tbu)))
            j1 = max(j0 + 1, int(math.floor((i + 1) * n_nuc / float(m_tbu))))
            aligned_f0[i] = float(np.median(res_valid[j0:min(n_nuc, j1)]))
    else:
        for i in range(m_tbu):
            j = int(round(i * (n_nuc - 1) / float(m_tbu - 1)))
            aligned_f0[i] = float(res_valid[j])

    # Center aligned F0 at its median so 0.0 st splits H vs L cleanly
    aligned_f0 = aligned_f0 - float(np.median(aligned_f0))
    cmd_sign = np.array([1.0 if t == "H" else -1.0 for t in cmd_tones], dtype=np.float64)

    # 2-class H/L balanced accuracy
    h_mask = cmd_sign > 0.0
    l_mask = cmd_sign < 0.0
    recalls: list[float] = []
    if np.any(h_mask):
        recalls.append(float(np.mean(aligned_f0[h_mask] >= 0.0)))
    if np.any(l_mask):
        recalls.append(float(np.mean(aligned_f0[l_mask] < 0.0)))
    cmd_bacc = float(np.mean(recalls)) if recalls else float("nan")

    if np.any(h_mask) and np.any(l_mask):
        h_minus_l = float(np.mean(aligned_f0[h_mask]) - np.mean(aligned_f0[l_mask]))
    else:
        h_minus_l = float("nan")

    # Signed ΔF0 across consecutive commanded H↔L transitions
    trans_signed: list[float] = []
    for i in range(m_tbu - 1):
        if cmd_tones[i] == cmd_tones[i + 1]:
            continue
        direction = 1.0 if (cmd_tones[i] == "L" and cmd_tones[i + 1] == "H") else -1.0
        trans_signed.append(direction * float(aligned_f0[i + 1] - aligned_f0[i]))
    cmd_hl_delta = float(np.mean(trans_signed)) if trans_signed else float("nan")

    return {
        "cmd_tone_bacc_2class": round(cmd_bacc, 4) if math.isfinite(cmd_bacc) else float("nan"),
        "cmd_hl_delta_st": round(cmd_hl_delta, 4) if math.isfinite(cmd_hl_delta) else float("nan"),
        "cmd_mean_h_minus_l_st": round(h_minus_l, 4) if math.isfinite(h_minus_l) else float("nan"),
        "n_cmd_tbus": int(m_tbu),
        "n_nuclei_valid": int(n_nuc),
        "n_hl_transitions": int(len(trans_signed)),
    }


# ---------------------------------------------------------------------------
# 3. Single-Load Scorer Bundle (Griot ASR, Optional MMS, Audiobox, WavLM-SV, UTMOSv2)
# ---------------------------------------------------------------------------
class SingleLoadScorerBundle:
    """Loads each requested neural scorer ONCE and gracefully degrades on missing optional packages."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        griot_dir: str | None = None,
        secondary_asr: str = "none",
        enable_audiobox: bool = True,
        enable_wavlm_sv: bool = True,
        enable_utmosv2: bool = False,
        # Test injection callables
        griot_transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
        secondary_transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
        audiobox_score_fn: Callable[[Path], dict[str, float]] | None = None,
        wavlm_sv_fn: Callable[[Path, Path], float] | None = None,
        utmosv2_score_fn: Callable[[Path], float] | None = None,
    ) -> None:
        self.device = str(device)
        self.griot_dir = griot_dir
        self.secondary_asr_mode = str(secondary_asr or "none").lower()
        self.active_scorers: dict[str, bool] = {
            "griot_asr": False,
            "secondary_asr_mms": False,
            "audiobox_aesthetics": False,
            "wavlm_sv": False,
            "utmosv2": False,
        }
        self.scorer_errors: dict[str, str] = {}

        self._griot_model: Any | None = None
        self._griot_fn: Callable[[np.ndarray, dict], str] | None = griot_transcribe_fn
        self._mms_model: Any | None = None
        self._secondary_fn: Callable[[np.ndarray, dict], str] | None = secondary_transcribe_fn
        self._audiobox_predictor: Any | None = None
        self._audiobox_fn = audiobox_score_fn
        self._wavlm_fe: Any | None = None
        self._wavlm_model: Any | None = None
        self._wavlm_ref_embs: dict[str, np.ndarray] = {}
        self._wavlm_fn = wavlm_sv_fn
        self._utmos_model: Any | None = None
        self._utmos_fn = utmosv2_score_fn

        # 1. Griot-Nano-1 ASR
        if self._griot_fn is not None:
            self.active_scorers["griot_asr"] = True
        else:
            try:
                self._griot_model = ASR.Griot(griot_dir, self.device)
                model_ref = self._griot_model

                def _griot_tr(wav_16k: np.ndarray, _sent: dict) -> str:
                    return str(model_ref.transcribe(wav_16k, "aka") or "")

                self._griot_fn = _griot_tr
                self.active_scorers["griot_asr"] = True
            except Exception as exc:
                self.scorer_errors["griot_asr"] = repr(exc)[:300]

        # 2. Optional secondary cross-family ASR (MMS-1B-all aka)
        if self._secondary_fn is not None:
            self.active_scorers["secondary_asr_mms"] = True
        elif self.secondary_asr_mode == "mms":
            try:
                self._mms_model = ASR.MMS(None, self.device)
                if self._mms_model.supports("aka"):
                    # Eagerly warm-load the 'aka' adapter and ensure adapter weights are on target device
                    self._mms_model._set_lang("aka")
                    if getattr(self._mms_model, "model", None) is not None and hasattr(self._mms_model.model, "to"):
                        self._mms_model.model.to(self.device)
                    mms_ref = self._mms_model

                    def _mms_tr(wav_16k: np.ndarray, _sent: dict) -> str:
                        return str(mms_ref.transcribe(wav_16k, "aka") or "")

                    self._secondary_fn = _mms_tr
                    self.active_scorers["secondary_asr_mms"] = True
                else:
                    self.scorer_errors["secondary_asr_mms"] = "MMS model does not support 'aka' adapter"
            except Exception as exc:
                self._mms_model = None
                self._secondary_fn = None
                self.active_scorers["secondary_asr_mms"] = False
                self.scorer_errors["secondary_asr_mms"] = repr(exc)[:300]

        # 3. Optional Meta audiobox-aesthetics (PQ / CE)
        if self._audiobox_fn is not None:
            self.active_scorers["audiobox_aesthetics"] = True
        elif enable_audiobox:
            try:
                from audiobox_aesthetics.infer import initialize_predictor  # type: ignore[import-not-found]

                self._audiobox_predictor = initialize_predictor()
                self.active_scorers["audiobox_aesthetics"] = True
            except Exception as exc:
                self.scorer_errors["audiobox_aesthetics"] = repr(exc)[:300]

        # 4. Optional WavLM-Base-Plus-SV speaker cosine similarity
        if self._wavlm_fn is not None:
            self.active_scorers["wavlm_sv"] = True
        elif enable_wavlm_sv:
            try:
                import torch
                from transformers import AutoFeatureExtractor, WavLMForXVector

                self._wavlm_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
                self._wavlm_model = (
                    WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device).eval()
                )
                self.active_scorers["wavlm_sv"] = True
            except Exception as exc:
                self.scorer_errors["wavlm_sv"] = repr(exc)[:300]

        # 5. Optional diagnostic-only UTMOSv2
        if self._utmos_fn is not None:
            self.active_scorers["utmosv2"] = True
        elif enable_utmosv2:
            try:
                import utmosv2  # type: ignore[import-not-found]

                self._utmos_model = utmosv2.create_model(pretrained=True)
                self.active_scorers["utmosv2"] = True
            except Exception as exc:
                self.scorer_errors["utmosv2"] = repr(exc)[:300]

    @property
    def secondary_asr_active(self) -> bool:
        return bool(self.active_scorers.get("secondary_asr_mms", False))

    def transcribe_griot(self, wav_16k: np.ndarray, meta: dict[str, Any]) -> str:
        if self._griot_fn is None:
            return ""
        return str(self._griot_fn(wav_16k, meta) or "")

    def transcribe_secondary(self, wav_16k: np.ndarray, meta: dict[str, Any]) -> str | None:
        if self._secondary_fn is None:
            return None
        try:
            return str(self._secondary_fn(wav_16k, meta) or "")
        except Exception as exc:
            self.scorer_errors.setdefault("secondary_asr_mms_runtime", repr(exc)[:300])
            return None

    def score_audiobox(self, wav_path: Path) -> tuple[float | None, float | None]:
        if not self.active_scorers["audiobox_aesthetics"]:
            return None, None
        try:
            if self._audiobox_fn is not None:
                res = self._audiobox_fn(wav_path)
            else:
                import torch

                wav_2d, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
                # soundfile always_2d returns (N, C); pass (C, N) tensor + sample_rate so
                # audiobox AesPredictor skips torchaudio.load (which fails on Py3.13 without torchcodec).
                wav_t = torch.from_numpy(np.ascontiguousarray(wav_2d.T))
                out = self._audiobox_predictor.forward([{"path": wav_t, "sample_rate": int(sr)}])
                res = out[0] if isinstance(out, list) and out else {}
            pq = _to_float_or_none(res.get("PQ") if "PQ" in res else res.get("pq"))
            ce = _to_float_or_none(res.get("CE") if "CE" in res else res.get("ce"))
            return pq, ce
        except Exception as exc:
            self.scorer_errors.setdefault("audiobox_aesthetics_runtime", repr(exc)[:300])
            return None, None

    def _wavlm_embed(self, wav_path: Path) -> np.ndarray | None:
        import torch

        wav_16k, _ = B._read_wav_16k(wav_path)
        if len(wav_16k) < 400:
            return None
        inputs = self._wavlm_fe(wav_16k, sampling_rate=ASR.SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = self._wavlm_model(**inputs).embeddings[0].detach().float().cpu().numpy()
        norm = float(np.linalg.norm(emb))
        return (emb / norm) if norm > 1e-12 else None

    def score_wavlm_sv(self, wav_path: Path, ref_wav_path: Path | None) -> float | None:
        if not self.active_scorers["wavlm_sv"] or ref_wav_path is None or not Path(ref_wav_path).is_file():
            return None
        try:
            if self._wavlm_fn is not None:
                return _to_float_or_none(self._wavlm_fn(wav_path, Path(ref_wav_path)))
            ref_key = str(Path(ref_wav_path).resolve())
            if ref_key not in self._wavlm_ref_embs:
                emb_r = self._wavlm_embed(Path(ref_wav_path))
                if emb_r is not None:
                    self._wavlm_ref_embs[ref_key] = emb_r
            emb_r = self._wavlm_ref_embs.get(ref_key)
            if emb_r is None:
                return None
            emb_c = self._wavlm_embed(wav_path)
            if emb_c is None:
                return None
            return float(np.dot(emb_r, emb_c))
        except Exception as exc:
            self.scorer_errors.setdefault("wavlm_sv_runtime", repr(exc)[:300])
            return None

    def score_utmosv2(self, wav_path: Path) -> float | None:
        if not self.active_scorers["utmosv2"]:
            return None
        try:
            if self._utmos_fn is not None:
                return _to_float_or_none(self._utmos_fn(wav_path))
            val = self._utmos_model.predict(input_path=str(wav_path))
            if isinstance(val, (list, tuple, np.ndarray)):
                val = val[0]
            return _to_float_or_none(val)
        except Exception as exc:
            self.scorer_errors.setdefault("utmosv2_runtime", repr(exc)[:300])
            return None

    def close(self) -> None:
        self._griot_model = None
        self._mms_model = None
        self._audiobox_predictor = None
        self._wavlm_fe = None
        self._wavlm_model = None
        self._utmos_model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# ---------------------------------------------------------------------------
# 4. Batch Candidate Scoring (Reference-Free Only — Zero Real-Audio Leakage)
# ---------------------------------------------------------------------------
def score_candidate_batch(
    jobs: Sequence[Mapping[str, Any]],
    refs: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    scorer_bundle: SingleLoadScorerBundle,
    adaptive_f0: bool = True,
) -> list[dict[str, Any]]:
    """Score every synthesized job in `jobs` using strictly reference-free metrics."""
    refs_map = refs or {}
    scored: list[dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        job_id = str(job.get("job_id") or f"job_{idx:04d}")
        prompt_id = str(job.get("prompt_id") or job_id)
        wav_path = Path(str(job["wav_path"]))
        toned_text = str(job.get("text") or "")
        ref_text_eval = str(job.get("untoned_text") or W2.strip_surface_tones(toned_text))
        ref_id = str(job.get("ref_id") or "")
        ref_spec = refs_map.get(ref_id) or {}
        ref_wav_raw = job.get("ref_wav") or ref_spec.get("ref_wav") or ref_spec.get("wav_path") or ref_spec.get("wav")
        ref_wav_p = Path(str(ref_wav_raw)) if ref_wav_raw else None

        base: dict[str, Any] = {
            "job_id": job_id,
            "phase": str(job.get("phase") or "unknown"),
            "prompt_id": prompt_id,
            "k": job.get("k"),
            "slot": job.get("slot"),
            "preset": job.get("preset"),
            "ref_id": ref_id,
            "seed": job.get("seed"),
            "wav_path": str(wav_path),
            "token_path": str(job["token_path"]) if job.get("token_path") else None,
            "text": toned_text,
            "untoned_text": ref_text_eval,
        }

        if not wav_path.is_file():
            scored.append({**base, "error": "missing_wav"})
            continue

        try:
            wav_nat, sr_nat = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if wav_nat.ndim > 1:
                wav_nat = wav_nat.mean(axis=1).astype(np.float32)
            wav_nat = np.ascontiguousarray(wav_nat, dtype=np.float32)

            # 16 kHz audio for ASR & Eval v2 Tier-4
            wav_16k_raw, dur_16k = B._read_wav_16k(wav_path)
            y16_trimmed = _load_audio_16k_trimmed(wav_nat, int(sr_nat))

            # Primary Griot ASR
            ref_n = ASR.normalize(ref_text_eval)
            hyp_griot = scorer_bundle.transcribe_griot(wav_16k_raw, dict(job)) if scorer_bundle.active_scorers["griot_asr"] else ""
            hyp_n = ASR.normalize(hyp_griot)
            if scorer_bundle.active_scorers["griot_asr"] and ref_n:
                cer_pct, wer_pct = B.compute_cer_wer([ref_n], [hyp_n])
            else:
                cer_pct, wer_pct = float("nan"), float("nan")
            comp_m = compute_asr_completeness_metrics(ref_text_eval, hyp_griot) if scorer_bundle.active_scorers["griot_asr"] else {
                "len_ratio": float("nan"),
                "opening_word_recall": float("nan"),
                "opening_dropped": False,
                "last_3_word_recall": float("nan"),
                "max_bigram_repeat_excess": 0,
                "ref_word_count": len(_norm_words(ref_text_eval)),
                "hyp_word_count": 0,
            }

            # Optional secondary ASR
            hyp_sec = scorer_bundle.transcribe_secondary(wav_16k_raw, dict(job))
            if hyp_sec is not None and ref_n:
                sec_cer, sec_wer = B.compute_cer_wer([ref_n], [ASR.normalize(hyp_sec)])
            else:
                sec_cer, sec_wer = float("nan"), float("nan")

            # Tier-4 acoustic guardrail + native 24 kHz extras
            t4 = EV2.tier4_guardrail(y16_trimmed, adaptive=adaptive_f0)
            extras = compute_native_acoustic_extras(wav_nat, int(sr_nat), y16_trimmed, adaptive=adaptive_f0)

            # Reference-free commanded-tone adherence
            cmd_m = score_commanded_tone_alignment(wav_nat, int(sr_nat), toned_text, adaptive=adaptive_f0)

            # Optional neural quality & speaker similarity
            ab_pq, ab_ce = scorer_bundle.score_audiobox(wav_path)
            sv_cos = scorer_bundle.score_wavlm_sv(wav_path, ref_wav_p)
            utmos = scorer_bundle.score_utmosv2(wav_path)

            row = {
                **base,
                "error": "",
                "sample_rate": int(sr_nat),
                "audio_secs": round(float(len(wav_nat) / float(sr_nat)), 4) if sr_nat > 0 else 0.0,
                "hyp_griot": hyp_griot,
                "cer_pct": round(float(cer_pct), 4) if math.isfinite(cer_pct) else float("nan"),
                "wer_pct": round(float(wer_pct), 4) if math.isfinite(wer_pct) else float("nan"),
                "secondary_hyp": hyp_sec if hyp_sec is not None else "",
                "secondary_cer_pct": round(float(sec_cer), 4) if math.isfinite(sec_cer) else float("nan"),
                "secondary_wer_pct": round(float(sec_wer), 4) if math.isfinite(sec_wer) else float("nan"),
                **comp_m,
                **t4,
                "voiced_frac": float(t4["rf_voiced"]) if _is_finite(t4.get("rf_voiced")) else float("nan"),
                **extras,
                **cmd_m,
                "audiobox_pq": round(ab_pq, 4) if ab_pq is not None else None,
                "audiobox_ce": round(ab_ce, 4) if ab_ce is not None else None,
                "wavlm_sv_cos": round(sv_cos, 4) if sv_cos is not None else None,
                "utmosv2_score": round(utmos, 4) if utmos is not None else None,
            }
            scored.append(row)
        except Exception as exc:
            scored.append({**base, "error": repr(exc)[:300]})

    return scored


# ---------------------------------------------------------------------------
# 5. Reference-Free Bo8 Hard-Filter + Within-Group Rank Selector (Anti-Leakage)
# ---------------------------------------------------------------------------
def _strip_paired_eval_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """Defensively strip any paired real-audio `eval_v2` columns so selection cannot leak."""
    return {k: v for k, v in row.items() if k not in FORBIDDEN_PAIRED_EVAL_COLS}


def evaluate_bo8_hard_gates(
    row: Mapping[str, Any],
    *,
    group_min_cer: float | None = None,
    gates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 13 reference-free hard eligibility gates and soft-penalty violation distance."""
    r = _strip_paired_eval_fields(row)
    g = dict(BO8_HARD_GATES)
    if gates:
        g.update(gates)

    failed: list[str] = []
    soft_penalty = 0.0

    def _check_max(key: str, limit: float, scale: float) -> None:
        nonlocal soft_penalty
        v = _to_float_or_none(r.get(key))
        if v is None:
            failed.append(f"{key}_missing")
            soft_penalty += 2.0
        elif v > limit:
            failed.append(key)
            soft_penalty += 1.0 + (v - limit) / max(scale, 1e-6)

    def _check_min(key: str, limit: float, scale: float) -> None:
        nonlocal soft_penalty
        v = _to_float_or_none(r.get(key))
        if v is None:
            failed.append(f"{key}_missing")
            soft_penalty += 2.0
        elif v < limit:
            failed.append(key)
            soft_penalty += 1.0 + (limit - v) / max(scale, 1e-6)

    def _check_range(key: str, lo: float, hi: float, scale: float) -> None:
        nonlocal soft_penalty
        v = _to_float_or_none(r.get(key))
        if v is None:
            failed.append(f"{key}_missing")
            soft_penalty += 2.0
        elif v < lo:
            failed.append(f"{key}_low")
            soft_penalty += 1.0 + (lo - v) / max(scale, 1e-6)
        elif v > hi:
            failed.append(f"{key}_high")
            soft_penalty += 1.0 + (v - hi) / max(scale, 1e-6)

    if str(r.get("error") or "").strip():
        failed.append("error")
        soft_penalty += 100.0

    cer_cap = float(g["cer_abs_max"])
    if group_min_cer is not None and math.isfinite(float(group_min_cer)):
        cer_cap = max(cer_cap, float(group_min_cer) + float(g["cer_rel_margin"]))
    _check_max("cer_pct", cer_cap, 5.0)
    _check_range("len_ratio", float(g["len_ratio_range"][0]), float(g["len_ratio_range"][1]), 0.15)
    _check_min("last_3_word_recall", float(g["last_3_word_recall_min"]), 0.33)
    _check_max("max_bigram_repeat_excess", float(g["max_bigram_repeat_excess_max"]), 1.0)
    _check_max("pitch_glitch_rate", float(g["pitch_glitch_rate_max"]), 0.002)
    _check_max("octave_jump_count", float(g["octave_jump_count_max"]), 1.0)
    _check_min("hnr_db", float(g["hnr_db_min"]), 2.0)
    _check_range("spectral_slope_db_khz", float(g["spectral_slope_range"][0]), float(g["spectral_slope_range"][1]), 1.0)
    _check_max("tail_max_20ms_drop_db", float(g["tail_max_20ms_drop_db_max"]), 10.0)
    _check_range("artic_rate_nuclei_s", float(g["artic_rate_range"][0]), float(g["artic_rate_range"][1]), 0.6)
    _check_range("rf_range_st", float(g["rf_range_st_range"][0]), float(g["rf_range_st_range"][1]), 2.0)
    _check_range("rf_resid_sd", float(g["rf_resid_sd_range"][0]), float(g["rf_resid_sd_range"][1]), 0.6)
    _check_min("voiced_frac", float(g["voiced_frac_min"]), 0.15)

    return {
        "hard_gate_pass": len(failed) == 0,
        "hard_gate_failed_count": len(failed),
        "hard_gate_failed_reasons": failed,
        "soft_penalty": round(float(soft_penalty), 6),
        "cer_cap_used": round(float(cer_cap), 4),
    }


def _rank_percentiles(values: Sequence[float | None], *, higher_is_better: bool = True) -> list[float | None]:
    """Within-group normalized rank percentile in [0.0, 1.0] (average rank on ties)."""
    n = len(values)
    finite_idx = [i for i, v in enumerate(values) if _is_finite(v)]
    out: list[float | None] = [None] * n
    k = len(finite_idx)
    if k == 0:
        return out
    if k == 1:
        out[finite_idx[0]] = 1.0
        return out

    pairs = sorted(
        [(float(values[i]), i) for i in finite_idx],
        key=lambda t: t[0] if higher_is_better else -t[0],
    )
    pos = 0
    while pos < k:
        end = pos + 1
        while end < k and pairs[end][0] == pairs[pos][0]:
            end += 1
        avg_rank = 0.5 * (pos + (end - 1))
        pct = avg_rank / float(k - 1)
        for p in range(pos, end):
            out[pairs[p][1]] = float(pct)
        pos = end
    return out


def _neg_abs_dist(val: Any, target: float) -> float | None:
    v = _to_float_or_none(val)
    return (-abs(v - float(target))) if v is not None else None


def _compute_group_rank_scores(
    group_rows: Sequence[Mapping[str, Any]],
    *,
    weights: Mapping[str, float] | None = None,
) -> list[dict[str, float]]:
    """Compute within-group reference-free composite rank score across the 4 weighted axes."""
    w = dict(BO8_RANK_WEIGHTS)
    if weights:
        w.update(weights)
    clean_rows = [_strip_paired_eval_fields(r) for r in group_rows]
    n = len(clean_rows)
    if n == 0:
        return []

    def _axis_score(feature_specs: Sequence[tuple[list[float | None], bool, float]]) -> list[float]:
        # feature_specs: (raw_values, higher_is_better, sub_weight)
        per_feat_ranks: list[tuple[list[float | None], float]] = []
        for vals, hib, sw in feature_specs:
            if any(_is_finite(v) for v in vals):
                per_feat_ranks.append((_rank_percentiles(vals, higher_is_better=hib), float(sw)))
        scores: list[float] = []
        for i in range(n):
            num = 0.0
            den = 0.0
            for ranks, sw in per_feat_ranks:
                if ranks[i] is not None:
                    num += sw * float(ranks[i])
                    den += sw
            scores.append((num / den) if den > 0.0 else 0.5)
        return scores

    # 1. ASR / completeness (0.25)
    asr_feats: list[tuple[list[float | None], bool, float]] = [
        ([_to_float_or_none(r.get("cer_pct")) for r in clean_rows], False, 0.50),
        ([_to_float_or_none(r.get("secondary_cer_pct")) for r in clean_rows], False, 0.20),
        ([_neg_abs_dist(r.get("len_ratio"), 1.0) for r in clean_rows], True, 0.15),
        ([_to_float_or_none(r.get("last_3_word_recall")) for r in clean_rows], True, 0.10),
        ([_to_float_or_none(r.get("opening_word_recall")) for r in clean_rows], True, 0.05),
    ]
    s_asr = _axis_score(asr_feats)

    # 2. Commanded-tone adherence (0.30)
    tone_feats: list[tuple[list[float | None], bool, float]] = [
        ([_to_float_or_none(r.get("cmd_tone_bacc_2class")) for r in clean_rows], True, 0.45),
        ([_to_float_or_none(r.get("cmd_hl_delta_st")) for r in clean_rows], True, 0.35),
        ([_neg_abs_dist(r.get("rf_range_st"), 13.25) for r in clean_rows], True, 0.10),
        ([_neg_abs_dist(r.get("rf_resid_sd"), 3.85) for r in clean_rows], True, 0.10),
    ]
    s_tone = _axis_score(tone_feats)

    # 3. Voice quality & speaker similarity (0.25) — UTMOSv2 intentionally EXCLUDED (diagnostic only)
    vq_feats: list[tuple[list[float | None], bool, float]] = [
        ([_to_float_or_none(r.get("hnr_db")) for r in clean_rows], True, 0.25),
        ([_to_float_or_none(r.get("pitch_glitch_rate")) for r in clean_rows], False, 0.20),
        ([_to_float_or_none(r.get("hf412_to_mid_db")) for r in clean_rows], True, 0.15),
        ([_to_float_or_none(r.get("audiobox_pq")) for r in clean_rows], True, 0.15),
        ([_to_float_or_none(r.get("audiobox_ce")) for r in clean_rows], True, 0.10),
        ([_to_float_or_none(r.get("wavlm_sv_cos")) for r in clean_rows], True, 0.15),
    ]
    s_vq = _axis_score(vq_feats)

    # 4. Pacing naturalness (0.20)
    pace_feats: list[tuple[list[float | None], bool, float]] = [
        ([_neg_abs_dist(r.get("artic_rate_nuclei_s"), 4.65) for r in clean_rows], True, 0.40),
        ([_neg_abs_dist(r.get("pause_ratio"), 0.19) for r in clean_rows], True, 0.35),
        ([_to_float_or_none(r.get("fast_burst_pct")) for r in clean_rows], False, 0.25),
    ]
    s_pace = _axis_score(pace_feats)

    w_sum = float(w["asr"] + w["commanded_tone"] + w["voice_quality_sv"] + w["pacing"])
    out: list[dict[str, float]] = []
    for i in range(n):
        comp = (
            w["asr"] * s_asr[i]
            + w["commanded_tone"] * s_tone[i]
            + w["voice_quality_sv"] * s_vq[i]
            + w["pacing"] * s_pace[i]
        ) / max(w_sum, 1e-9)
        out.append(
            {
                "rank_asr": round(s_asr[i], 6),
                "rank_commanded_tone": round(s_tone[i], 6),
                "rank_voice_quality_sv": round(s_vq[i], 6),
                "rank_pacing": round(s_pace[i], 6),
                "bo8_composite_score": round(comp, 6),
            }
        )
    return out


def select_bo8_winners(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "prompt_id",
    gates: Mapping[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Select one reference-free Bo8 winner per `group_key` with strict anti-leakage."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []
    for raw_r in scored_rows:
        # Strip any paired real-audio eval_v2 fields immediately so selection can never read them
        r = _strip_paired_eval_fields(raw_r)
        gid = str(r.get(group_key) or r.get("job_id"))
        if gid not in grouped:
            grouped[gid] = []
            group_order.append(gid)
        grouped[gid].append(r)

    winners: list[dict[str, Any]] = []
    annotated_all: list[dict[str, Any]] = []
    n_hard_survived_groups = 0
    n_soft_fallback_groups = 0

    for gid in group_order:
        grp = grouped[gid]
        cers = [float(r["cer_pct"]) for r in grp if _is_finite(r.get("cer_pct"))]
        group_min_cer = min(cers) if cers else None

        gate_evals = [evaluate_bo8_hard_gates(r, group_min_cer=group_min_cer, gates=gates) for r in grp]
        eligible_idx = [i for i, ge in enumerate(gate_evals) if ge["hard_gate_pass"]]

        used_soft_fallback = len(eligible_idx) == 0
        if not used_soft_fallback:
            n_hard_survived_groups += 1
            pool_idx = eligible_idx
        else:
            n_soft_fallback_groups += 1
            pool_idx = list(range(len(grp)))

        # Rank scores computed within the full group for transparency, and re-evaluated on eligible pool
        rank_full = _compute_group_rank_scores(grp, weights=weights)
        pool_rows = [grp[i] for i in pool_idx]
        rank_pool = _compute_group_rank_scores(pool_rows, weights=weights)
        pool_score_by_i = {pool_idx[pos]: rank_pool[pos] for pos in range(len(pool_idx))}

        if not used_soft_fallback:
            best_i = max(
                pool_idx,
                key=lambda i: (
                    pool_score_by_i[i]["bo8_composite_score"],
                    -(float(grp[i]["cer_pct"]) if _is_finite(grp[i].get("cer_pct")) else 999.0),
                    -i,
                ),
            )
        else:
            best_i = min(
                pool_idx,
                key=lambda i: (
                    gate_evals[i]["soft_penalty"],
                    gate_evals[i]["hard_gate_failed_count"],
                    -rank_full[i]["bo8_composite_score"],
                    i,
                ),
            )

        for i, r in enumerate(grp):
            rk = pool_score_by_i.get(i, rank_full[i])
            ann = {
                **r,
                **gate_evals[i],
                **rk,
                "bo8_group_size": len(grp),
                "bo8_hard_survivors": len(eligible_idx),
                "bo8_used_soft_fallback": used_soft_fallback,
                "bo8_selected": bool(i == best_i),
            }
            annotated_all.append(ann)
            if i == best_i:
                winners.append(ann)

    return {
        "n_groups": len(group_order),
        "n_hard_survived_groups": n_hard_survived_groups,
        "n_soft_fallback_groups": n_soft_fallback_groups,
        "hard_survival_rate": round(n_hard_survived_groups / float(max(1, len(group_order))), 4),
        "winners": winners,
        "annotated_candidates": annotated_all,
    }


def summarize_sweep_groups(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    sweep_key: str,
) -> list[dict[str, Any]]:
    """Aggregate Phase 1 (ref_id) or Phase 2 (preset) sweep candidates and rank groups."""
    clean_rows = [_strip_paired_eval_fields(r) for r in scored_rows]
    by_val: dict[str, list[dict[str, Any]]] = {}
    for r in clean_rows:
        key = str(r.get(sweep_key) or "unknown")
        by_val.setdefault(key, []).append(r)

    summary_rows: list[dict[str, Any]] = []
    for val, rows in sorted(by_val.items()):
        ok = [r for r in rows if not str(r.get("error") or "").strip()]

        def _mean(col: str) -> float | None:
            xs = [float(r[col]) for r in ok if _is_finite(r.get(col))]
            return round(float(np.mean(xs)), 4) if xs else None

        hard_pass_n = sum(1 for r in ok if evaluate_bo8_hard_gates(r)["hard_gate_pass"])
        t4_all_n = sum(1 for r in ok if bool(r.get("tier4_all_pass")))
        summary_rows.append(
            {
                sweep_key: val,
                "n_clips": len(rows),
                "n_ok": len(ok),
                "cer_pct_mean": _mean("cer_pct"),
                "secondary_cer_pct_mean": _mean("secondary_cer_pct"),
                "cmd_tone_bacc_2class_mean": _mean("cmd_tone_bacc_2class"),
                "cmd_hl_delta_st_mean": _mean("cmd_hl_delta_st"),
                "hnr_db_mean": _mean("hnr_db"),
                "pitch_glitch_rate_mean": _mean("pitch_glitch_rate"),
                "octave_jump_total": int(sum(int(r.get("octave_jump_count") or 0) for r in ok)),
                "hf412_to_mid_db_mean": _mean("hf412_to_mid_db"),
                "tail_max_20ms_drop_db_mean": _mean("tail_max_20ms_drop_db"),
                "artic_rate_mean": _mean("artic_rate_nuclei_s"),
                "pause_ratio_mean": _mean("pause_ratio"),
                "fast_burst_pct_mean": _mean("fast_burst_pct"),
                "rf_range_st_mean": _mean("rf_range_st"),
                "rf_resid_sd_mean": _mean("rf_resid_sd"),
                "audiobox_pq_mean": _mean("audiobox_pq"),
                "audiobox_ce_mean": _mean("audiobox_ce"),
                "wavlm_sv_cos_mean": _mean("wavlm_sv_cos"),
                "utmosv2_score_mean": _mean("utmosv2_score"),
                "tier4_clip_all_pass_rate": round(t4_all_n / float(max(1, len(ok))), 4),
                "hard_gate_pass_rate": round(hard_pass_n / float(max(1, len(ok))), 4),
            }
        )

    # Rank sweep groups using the same 4-axis reference-free composite
    proxy_for_rank = [
        {
            "cer_pct": r["cer_pct_mean"],
            "secondary_cer_pct": r["secondary_cer_pct_mean"],
            "len_ratio": 1.0,
            "last_3_word_recall": 1.0,
            "opening_word_recall": 1.0,
            "cmd_tone_bacc_2class": r["cmd_tone_bacc_2class_mean"],
            "cmd_hl_delta_st": r["cmd_hl_delta_st_mean"],
            "rf_range_st": r["rf_range_st_mean"],
            "rf_resid_sd": r["rf_resid_sd_mean"],
            "hnr_db": r["hnr_db_mean"],
            "pitch_glitch_rate": r["pitch_glitch_rate_mean"],
            "hf412_to_mid_db": r["hf412_to_mid_db_mean"],
            "audiobox_pq": r["audiobox_pq_mean"],
            "audiobox_ce": r["audiobox_ce_mean"],
            "wavlm_sv_cos": r["wavlm_sv_cos_mean"],
            "artic_rate_nuclei_s": r["artic_rate_mean"],
            "pause_ratio": r["pause_ratio_mean"],
            "fast_burst_pct": r["fast_burst_pct_mean"],
        }
        for r in summary_rows
    ]
    ranks = _compute_group_rank_scores(proxy_for_rank)
    for row, rk in zip(summary_rows, ranks):
        row["sweep_composite_score"] = rk["bo8_composite_score"]
        row["rank_breakdown"] = rk

    summary_rows.sort(
        key=lambda r: (
            -float(r.get("sweep_composite_score") or 0.0),
            float(r["cer_pct_mean"]) if _is_finite(r.get("cer_pct_mean")) else 999.0,
        )
    )
    for idx, row in enumerate(summary_rows, 1):
        row["rank"] = idx
    return summary_rows


# ---------------------------------------------------------------------------
# 6. Post-hoc Paired Eval-30 (Single-Take vs Ref-Free Bo8 vs Oracle Bo8) & CF-40
# ---------------------------------------------------------------------------
def _score_paired_eval30_rows(
    cand_rows: Sequence[Mapping[str, Any]],
    real_audio_map: Mapping[int, bytes | Path],
    *,
    set_name: str,
    adaptive: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run paired `EV2.score_pair_v2` + Tier-4 summary for a 30-clip Eval-30 candidate set."""
    per_clip: list[dict[str, Any]] = []
    for r in cand_rows:
        k_val = r.get("k")
        if k_val is None:
            m = re.search(r"k(\d+)", str(r.get("prompt_id") or ""))
            k_val = int(m.group(1)) if m else None
        if k_val is None:
            continue
        k_int = int(k_val)
        real_src = real_audio_map.get(k_int)
        wav_p = Path(str(r["wav_path"]))
        if real_src is None or not wav_p.is_file():
            per_clip.append({"set": set_name, "k": k_int, "id": str(r.get("prompt_id") or k_int), "error": "missing_audio"})
            continue
        try:
            yr = G._read_audio_source(real_src)
            yc = G._read_audio_source(wav_p)
            d = EV2.score_pair_v2(yr, yc, adaptive=adaptive, include_locked=True)
            t4 = EV2.tier4_guardrail(yc, adaptive=adaptive)
            row_out = EV2._annotate_slice_flags(
                {
                    "set": set_name,
                    "k": k_int,
                    "id": str(r.get("prompt_id") or k_int),
                    "job_id": str(r.get("job_id") or ""),
                    "ref_id": str(r.get("ref_id") or ""),
                    "slot": r.get("slot"),
                    "wav_path": str(wav_p),
                    "cand_wav": str(wav_p),
                    "cer_pct": r.get("cer_pct"),
                    "wer_pct": r.get("wer_pct"),
                    "secondary_cer_pct": r.get("secondary_cer_pct"),
                    "cmd_tone_bacc_2class": r.get("cmd_tone_bacc_2class"),
                    "cmd_hl_delta_st": r.get("cmd_hl_delta_st"),
                    "octave_jump_count": r.get("octave_jump_count"),
                    "hf412_to_mid_db": r.get("hf412_to_mid_db"),
                    "tail_max_20ms_drop_db": r.get("tail_max_20ms_drop_db"),
                    "fast_burst_pct": r.get("fast_burst_pct"),
                    "audiobox_pq": r.get("audiobox_pq"),
                    "audiobox_ce": r.get("audiobox_ce"),
                    "wavlm_sv_cos": r.get("wavlm_sv_cos"),
                    "utmosv2_score": r.get("utmosv2_score"),
                    **d,
                    **t4,
                    "error": "",
                }
            )
            per_clip.append(row_out)
        except Exception as exc:
            per_clip.append({"set": set_name, "k": k_int, "id": str(r.get("prompt_id") or k_int), "error": repr(exc)[:300]})

    df = pd.DataFrame(per_clip) if per_clip else pd.DataFrame(columns=["k", "error"])
    overall = EV2.summarize_subset(df, expected_n=len(cand_rows))
    slices = EV2.summarize_slices(df) if len(df) > 0 and "k" in df.columns else {}

    ok_rows = [x for x in per_clip if not str(x.get("error") or "").strip()]
    cers = [float(x["cer_pct"]) for x in ok_rows if _is_finite(x.get("cer_pct"))]
    sec_cers = [float(x["secondary_cer_pct"]) for x in ok_rows if _is_finite(x.get("secondary_cer_pct"))]
    hf_vals = [float(x["hf412_to_mid_db"]) for x in ok_rows if _is_finite(x.get("hf412_to_mid_db"))]
    pause_vals = [float(x["pause_ratio"]) for x in ok_rows if _is_finite(x.get("pause_ratio"))]
    burst_vals = [float(x["fast_burst_pct"]) for x in ok_rows if _is_finite(x.get("fast_burst_pct"))]
    oct_total = int(sum(int(x.get("octave_jump_count") or 0) for x in ok_rows))
    cliff_n = int(sum(1 for x in ok_rows if _is_finite(x.get("tail_max_20ms_drop_db")) and float(x["tail_max_20ms_drop_db"]) > 25.0))

    summary = {
        "set_name": set_name,
        "n_scored": len(ok_rows),
        "tone_bacc_2class": round(float(overall["tone_bacc_2class_mean"]), 4) if _is_finite(overall.get("tone_bacc_2class_mean")) else None,
        "unit_r": round(float(overall["unit_r_mean"]), 4) if _is_finite(overall.get("unit_r_mean")) else None,
        "frame_r": round(float(overall["frame_r_mean"]), 4) if _is_finite(overall.get("frame_r_mean")) else None,
        "trans_r": round(float(overall["trans_r_mean"]), 4) if _is_finite(overall.get("trans_r_mean")) else None,
        "big_sign_acc": round(float(overall["big_sign_acc_mean"]), 4) if _is_finite(overall.get("big_sign_acc_mean")) else None,
        "cer_pct_mean": round(float(np.mean(cers)), 4) if cers else None,
        "secondary_cer_pct_mean": round(float(np.mean(sec_cers)), 4) if sec_cers else None,
        "hnr_db": round(float(overall["hnr_db_mean"]), 4) if _is_finite(overall.get("hnr_db_mean")) else None,
        "pitch_glitch_rate": round(float(overall["pitch_glitch_rate_mean"]), 6) if _is_finite(overall.get("pitch_glitch_rate_mean")) else None,
        "spectral_slope_db_khz": round(float(overall["spectral_slope_db_khz_mean"]), 4) if _is_finite(overall.get("spectral_slope_db_khz_mean")) else None,
        "artic_rate_nuclei_s": round(float(overall["artic_rate_nuclei_s_mean"]), 4) if _is_finite(overall.get("artic_rate_nuclei_s_mean")) else None,
        "rf_range_st": round(float(overall["rf_range_st_mean"]), 4) if _is_finite(overall.get("rf_range_st_mean")) else None,
        "rf_resid_sd": round(float(overall["rf_resid_sd_mean"]), 4) if _is_finite(overall.get("rf_resid_sd_mean")) else None,
        "pause_ratio_mean": round(float(np.mean(pause_vals)), 4) if pause_vals else None,
        "fast_burst_pct_mean": round(float(np.mean(burst_vals)), 3) if burst_vals else None,
        "hf412_to_mid_db_mean": round(float(np.mean(hf_vals)), 4) if hf_vals else None,
        "octave_jump_total": oct_total,
        "tail_cliff_count": cliff_n,
        "tier4_clip_all_pass_rate": round(float(overall["tier4_clip_all_pass_rate"]), 4) if _is_finite(overall.get("tier4_clip_all_pass_rate")) else None,
        "tier4_clip_all_pass_count": int(overall.get("tier4_clip_all_pass_count") or 0),
        "tier4_on_means_pass": int((overall.get("tier4_on_means") or {}).get("tier4_pass_count") or 0),
        "tier4_on_means": overall.get("tier4_on_means"),
        "slices": {
            sname: {
                "n_ok": sdoc.get("n_ok"),
                "tone_bacc_2class": round(float(sdoc["tone_bacc_2class_mean"]), 4) if _is_finite(sdoc.get("tone_bacc_2class_mean")) else None,
                "unit_r": round(float(sdoc["unit_r_mean"]), 4) if _is_finite(sdoc.get("unit_r_mean")) else None,
                "tier4_clip_all_pass_rate": round(float(sdoc["tier4_clip_all_pass_rate"]), 4) if _is_finite(sdoc.get("tier4_clip_all_pass_rate")) else None,
            }
            for sname, sdoc in slices.items()
        },
    }
    return per_clip, summary


def select_oracle_bo8_upper_bound(
    all_candidates: Sequence[Mapping[str, Any]],
    real_audio_map: Mapping[int, bytes | Path],
    *,
    adaptive: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Diagnostic-only Oracle Bo8 upper-bound using paired real-audio Eval v2 scores."""
    all_paired_rows, _ = _score_paired_eval30_rows(
        all_candidates,
        real_audio_map,
        set_name="oracle_all_candidates",
        adaptive=adaptive,
    )
    by_k: dict[int, list[dict[str, Any]]] = {}
    for row in all_paired_rows:
        if str(row.get("error") or "").strip():
            continue
        by_k.setdefault(int(row["k"]), []).append(row)

    oracle_winners: list[dict[str, Any]] = []
    for k_int in sorted(by_k.keys()):
        grp = by_k[k_int]
        # Prefer candidates meeting CER <= 12.0 and Tier-4 6/6, then maximize paired tone_bacc_2class + unit_r
        def _oracle_key(r: Mapping[str, Any]) -> tuple[int, int, float, float, float]:
            cer_ok = 1 if (_is_finite(r.get("cer_pct")) and float(r["cer_pct"]) <= 12.0) else 0
            t4_ok = 1 if bool(r.get("tier4_all_pass")) else 0
            bacc = float(r["tone_bacc_2class"]) if _is_finite(r.get("tone_bacc_2class")) else -1.0
            ur = float(r["unit_r"]) if _is_finite(r.get("unit_r")) else -1.0
            cer_neg = -(float(r["cer_pct"]) if _is_finite(r.get("cer_pct")) else 999.0)
            return (cer_ok, t4_ok, bacc + 0.5 * ur, bacc, cer_neg)

        best = max(grp, key=_oracle_key)
        oracle_winners.append({**best, "set": "oracle_bo8"})

    # Re-summarize oracle winners cleanly
    df = pd.DataFrame(oracle_winners) if oracle_winners else pd.DataFrame(columns=["k", "error"])
    overall = EV2.summarize_subset(df, expected_n=len(by_k))
    slices = EV2.summarize_slices(df) if len(df) > 0 and "k" in df.columns else {}
    cers = [float(x["cer_pct"]) for x in oracle_winners if _is_finite(x.get("cer_pct"))]
    summary = {
        "set_name": "oracle_bo8",
        "diagnostic_only": True,
        "n_scored": len(oracle_winners),
        "tone_bacc_2class": round(float(overall["tone_bacc_2class_mean"]), 4) if _is_finite(overall.get("tone_bacc_2class_mean")) else None,
        "unit_r": round(float(overall["unit_r_mean"]), 4) if _is_finite(overall.get("unit_r_mean")) else None,
        "frame_r": round(float(overall["frame_r_mean"]), 4) if _is_finite(overall.get("frame_r_mean")) else None,
        "trans_r": round(float(overall["trans_r_mean"]), 4) if _is_finite(overall.get("trans_r_mean")) else None,
        "big_sign_acc": round(float(overall["big_sign_acc_mean"]), 4) if _is_finite(overall.get("big_sign_acc_mean")) else None,
        "cer_pct_mean": round(float(np.mean(cers)), 4) if cers else None,
        "hnr_db": round(float(overall["hnr_db_mean"]), 4) if _is_finite(overall.get("hnr_db_mean")) else None,
        "pitch_glitch_rate": round(float(overall["pitch_glitch_rate_mean"]), 6) if _is_finite(overall.get("pitch_glitch_rate_mean")) else None,
        "tier4_clip_all_pass_rate": round(float(overall["tier4_clip_all_pass_rate"]), 4) if _is_finite(overall.get("tier4_clip_all_pass_rate")) else None,
        "tier4_clip_all_pass_count": int(overall.get("tier4_clip_all_pass_count") or 0),
        "tier4_on_means_pass": int((overall.get("tier4_on_means") or {}).get("tier4_pass_count") or 0),
        "slices": {
            sname: {
                "n_ok": sdoc.get("n_ok"),
                "tone_bacc_2class": round(float(sdoc["tone_bacc_2class_mean"]), 4) if _is_finite(sdoc.get("tone_bacc_2class_mean")) else None,
                "unit_r": round(float(sdoc["unit_r_mean"]), 4) if _is_finite(sdoc.get("unit_r_mean")) else None,
                "tier4_clip_all_pass_rate": round(float(sdoc["tier4_clip_all_pass_rate"]), 4) if _is_finite(sdoc.get("tier4_clip_all_pass_rate")) else None,
            }
            for sname, sdoc in slices.items()
        },
    }
    return oracle_winners, summary


def _strip_cf40_leakage_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """Defensively strip paired Eval v2 and counterfactual F0 delta fields before CF-40 slot selection."""
    forbidden = FORBIDDEN_PAIRED_EVAL_COLS | FORBIDDEN_CF40_PAIR_COLS
    return {k: v for k, v in row.items() if k not in forbidden}


def _parse_cf40_mp_side(row: Mapping[str, Any]) -> tuple[str | None, str | None]:
    mp_explicit = row.get("mp_id")
    side_explicit = row.get("side")
    if mp_explicit and side_explicit in ("orig", "cf"):
        return str(mp_explicit), str(side_explicit)
    pid = str(row.get("prompt_id") or "")
    if "__orig" in pid:
        return pid.split("__orig")[0], "orig"
    if "__cf" in pid:
        return pid.split("__cf")[0], "cf"
    return None, None


def _cf40_slot_match_key(row: Mapping[str, Any]) -> tuple[int | None, str, int | None]:
    raw_slot = row.get("slot")
    slot_val = int(raw_slot) if _is_finite(raw_slot) else None
    ref_val = str(row.get("ref_id") or "")
    raw_seed = row.get("seed")
    seed_val = int(raw_seed) if _is_finite(raw_seed) else None
    return (slot_val, ref_val, seed_val)


def select_cf40_matched_slot_winners(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    gates: Mapping[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
    min_voiced_frac: float = 0.35,
    baseline_slot: int = 0,
) -> dict[str, Any]:
    """Jointly select ONE matched `(slot, ref_id, seed)` per CF-40 `mp_id` using strictly reference-free signals.

    Guarantees:
      - `orig` and `cf` for each `mp_id` MUST share the exact same `(slot, ref_id, seed)`.
        Cross-slot, cross-speaker (`ref_id`), and cross-seed pairings are strictly rejected.
      - NEVER reads `score_counterfactual_pair` outputs, counterfactual F0 deltas, or paired Eval v2
        columns — all such fields are stripped on entry.
      - Also extracts the matched baseline slot (`baseline_slot`, default 0; lowest matched slot fallback)
        so single-take `(orig_0, cf_0)` is reported side-by-side vs matched-slot BoN.
    """
    by_mp: dict[str, dict[tuple[int | None, str, int | None], dict[str, dict[str, Any]]]] = {}
    mp_order: list[str] = []
    n_unparsed_rows = 0

    for raw_r in scored_rows:
        r = _strip_cf40_leakage_fields(raw_r)
        mp_id, side = _parse_cf40_mp_side(r)
        if not mp_id or side not in ("orig", "cf"):
            n_unparsed_rows += 1
            continue
        if mp_id not in by_mp:
            by_mp[mp_id] = {}
            mp_order.append(mp_id)
        mkey = _cf40_slot_match_key(r)
        slot_bucket = by_mp[mp_id].setdefault(mkey, {})
        # Keep first row per (mp_id, match_key, side) deterministically
        if side not in slot_bucket:
            slot_bucket[side] = r

    winners: list[dict[str, Any]] = []
    orig_wav_map: dict[str, str] = {}
    cf_wav_map: dict[str, str] = {}
    baseline_orig_wav_map: dict[str, str] = {}
    baseline_cf_wav_map: dict[str, str] = {}
    annotated_slots: list[dict[str, Any]] = []
    n_rejected_unmatched = n_unparsed_rows
    n_joint_hard_survived = 0
    n_soft_fallback = 0
    max_matched_slots = 0

    for mp_id in mp_order:
        buckets = by_mp[mp_id]
        matched_items: list[tuple[tuple[int | None, str, int | None], dict[str, Any], dict[str, Any]]] = []
        for mkey, sides in buckets.items():
            if "orig" in sides and "cf" in sides:
                matched_items.append((mkey, sides["orig"], sides["cf"]))
            else:
                n_rejected_unmatched += len(sides)

        if not matched_items:
            continue

        matched_items.sort(
            key=lambda item: (
                item[0][0] if item[0][0] is not None else 10**9,
                item[0][1],
                item[0][2] if item[0][2] is not None else 10**9,
            )
        )
        max_matched_slots = max(max_matched_slots, len(matched_items))

        # Baseline matched slot (exact `baseline_slot` if present, else lowest matched slot)
        base_item = next((it for it in matched_items if it[0][0] == int(baseline_slot)), matched_items[0])
        baseline_orig_wav_map[mp_id] = str(base_item[1].get("wav_path") or "")
        baseline_cf_wav_map[mp_id] = str(base_item[2].get("wav_path") or "")

        orig_rows = [it[1] for it in matched_items]
        cf_rows = [it[2] for it in matched_items]
        orig_cers = [float(r["cer_pct"]) for r in orig_rows if _is_finite(r.get("cer_pct"))]
        cf_cers = [float(r["cer_pct"]) for r in cf_rows if _is_finite(r.get("cer_pct"))]
        min_cer_orig = min(orig_cers) if orig_cers else None
        min_cer_cf = min(cf_cers) if cf_cers else None

        evals_orig = [evaluate_bo8_hard_gates(r, group_min_cer=min_cer_orig, gates=gates) for r in orig_rows]
        evals_cf = [evaluate_bo8_hard_gates(r, group_min_cer=min_cer_cf, gates=gates) for r in cf_rows]
        joint_hard_pass = [bool(eo["hard_gate_pass"] and ec["hard_gate_pass"]) for eo, ec in zip(evals_orig, evals_cf)]
        joint_soft_pen = [round(float(eo["soft_penalty"]) + float(ec["soft_penalty"]), 6) for eo, ec in zip(evals_orig, evals_cf)]
        joint_fail_cnt = [int(eo["hard_gate_failed_count"]) + int(ec["hard_gate_failed_count"]) for eo, ec in zip(evals_orig, evals_cf)]

        def _min_vf(ro: Mapping[str, Any], rc: Mapping[str, Any]) -> float | None:
            vo = _to_float_or_none(ro.get("voiced_frac"))
            vc = _to_float_or_none(rc.get("voiced_frac"))
            if vo is None or vc is None:
                return None
            return min(vo, vc)

        def _mean_cer(ro: Mapping[str, Any], rc: Mapping[str, Any]) -> float:
            co = _to_float_or_none(ro.get("cer_pct"))
            cc = _to_float_or_none(rc.get("cer_pct"))
            vals = [x for x in (co, cc) if x is not None]
            return float(np.mean(vals)) if vals else 999.0

        min_vfs = [_min_vf(ro, rc) for ro, rc in zip(orig_rows, cf_rows)]
        both_no_err = [
            (not str(ro.get("error") or "").strip()) and (not str(rc.get("error") or "").strip())
            for ro, rc in zip(orig_rows, cf_rows)
        ]
        both_voiced_ok = [
            bool(both_no_err[i] and min_vfs[i] is not None and float(min_vfs[i]) >= float(min_voiced_frac))
            for i in range(len(matched_items))
        ]

        eligible_idx = [i for i, ok in enumerate(joint_hard_pass) if ok]
        used_soft_fallback = len(eligible_idx) == 0
        if not used_soft_fallback:
            n_joint_hard_survived += 1
            pool_idx = eligible_idx
        else:
            n_soft_fallback += 1
            pool_idx = list(range(len(matched_items)))

        def _joint_scores_for(indices: Sequence[int]) -> dict[int, float]:
            sub_o = [orig_rows[i] for i in indices]
            sub_c = [cf_rows[i] for i in indices]
            rk_o = _compute_group_rank_scores(sub_o, weights=weights)
            rk_c = _compute_group_rank_scores(sub_c, weights=weights)
            vf_ranks = _rank_percentiles([min_vfs[i] for i in indices], higher_is_better=True)
            out_map: dict[int, float] = {}
            for pos, i in enumerate(indices):
                so = rk_o[pos]["bo8_composite_score"]
                sc = rk_c[pos]["bo8_composite_score"]
                vr = vf_ranks[pos]
                if vr is not None:
                    comp = 0.45 * so + 0.45 * sc + 0.10 * float(vr)
                else:
                    comp = 0.50 * so + 0.50 * sc
                out_map[i] = round(float(comp), 6)
            return out_map

        scores_full = _joint_scores_for(list(range(len(matched_items))))
        scores_pool = _joint_scores_for(pool_idx)

        if not used_soft_fallback:
            best_i = max(
                pool_idx,
                key=lambda i: (
                    scores_pool[i],
                    -_mean_cer(orig_rows[i], cf_rows[i]),
                    float(min_vfs[i]) if min_vfs[i] is not None else -1.0,
                    -(matched_items[i][0][0] if matched_items[i][0][0] is not None else 10**9),
                ),
            )
        else:
            best_i = min(
                pool_idx,
                key=lambda i: (
                    0 if both_no_err[i] else 1,
                    0 if both_voiced_ok[i] else 1,
                    joint_soft_pen[i],
                    joint_fail_cnt[i],
                    -scores_full[i],
                    matched_items[i][0][0] if matched_items[i][0][0] is not None else 10**9,
                ),
            )

        for i, (mkey, ro, rc) in enumerate(matched_items):
            slot_val, ref_val, seed_val = mkey
            rec = {
                "mp_id": mp_id,
                "slot": slot_val,
                "ref_id": ref_val,
                "seed": seed_val,
                "orig_job_id": str(ro.get("job_id") or ""),
                "cf_job_id": str(rc.get("job_id") or ""),
                "orig_wav": str(ro.get("wav_path") or ""),
                "cf_wav": str(rc.get("wav_path") or ""),
                "joint_hard_gate_pass": joint_hard_pass[i],
                "joint_failed_count": joint_fail_cnt[i],
                "joint_soft_penalty": joint_soft_pen[i],
                "min_voiced_frac": round(float(min_vfs[i]), 4) if min_vfs[i] is not None else None,
                "mean_cer_pct": round(_mean_cer(ro, rc), 4) if _mean_cer(ro, rc) < 999.0 else None,
                "joint_composite_score": scores_pool.get(i, scores_full[i]),
                "cf40_matched_slots": len(matched_items),
                "cf40_used_soft_fallback": used_soft_fallback,
                "cf40_selected": bool(i == best_i),
            }
            annotated_slots.append(rec)
            if i == best_i:
                winners.append({**rec, "orig": ro, "cf": rc})
                orig_wav_map[mp_id] = rec["orig_wav"]
                cf_wav_map[mp_id] = rec["cf_wav"]

    return {
        "n_pairs": len(mp_order),
        "n_matched_pairs": len(winners),
        "max_matched_slots": max_matched_slots,
        "n_rejected_unmatched_rows": n_rejected_unmatched,
        "n_joint_hard_survived": n_joint_hard_survived,
        "n_soft_fallback": n_soft_fallback,
        "winners": winners,
        "orig_wav_map": orig_wav_map,
        "cf_wav_map": cf_wav_map,
        "baseline_orig_wav_map": baseline_orig_wav_map,
        "baseline_cf_wav_map": baseline_cf_wav_map,
        "annotated_slots": annotated_slots,
    }


def score_cf40_pairs(
    cf_pairs: Sequence[Mapping[str, Any]],
    *,
    orig_wav_map: Mapping[str, str | Path],
    cf_wav_map: Mapping[str, str | Path],
    adaptive: bool = True,
) -> dict[str, Any]:
    """Score CF-40 counterfactual pairs reusing `wave2_toned_tts.score_counterfactual_pair`."""
    per_pair: list[dict[str, Any]] = []
    n_no_voiced_f0 = 0
    for pair in cf_pairs:
        pid = str(pair["id"])
        ow = orig_wav_map.get(pid)
        cw = cf_wav_map.get(pid)
        if not ow or not cw or not Path(ow).is_file() or not Path(cw).is_file():
            per_pair.append(
                {
                    "id": pid,
                    "category": pair.get("category", "unknown"),
                    "target_word": pair.get("target_word", ""),
                    "valid": False,
                    "reason": "missing_wav",
                    "signed_delta_f0_st": float("nan"),
                    "raw_delta_f0_st": float("nan"),
                    "carrier_delta_f0_st": float("nan"),
                    "flip_direction_correct": False,
                    "exceeds_threshold": False,
                }
            )
            continue

        yo, sro = sf.read(str(ow), dtype="float32", always_2d=False)
        yc, src = sf.read(str(cw), dtype="float32", always_2d=False)
        if yo.ndim > 1:
            yo = yo.mean(axis=1)
        if yc.ndim > 1:
            yc = yc.mean(axis=1)
        if int(src) != int(sro):
            yc = W2._resample_linear_or_scipy(yc, int(src), int(sro))

        sc = W2.score_counterfactual_pair(
            yo,
            yc,
            int(sro),
            flip_dirs=pair["flip_dirs"],
            target_frac_window=tuple(pair["target_frac_window"]) if pair.get("target_frac_window") else None,
            adaptive=adaptive,
        )
        if not sc.get("valid") and sc.get("reason") == "no_voiced_f0":
            n_no_voiced_f0 += 1
        per_pair.append(
            {
                "id": pid,
                "pair_group": pair.get("pair_group", ""),
                "category": pair.get("category", "unknown"),
                "target_word": pair.get("target_word", ""),
                **sc,
            }
        )

    agg = W2.aggregate_counterfactual_scores(per_pair)
    agg["no_voiced_f0_count"] = int(n_no_voiced_f0)
    agg["per_pair"] = per_pair
    return agg


# ---------------------------------------------------------------------------
# 7. Support Gate Verdict & 7 Ear-Check WAV Export
# ---------------------------------------------------------------------------
def _passes_support_criteria(
    metrics: Mapping[str, Any] | None,
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    th = dict(SUPPORT_GATE_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    if not metrics:
        return {
            "pass_tone": False,
            "pass_cer": False,
            "pass_tier4_clip_rate": False,
            "all_pass": False,
        }
    bacc = _to_float_or_none(metrics.get("tone_bacc_2class"))
    ur = _to_float_or_none(metrics.get("unit_r"))
    cer = _to_float_or_none(
        metrics.get("cer_pct") if metrics.get("cer_pct") is not None else metrics.get("cer_pct_mean")
    )
    t4_rate = _to_float_or_none(metrics.get("tier4_clip_all_pass_rate"))

    pass_tone = bool(
        (bacc is not None and bacc >= float(th["min_tone_bacc_2class"]))
        or (ur is not None and ur >= float(th["min_unit_r"]))
    )
    pass_cer = bool(cer is not None and cer <= float(th["max_cer_pct"]))
    pass_t4 = bool(t4_rate is not None and t4_rate >= float(th["min_tier4_clip_all_pass_rate"]))
    return {
        "pass_tone": pass_tone,
        "pass_cer": pass_cer,
        "pass_tier4_clip_rate": pass_t4,
        "all_pass": bool(pass_tone and pass_cer and pass_t4),
    }


def evaluate_support_gate(
    *,
    single_take_summary: Mapping[str, Any] | None,
    ref_free_bo8_summary: Mapping[str, Any] | None,
    oracle_bo8_summary: Mapping[str, Any] | None,
    cf40_single_summary: Mapping[str, Any] | None = None,
    cf40_bon_summary: Mapping[str, Any] | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Classify Step 3.0 outcome into `STRONG_SUPPORT`, `ORACLE_ONLY_SUPPORT`, or `NO_SUPPORT`."""
    rf_checks = _passes_support_criteria(ref_free_bo8_summary, thresholds=thresholds)
    ora_checks = _passes_support_criteria(oracle_bo8_summary, thresholds=thresholds)

    if rf_checks["all_pass"]:
        verdict = "STRONG_SUPPORT"
        recommendation = (
            "Proceed to Stage 3.1 Verifier-RAFT (BoN-SFT) on saved (8, T) Higgs tokens + "
            "Stage 3.2 Amos Ear-Guided VRPO-APO-zero after Amos confirms the 7 matched ear-check WAVs."
        )
    elif ora_checks["all_pass"]:
        verdict = "ORACLE_ONLY_SUPPORT"
        recommendation = (
            "Latent support exists in arm_d_v3_adapt400_s300, but the reference-free selector missed it. "
            "Upgrade/calibrate selector weights or train Twi-VoiceJudge on Amos's ratings before RL."
        )
    else:
        verdict = "NO_SUPPORT"
        recommendation = (
            "Even Oracle Bo8 failed to clear all Step 3.0 support thresholds. "
            "Revisit SFT data, reference pool, or backbone before spending RL training CU."
        )

    def _delta_vs_arm_d(m: Mapping[str, Any] | None) -> dict[str, float | None]:
        if not m:
            return {}
        cer_val = _to_float_or_none(m.get("cer_pct") if m.get("cer_pct") is not None else m.get("cer_pct_mean"))
        bacc_val = _to_float_or_none(m.get("tone_bacc_2class"))
        ur_val = _to_float_or_none(m.get("unit_r"))
        hnr_val = _to_float_or_none(m.get("hnr_db"))
        t4_val = _to_float_or_none(m.get("tier4_clip_all_pass_rate"))
        return {
            "delta_tone_bacc_2class": round(bacc_val - ARM_D_S300_BASELINE["tone_bacc_2class"], 4) if bacc_val is not None else None,
            "delta_unit_r": round(ur_val - ARM_D_S300_BASELINE["unit_r"], 4) if ur_val is not None else None,
            "delta_cer_pct": round(cer_val - ARM_D_S300_BASELINE["cer_pct"], 4) if cer_val is not None else None,
            "delta_hnr_db": round(hnr_val - ARM_D_S300_BASELINE["hnr_db"], 4) if hnr_val is not None else None,
            "delta_tier4_clip_all_pass_rate": round(t4_val - ARM_D_S300_BASELINE["tier4_clip_all_pass_rate"], 4) if t4_val is not None else None,
        }

    return {
        "verdict": verdict,
        "recommendation": recommendation,
        "thresholds": dict(thresholds or SUPPORT_GATE_THRESHOLDS),
        "arm_d_s300_baseline": dict(ARM_D_S300_BASELINE),
        "ref_free_bo8_checks": rf_checks,
        "oracle_bo8_checks": ora_checks,
        "single_take_vs_arm_d": _delta_vs_arm_d(single_take_summary),
        "ref_free_bo8_vs_arm_d": _delta_vs_arm_d(ref_free_bo8_summary),
        "oracle_bo8_vs_arm_d": _delta_vs_arm_d(oracle_bo8_summary),
        "single_take": dict(single_take_summary) if single_take_summary else None,
        "ref_free_bo8": dict(ref_free_bo8_summary) if ref_free_bo8_summary else None,
        "oracle_bo8": dict(oracle_bo8_summary) if oracle_bo8_summary else None,
        "cf40_single_take": (
            {k: v for k, v in cf40_single_summary.items() if k != "per_pair"}
            if cf40_single_summary
            else None
        ),
        "cf40_bon": (
            {k: v for k, v in cf40_bon_summary.items() if k != "per_pair"}
            if cf40_bon_summary
            else None
        ),
    }


def export_step30_ear_check_wavs(
    bo8_winners: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    *,
    single_take_rows: Sequence[Mapping[str, Any]] | None = None,
    ear_ks: Sequence[int] = EAR_CHECK_KS_STEP30,
) -> dict[str, Any]:
    """Export all 7 matched ear-check WAVs (`k100, k106, k172, k182, k189, k124, k011`) atomically."""
    ear_root = Path(out_dir)
    ear_root.mkdir(parents=True, exist_ok=True)

    def _row_k(r: Mapping[str, Any]) -> int | None:
        if r.get("k") is not None:
            return int(r["k"])
        m = re.search(r"k(\d+)", str(r.get("prompt_id") or ""))
        return int(m.group(1)) if m else None

    bo8_by_k = {_row_k(r): r for r in bo8_winners if _row_k(r) is not None}
    st_by_k = {_row_k(r): r for r in (single_take_rows or []) if _row_k(r) is not None}

    exported_bo8: list[str] = []
    exported_single: list[str] = []
    missing_bo8: list[int] = []
    manifest_files: list[dict[str, Any]] = []

    for k in ear_ks:
        k_int = int(k)
        wrow = bo8_by_k.get(k_int)
        if wrow and Path(str(wrow.get("wav_path") or "")).is_file():
            dst = ear_root / f"k{k_int:03d}_step30_bo8.wav"
            W2.copy_file_atomic(Path(str(wrow["wav_path"])), dst)
            exported_bo8.append(dst.name)
            manifest_files.append(
                {
                    "k": k_int,
                    "arm": "step30_ref_free_bo8",
                    "job_id": wrow.get("job_id"),
                    "ref_id": wrow.get("ref_id"),
                    "slot": wrow.get("slot"),
                    "wav": str(dst),
                }
            )
        else:
            missing_bo8.append(k_int)

        srow = st_by_k.get(k_int)
        if srow and Path(str(srow.get("wav_path") or "")).is_file():
            dst_s = ear_root / f"k{k_int:03d}_step30_single.wav"
            W2.copy_file_atomic(Path(str(srow["wav_path"])), dst_s)
            exported_single.append(dst_s.name)
            manifest_files.append(
                {
                    "k": k_int,
                    "arm": "step30_single_take",
                    "job_id": srow.get("job_id"),
                    "ref_id": srow.get("ref_id"),
                    "slot": srow.get("slot"),
                    "wav": str(dst_s),
                }
            )

    manifest = {
        "ear_check_ks": [int(k) for k in ear_ks],
        "exported_bo8": exported_bo8,
        "exported_single_take": exported_single,
        "missing_bo8_ks": missing_bo8,
        "files": manifest_files,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    W2.write_json_atomic(ear_root / "ear_test_manifest.json", manifest)
    return manifest


def format_step30_summary_md(summary: Mapping[str, Any]) -> str:
    """Format `step30_summary.json` into a clean dashboard Markdown report."""
    gate = summary.get("support_gate") or {}
    arm_d = gate.get("arm_d_s300_baseline") or ARM_D_S300_BASELINE
    st = gate.get("single_take") or {}
    rf = gate.get("ref_free_bo8") or {}
    ora = gate.get("oracle_bo8") or {}

    def _f(val: Any, fmt: str = ".4f", suf: str = "") -> str:
        fv = _to_float_or_none(val)
        return f"{fv:{fmt}}{suf}" if fv is not None else "—"

    def _cer_val(d: Mapping[str, Any]) -> Any:
        c = d.get("cer_pct")
        if c is not None and _is_finite(c):
            return c
        return d.get("cer_pct_mean")

    lines = [
        f"# Stage 3 Wave 3 Step 3.0 — Best-of-8 Support Gate Summary: **{gate.get('verdict', 'UNKNOWN')}**",
        "",
        f"> {gate.get('recommendation', '')}",
        "",
        "## Eval-30 Comparison vs Arm D `s300` Baseline",
        "",
        "| Metric | Arm D `s300` | Step 3.0 Single-Take | Step 3.0 Ref-Free Bo8 | Oracle Bo8 (Diag) |",
        "|---|---:|---:|---:|---:|",
        f"| `tone_bacc_2class` | {_f(arm_d.get('tone_bacc_2class'))} | {_f(st.get('tone_bacc_2class'))} | **{_f(rf.get('tone_bacc_2class'))}** | {_f(ora.get('tone_bacc_2class'))} |",
        f"| `unit_r` | {_f(arm_d.get('unit_r'))} | {_f(st.get('unit_r'))} | **{_f(rf.get('unit_r'))}** | {_f(ora.get('unit_r'))} |",
        f"| Griot `CER` | {_f(arm_d.get('cer_pct'), '.2f', '%')} | {_f(_cer_val(st), '.2f', '%')} | **{_f(_cer_val(rf), '.2f', '%')}** | {_f(_cer_val(ora), '.2f', '%')} |",
        f"| `hnr_db` | {_f(arm_d.get('hnr_db'), '.2f', ' dB')} | {_f(st.get('hnr_db'), '.2f', ' dB')} | **{_f(rf.get('hnr_db'), '.2f', ' dB')}** | {_f(ora.get('hnr_db'), '.2f', ' dB')} |",
        f"| `pitch_glitch_rate` | {_f(arm_d.get('pitch_glitch_rate'), '.5f')} | {_f(st.get('pitch_glitch_rate'), '.5f')} | **{_f(rf.get('pitch_glitch_rate'), '.5f')}** | {_f(ora.get('pitch_glitch_rate'), '.5f')} |",
        f"| Per-clip Tier-4 6/6 Pass | {_f(arm_d.get('tier4_clip_all_pass_rate', 0.10) * 100.0, '.1f', '%')} | {_f((st.get('tier4_clip_all_pass_rate') or 0.0) * 100.0 if st.get('tier4_clip_all_pass_rate') is not None else None, '.1f', '%')} | **{_f((rf.get('tier4_clip_all_pass_rate') or 0.0) * 100.0 if rf.get('tier4_clip_all_pass_rate') is not None else None, '.1f', '%')}** | {_f((ora.get('tier4_clip_all_pass_rate') or 0.0) * 100.0 if ora.get('tier4_clip_all_pass_rate') is not None else None, '.1f', '%')} |",
        "",
    ]

    cf_s = gate.get("cf40_single_take")
    cf_b = gate.get("cf40_bon")
    if cf_s or cf_b:
        lines.extend(
            [
                "## CF-40 Counterfactual Tone-Swap Results",
                "",
                "| Condition | Valid / Total | `no_voiced_f0` | Flip Acc | Mean Signed ΔF0 | p-value |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Arm D `s300` baseline | 36 / 40 | 4 | 72.2% | — | — |",
            ]
        )
        for lbl, cdoc in (("Step 3.0 Single-Take", cf_s), ("Step 3.0 BoN", cf_b)):
            if cdoc:
                fa = cdoc.get("flip_accuracy")
                lines.append(
                    f"| {lbl} | {cdoc.get('n_pairs_valid')}/{cdoc.get('n_pairs_total')} | "
                    f"{cdoc.get('no_voiced_f0_count', 0)} | "
                    f"{_f(fa * 100.0 if fa is not None else None, '.1f', '%')} | "
                    f"{_f(cdoc.get('mean_signed_delta_f0_st'), '+.2f', ' st')} | "
                    f"{_f(cdoc.get('p_value'), '.4g')} |"
                )
        lines.append("")

    active = summary.get("active_scorers") or {}
    lines.append(f"**Active scorers:** `{json.dumps(active, sort_keys=True)}`")
    lines.append("")
    return "\n".join(lines)


def _write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 8. High-Level CLI Entrypoints
# ---------------------------------------------------------------------------
def _load_manifest(path: Path | str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return list(raw.get("jobs") or []), {str(k): dict(v) for k, v in (raw.get("refs") or {}).items()}
    if isinstance(raw, list):
        return [dict(x) for x in raw], {}
    raise ValueError(f"Unsupported manifest structure: {path}")


def run_eval30_corpus_griot_asr(
    rows: Sequence[Mapping[str, Any]],
    sentences: list[dict[str, Any]],
    out_dir: Path,
    scorer_bundle: SingleLoadScorerBundle,
) -> dict[str, Any] | None:
    """Copy/link Eval-30 candidate WAVs into a staging dir and invoke `B.score_asr_griot(..., transcribe_fn=...)`."""
    if not scorer_bundle.active_scorers.get("griot_asr"):
        return None
    stage_wavs = out_dir / "_asr_stage_wavs"
    stage_wavs.mkdir(parents=True, exist_ok=True)
    # Clear any stale WAVs from prior runs before re-staging
    for stale_wav in stage_wavs.glob("*.wav"):
        stale_wav.unlink(missing_ok=True)
    for r in rows:
        k_val = r.get("k")
        if k_val is None:
            m = re.search(r"k(\d+)", str(r.get("prompt_id") or r.get("id") or ""))
            k_val = int(m.group(1)) if m else None
        if k_val is None:
            continue
        src = Path(str(r.get("wav_path") or r.get("cand_wav") or ""))
        if src.is_file():
            W2.copy_file_atomic(src, stage_wavs / f"{int(k_val):03d}.wav")

    return B.score_asr_griot(
        sentences=sentences,
        cand_wav_dir=stage_wavs,
        cond_out_dir=out_dir,
        device=scorer_bundle.device,
        transcribe_fn=scorer_bundle.transcribe_griot,
    )


def _cmd_score_sweep(args: argparse.Namespace) -> int:
    jobs, refs = _load_manifest(args.manifest)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = SingleLoadScorerBundle(
        device=args.device,
        griot_dir=args.griot_dir,
        secondary_asr=args.secondary_asr,
        enable_audiobox=not args.no_audiobox,
        enable_wavlm_sv=not args.no_wavlm_sv,
        enable_utmosv2=bool(args.enable_utmosv2),
    )
    try:
        scored = score_candidate_batch(jobs, refs, scorer_bundle=bundle)
        ranked = summarize_sweep_groups(scored, sweep_key=args.sweep_key)
        _write_rows_csv(out_dir / "sweep_per_clip.csv", scored)
        payload = {
            "sweep_key": args.sweep_key,
            "n_clips": len(scored),
            "active_scorers": bundle.active_scorers,
            "secondary_asr_active": bundle.secondary_asr_active,
            "scorer_errors": bundle.scorer_errors,
            "ranked_groups": ranked,
            "top_1": ranked[0][args.sweep_key] if ranked else None,
            "top_2": [r[args.sweep_key] for r in ranked[:2]],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        W2.write_json_atomic(out_dir / "sweep_summary.json", payload)
        print(json.dumps({"top_2": payload["top_2"], "active_scorers": bundle.active_scorers}, indent=2), flush=True)
    finally:
        bundle.close()
    return 0


def _cmd_score_bo8(args: argparse.Namespace) -> int:
    jobs, refs = _load_manifest(args.manifest)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = SingleLoadScorerBundle(
        device=args.device,
        griot_dir=args.griot_dir,
        secondary_asr=args.secondary_asr,
        enable_audiobox=not args.no_audiobox,
        enable_wavlm_sv=not args.no_wavlm_sv,
        enable_utmosv2=bool(args.enable_utmosv2),
    )
    try:
        scored = score_candidate_batch(jobs, refs, scorer_bundle=bundle)
        bo8_sel = select_bo8_winners(scored, group_key="prompt_id")
        _write_rows_csv(out_dir / "bo8_all_candidates.csv", bo8_sel["annotated_candidates"])
        _write_rows_csv(out_dir / "bo8_winners.csv", bo8_sel["winners"])

        # Single-take baseline rows (matching --baseline-slot, default slot 0/1)
        by_prompt: dict[str, list[dict[str, Any]]] = {}
        for r in bo8_sel["annotated_candidates"]:
            by_prompt.setdefault(str(r["prompt_id"]), []).append(r)
        single_take_rows: list[dict[str, Any]] = []
        for pid, grp in by_prompt.items():
            matched = [r for r in grp if r.get("slot") == args.baseline_slot]
            single_take_rows.append(matched[0] if matched else grp[0])

        # Post-hoc paired Eval-30 (if real parquet or real dir supplied)
        sentences = G.load_sentences(Path(args.sentences)) if args.sentences and Path(args.sentences).is_file() else []
        real_audio_map: dict[int, bytes | Path] = {}
        if sentences and (args.real_parquet or args.real_dir):
            real_audio_map = G.load_real_audio_map(
                sentences,
                real_parquet=Path(args.real_parquet) if args.real_parquet else None,
                real_dir=Path(args.real_dir) if args.real_dir else None,
            )

        single_eval_summary: dict[str, Any] | None = None
        bo8_eval_summary: dict[str, Any] | None = None
        oracle_eval_summary: dict[str, Any] | None = None

        if real_audio_map:
            st_clips, single_eval_summary = _score_paired_eval30_rows(
                single_take_rows, real_audio_map, set_name="step30_single_take"
            )
            bo8_clips, bo8_eval_summary = _score_paired_eval30_rows(
                bo8_sel["winners"], real_audio_map, set_name="step30_ref_free_bo8"
            )
            ora_clips, oracle_eval_summary = select_oracle_bo8_upper_bound(
                bo8_sel["annotated_candidates"], real_audio_map
            )
            _write_rows_csv(out_dir / "eval30_single_take_per_clip.csv", st_clips)
            _write_rows_csv(out_dir / "eval30_ref_free_bo8_per_clip.csv", bo8_clips)
            _write_rows_csv(out_dir / "eval30_oracle_bo8_per_clip.csv", ora_clips)

            # Corpus-level Griot ASR summary via stage3_bakeoff.score_asr_griot(..., transcribe_fn=...)
            if sentences and bundle.active_scorers.get("griot_asr"):
                st_asr = run_eval30_corpus_griot_asr(single_take_rows, sentences, out_dir / "asr_single_take", bundle)
                bo8_asr = run_eval30_corpus_griot_asr(bo8_sel["winners"], sentences, out_dir / "asr_ref_free_bo8", bundle)
                ora_asr = run_eval30_corpus_griot_asr(ora_clips, sentences, out_dir / "asr_oracle_bo8", bundle)
                if st_asr and st_asr.get("cer_pct") is not None:
                    single_eval_summary["cer_pct"] = st_asr["cer_pct"]
                    single_eval_summary["wer_pct"] = st_asr.get("wer_pct")
                if bo8_asr and bo8_asr.get("cer_pct") is not None:
                    bo8_eval_summary["cer_pct"] = bo8_asr["cer_pct"]
                    bo8_eval_summary["wer_pct"] = bo8_asr.get("wer_pct")
                if ora_asr and ora_asr.get("cer_pct") is not None:
                    oracle_eval_summary["cer_pct"] = ora_asr["cer_pct"]
                    oracle_eval_summary["wer_pct"] = ora_asr.get("wer_pct")

        # Optional CF-40 summaries passed in from Phase 4
        cf_single_sum = W2._load_json_if_exists(Path(args.cf40_single_json)) if args.cf40_single_json else None
        cf_bon_sum = W2._load_json_if_exists(Path(args.cf40_bon_json)) if args.cf40_bon_json else None

        support_gate = evaluate_support_gate(
            single_take_summary=single_eval_summary,
            ref_free_bo8_summary=bo8_eval_summary,
            oracle_bo8_summary=oracle_eval_summary,
            cf40_single_summary=cf_single_sum,
            cf40_bon_summary=cf_bon_sum,
        )

        ear_dir = Path(args.ear_test_out_dir) if args.ear_test_out_dir else (out_dir / "ear_test_wavs")
        ear_manifest = export_step30_ear_check_wavs(
            bo8_sel["winners"],
            ear_dir,
            single_take_rows=single_take_rows,
        )

        summary = {
            "n_candidates": len(scored),
            "n_prompts": bo8_sel["n_groups"],
            "bo8_hard_survival_rate": bo8_sel["hard_survival_rate"],
            "bo8_n_hard_survived_groups": bo8_sel["n_hard_survived_groups"],
            "bo8_n_soft_fallback_groups": bo8_sel["n_soft_fallback_groups"],
            "active_scorers": bundle.active_scorers,
            "secondary_asr_active": bundle.secondary_asr_active,
            "scorer_errors": bundle.scorer_errors,
            "support_gate": support_gate,
            "ear_test_manifest": ear_manifest,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        W2.write_json_atomic(out_dir / "step30_summary.json", summary)
        W2.write_text_atomic(out_dir / "step30_summary.md", format_step30_summary_md(summary))
        print(
            json.dumps(
                {
                    "verdict": support_gate["verdict"],
                    "bo8_hard_survival_rate": bo8_sel["hard_survival_rate"],
                    "active_scorers": bundle.active_scorers,
                    "ear_exported_bo8": len(ear_manifest["exported_bo8"]),
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        bundle.close()
    return 0


def _cmd_score_cf40(args: argparse.Namespace) -> int:
    cf_pairs_doc = json.loads(Path(args.cf_prompts).read_text(encoding="utf-8"))
    cf_pairs = cf_pairs_doc["pairs"] if isinstance(cf_pairs_doc, dict) and "pairs" in cf_pairs_doc else cf_pairs_doc
    jobs, refs = _load_manifest(args.manifest)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = SingleLoadScorerBundle(
        device=args.device,
        griot_dir=args.griot_dir,
        secondary_asr=args.secondary_asr,
        enable_audiobox=not args.no_audiobox,
        enable_wavlm_sv=not args.no_wavlm_sv,
        enable_utmosv2=bool(args.enable_utmosv2),
    )
    try:
        scored = score_candidate_batch(jobs, refs, scorer_bundle=bundle)
        _write_rows_csv(out_dir / "cf40_all_candidates.csv", scored)

        # Jointly match (slot, ref_id, seed) per mp_id for BOTH baseline slot 0 and matched-slot BoN
        sel = select_cf40_matched_slot_winners(scored, baseline_slot=0)
        _write_rows_csv(out_dir / "cf40_matched_slots.csv", sel["annotated_slots"])
        max_k = int(sel["max_matched_slots"])

        cf_single = score_cf40_pairs(
            cf_pairs,
            orig_wav_map=sel["baseline_orig_wav_map"],
            cf_wav_map=sel["baseline_cf_wav_map"],
        )
        cf_single["selection_mode"] = "matched_baseline_slot0"
        cf_single["n_rejected_unmatched_rows"] = int(sel["n_rejected_unmatched_rows"])
        W2.write_json_atomic(out_dir / "cf40_single_summary.json", cf_single)

        cf_bon: dict[str, Any] | None = None
        if max_k > 1:
            cf_bon = score_cf40_pairs(
                cf_pairs,
                orig_wav_map=sel["orig_wav_map"],
                cf_wav_map=sel["cf_wav_map"],
            )
            cf_bon["selection_mode"] = "matched_slot_joint_reference_free"
            cf_bon["n_matched_pairs"] = int(sel["n_matched_pairs"])
            cf_bon["n_joint_hard_survived"] = int(sel["n_joint_hard_survived"])
            cf_bon["n_soft_fallback"] = int(sel["n_soft_fallback"])
            cf_bon["n_rejected_unmatched_rows"] = int(sel["n_rejected_unmatched_rows"])
            W2.write_json_atomic(out_dir / "cf40_bon_summary.json", cf_bon)

        print(
            json.dumps(
                {
                    "max_k": max_k,
                    "n_matched_pairs": sel["n_matched_pairs"],
                    "n_rejected_unmatched_rows": sel["n_rejected_unmatched_rows"],
                    "single_flip_acc": cf_single.get("flip_accuracy"),
                    "single_no_voiced_f0": cf_single.get("no_voiced_f0_count"),
                    "bon_flip_acc": cf_bon.get("flip_accuracy") if cf_bon else None,
                    "bon_no_voiced_f0": cf_bon.get("no_voiced_f0_count") if cf_bon else None,
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        bundle.close()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 3 Step 3.0 single-load batch scorer & Bo8 selector")
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--manifest", required=True)
        sp.add_argument("--out-dir", required=True)
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--griot-dir", default=None)
        sp.add_argument("--secondary-asr", default="none", choices=("mms", "none"))
        sp.add_argument("--no-audiobox", action="store_true")
        sp.add_argument("--no-wavlm-sv", action="store_true")
        sp.add_argument("--enable-utmosv2", action="store_true")

    sp_sw = sub.add_parser("score-sweep", help="Score Phase 1 Ref Sweep or Phase 2 Knob Sweep")
    _add_common(sp_sw)
    sp_sw.add_argument("--sweep-key", default="ref_id", choices=("ref_id", "preset"))
    sp_sw.set_defaults(func=_cmd_score_sweep)

    sp_bo = sub.add_parser("score-bo8", help="Score Eval-30 Bo8 candidates, run selector & Support Gate")
    _add_common(sp_bo)
    sp_bo.add_argument("--sentences", default=str(G.DEFAULT_SENTENCES))
    sp_bo.add_argument("--real-parquet", default=None)
    sp_bo.add_argument("--real-dir", default=None)
    sp_bo.add_argument("--baseline-slot", type=int, default=0)
    sp_bo.add_argument("--cf40-single-json", default=None)
    sp_bo.add_argument("--cf40-bon-json", default=None)
    sp_bo.add_argument("--ear-test-out-dir", default=None)
    sp_bo.set_defaults(func=_cmd_score_bo8)

    sp_cf = sub.add_parser("score-cf40", help="Score Phase 4 CF-40 single-take & optional BoN")
    _add_common(sp_cf)
    sp_cf.add_argument("--cf-prompts", required=True)
    sp_cf.set_defaults(func=_cmd_score_cf40)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
