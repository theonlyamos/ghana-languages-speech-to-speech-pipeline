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
import copy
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
    "tail_char_cer_18_max": 45.0,
    "max_bigram_repeat_excess_max": 1,
    "pitch_glitch_rate_max": 0.0040,
    "octave_jump_count_max": 0,
    "hnr_db_min": 13.0,
    "spectral_slope_range": (-7.5, -5.0),
    "tail_max_20ms_drop_db_max": 25.0,
    "artic_rate_range": (4.2, 5.5),
    "rf_range_st_range": (11.0, 15.5),
    "rf_resid_sd_range": (3.2, 4.5),
    "voiced_frac_min": 0.45,
}

SHORT_UTT_MAX_WORDS: int = 10

CF40_SHORT_UTT_GATES: dict[str, Any] = {
    **BO8_HARD_GATES,
    "cer_abs_max": 15.0,
    "cer_rel_margin": 5.0,
    "len_ratio_range": (0.70, 1.30),
    "pitch_glitch_rate_max": 0.0050,
    "spectral_slope_range": (-7.5, -4.5),
    "artic_rate_range": (3.0, 6.0),
    "rf_range_st_range": (9.5, 17.0),
    "rf_resid_sd_range": (2.0, 5.0),
}

RAFT_HIGH_YIELD_GATES: dict[str, Any] = {
    **BO8_HARD_GATES,
    "pitch_glitch_rate_max": 0.0055,
}

BO8_RANK_WEIGHTS: dict[str, float] = {
    "asr": 0.25,
    "commanded_tone": 0.30,
    "voice_quality_sv": 0.25,
    "pacing": 0.20,
}

DEFAULT_SOFT_PENALTY_WEIGHT: float = 0.12

STEP30_REF_FREE_BO8_BASELINE: dict[str, Any] = {
    "label": "Step 3.0 Ref-Free Bo8 (v1 selector, arm_d_v3_adapt400_s300)",
    "tone_bacc_2class": 0.7110,
    "asante_24_tone_bacc_2class": 0.7268,
    "unit_r": 0.4684,
    "cer_pct": 7.33,
    "tier4_on_means_pass": 6,
    "tier4_clip_all_pass_rate": 0.50,
    "pitch_glitch_rate": 0.002724,
    "hnr_db": 15.8708,
    "octave_jump_total": 2,
    "cf40_flip_accuracy": 0.80,
    "cf40_valid_pairs": 40,
    "cf40_total_pairs": 40,
    "cf40_no_voiced_f0": 0,
}

STEP31_PROMOTION_GATES: dict[str, Any] = {
    "min_tone_bacc_2class": 0.720,
    "min_asante_24_tone_bacc_2class": 0.725,
    "min_unit_r": 0.485,
    "max_cer_pct": 8.5,
    "min_tier4_on_means_pass": 6,
    "min_tier4_clip_all_pass_rate": 0.35,
    "max_pitch_glitch_rate": 0.0035,
    "min_hnr_db": 15.5,
    "max_octave_jump_total": 5,
    "min_cf40_flip_accuracy": 0.80,
    "max_cf40_no_voiced_f0": 0,
}

_VALID_RANGE_GATE_KEYS: frozenset[str] = frozenset(
    {
        "len_ratio_range",
        "spectral_slope_range",
        "artic_rate_range",
        "rf_range_st_range",
        "rf_resid_sd_range",
    }
)
_VALID_SCALAR_GATE_KEYS: frozenset[str] = frozenset(
    {
        "cer_abs_max",
        "cer_rel_margin",
        "tail_char_cer_18_max",
        "last_3_word_recall_min",
        "max_bigram_repeat_excess_max",
        "pitch_glitch_rate_max",
        "octave_jump_count_max",
        "hnr_db_min",
        "tail_max_20ms_drop_db_max",
        "voiced_frac_min",
    }
)
_VALID_GATE_KEYS: frozenset[str] = _VALID_RANGE_GATE_KEYS | _VALID_SCALAR_GATE_KEYS
_VALID_WEIGHT_KEYS: frozenset[str] = frozenset(BO8_RANK_WEIGHTS.keys())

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
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def compute_tail_char_cer(ref_text: str, hyp_text: str, *, n_chars: int = 18) -> float:
    """Space-stripped normalized Levenshtein CER (%) on the last `n_chars` of normalized
    `ref_text` vs the best-matching suffix window `[L-5, L+5]` of normalized `hyp_text`."""
    rn = re.sub(r"[\s']+", "", ASR.normalize(W2.strip_surface_tones(str(ref_text or ""))))
    hn = re.sub(r"[\s']+", "", ASR.normalize(W2.strip_surface_tones(str(hyp_text or ""))))
    if not rn:
        return 0.0
    rtail = rn[-min(max(1, int(n_chars)), len(rn)) :]
    if not hn:
        return 100.0
    L = len(rtail)
    lo = max(1, min(len(hn), L - 5))
    hi = min(len(hn), L + 5)
    best = min(_levenshtein(rtail, hn[-k:]) for k in range(lo, hi + 1))
    return round(100.0 * float(best) / float(L), 4)


def compute_asr_completeness_metrics(ref_text: str, hyp_text: str) -> dict[str, Any]:
    """Compute opening drop, len_ratio, tail_char_cer_18, last_3_word_recall, and max_bigram_repeat_excess."""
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
        "tail_char_cer_18": compute_tail_char_cer(ref_text, hyp_text, n_chars=18),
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
                "tail_char_cer_18": float("nan"),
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


def _row_tail_char_cer_18(row: Mapping[str, Any]) -> float | None:
    """Return `tail_char_cer_18` from row, or compute lazily from text + `hyp_griot` if present."""
    v = _to_float_or_none(row.get("tail_char_cer_18"))
    if v is not None:
        return v
    ref_t = row.get("untoned_text") or row.get("text")
    if ref_t and "hyp_griot" in row and row.get("hyp_griot") is not None:
        return compute_tail_char_cer(str(ref_t), str(row.get("hyp_griot") or ""), n_chars=18)
    return None


def _row_ref_word_count(row: Mapping[str, Any]) -> int | None:
    v = _to_float_or_none(row.get("ref_word_count"))
    if v is not None and v > 0:
        return int(round(v))
    ref_t = row.get("untoned_text") or row.get("text")
    if ref_t:
        wc = len(_norm_words(str(ref_t)))
        return wc if wc > 0 else None
    return None


def _is_catastrophic_defect(
    row: Mapping[str, Any],
    *,
    gates: Mapping[str, Any] | None = None,
) -> bool:
    eff_g = {**BO8_HARD_GATES, **gates} if gates is not None else BO8_HARD_GATES
    tcer_lim = _to_float_or_none(eff_g.get("tail_char_cer_18_max"))
    bg_lim = _to_float_or_none(eff_g.get("max_bigram_repeat_excess_max"))
    tcer = _row_tail_char_cer_18(row)
    bg = _to_float_or_none(row.get("max_bigram_repeat_excess"))
    return bool(
        (tcer_lim is not None and tcer is not None and tcer > tcer_lim)
        or (bg_lim is not None and bg is not None and bg > bg_lim)
    )


def _validate_gate_dict(raw_gates: Mapping[str, Any], base_gates: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    out = dict(base_gates)
    for k, v in raw_gates.items():
        if k in FORBIDDEN_PAIRED_EVAL_COLS or k in FORBIDDEN_CF40_PAIR_COLS:
            raise ValueError(f"{label}: forbidden anti-leakage key {k!r}")
        if k not in _VALID_GATE_KEYS:
            raise ValueError(f"{label}: unknown gate key {k!r}")
        if v is None:
            out[k] = None
            continue
        if k in _VALID_RANGE_GATE_KEYS:
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                raise ValueError(f"{label}.{k}: expected 2-element [lo, hi] range, got {v!r}")
            lo, hi = _to_float_or_none(v[0]), _to_float_or_none(v[1])
            if lo is None or hi is None or lo > hi:
                raise ValueError(f"{label}.{k}: invalid finite range {v!r}")
            out[k] = (float(lo), float(hi))
        else:
            fv = _to_float_or_none(v)
            if fv is None:
                raise ValueError(f"{label}.{k}: expected finite number, got {v!r}")
            out[k] = int(fv) if k in ("max_bigram_repeat_excess_max", "octave_jump_count_max") and float(fv).is_integer() else float(fv)
    return out


def load_selector_config(
    path: Path | str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], float]:
    """Load and validate a pluggable JSON selector config file.

    Returns `(gates, short_gates, weights, soft_penalty_weight)`.
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Selector config {p} must be a JSON object")

    raw_gates = raw.get("gates") if "gates" in raw else raw.get("bo8_hard_gates")
    raw_short = raw.get("short_gates") if "short_gates" in raw else raw.get("cf40_short_utt_gates")
    raw_weights = raw.get("weights") if "weights" in raw else raw.get("bo8_rank_weights")
    raw_spw = raw.get("soft_penalty_weight", DEFAULT_SOFT_PENALTY_WEIGHT)

    gates = dict(BO8_HARD_GATES)
    if raw_gates is not None:
        if not isinstance(raw_gates, Mapping):
            raise ValueError("selector config 'gates' must be a JSON object")
        gates = _validate_gate_dict(raw_gates, BO8_HARD_GATES, label="gates")

    short_gates = dict(CF40_SHORT_UTT_GATES)
    if raw_short is not None:
        if not isinstance(raw_short, Mapping):
            raise ValueError("selector config 'short_gates' must be a JSON object")
        short_gates = _validate_gate_dict(raw_short, CF40_SHORT_UTT_GATES, label="short_gates")

    weights = dict(BO8_RANK_WEIGHTS)
    if raw_weights is not None:
        if not isinstance(raw_weights, Mapping):
            raise ValueError("selector config 'weights' must be a JSON object")
        for k, v in raw_weights.items():
            if k not in _VALID_WEIGHT_KEYS:
                raise ValueError(f"weights: unknown axis key {k!r} (allowed: {sorted(_VALID_WEIGHT_KEYS)})")
            fv = _to_float_or_none(v)
            if fv is None or fv < 0.0:
                raise ValueError(f"weights.{k}: expected finite non-negative float, got {v!r}")
            weights[k] = float(fv)
        if sum(weights.values()) <= 0.0:
            raise ValueError("weights: sum of axis weights must be > 0")

    spw = _to_float_or_none(raw_spw)
    if spw is None or spw < 0.0:
        raise ValueError(f"soft_penalty_weight: expected finite non-negative float, got {raw_spw!r}")

    return gates, short_gates, weights, float(spw)


def evaluate_bo8_hard_gates(
    row: Mapping[str, Any],
    *,
    group_min_cer: float | None = None,
    gates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all reference-free hard eligibility gates and soft-penalty violation distance."""
    r = _strip_paired_eval_fields(row)
    g = dict(BO8_HARD_GATES)
    if gates:
        g.update(gates)

    failed: list[str] = []
    soft_penalty = 0.0

    def _check_max(key: str, limit: Any, scale: float, *, val_override: float | None = None, use_override: bool = False) -> None:
        nonlocal soft_penalty
        if limit is None:
            return
        lim_f = float(limit)
        v = val_override if use_override else _to_float_or_none(r.get(key))
        if v is None:
            failed.append(f"{key}_missing")
            soft_penalty += 2.0
        elif v > lim_f:
            failed.append(key)
            soft_penalty += 1.0 + (v - lim_f) / max(scale, 1e-6)

    def _check_min(key: str, limit: Any, scale: float) -> None:
        nonlocal soft_penalty
        if limit is None:
            return
        lim_f = float(limit)
        v = _to_float_or_none(r.get(key))
        if v is None:
            failed.append(f"{key}_missing")
            soft_penalty += 2.0
        elif v < lim_f:
            failed.append(key)
            soft_penalty += 1.0 + (lim_f - v) / max(scale, 1e-6)

    def _check_range(key: str, rng: Any, scale: float) -> None:
        nonlocal soft_penalty
        if rng is None:
            return
        lo, hi = float(rng[0]), float(rng[1])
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

    cer_cap: float | None = None
    if g.get("cer_abs_max") is not None:
        cer_cap = float(g["cer_abs_max"])
        if group_min_cer is not None and math.isfinite(float(group_min_cer)) and g.get("cer_rel_margin") is not None:
            cer_cap = max(cer_cap, float(group_min_cer) + float(g["cer_rel_margin"]))
    _check_max("cer_pct", cer_cap, 5.0)
    _check_range("len_ratio", g.get("len_ratio_range"), 0.15)
    _check_max(
        "tail_char_cer_18",
        g.get("tail_char_cer_18_max"),
        15.0,
        val_override=_row_tail_char_cer_18(r),
        use_override=True,
    )
    # Legacy gate supported only when explicitly passed in custom `gates`
    if g.get("last_3_word_recall_min") is not None:
        _check_min("last_3_word_recall", g.get("last_3_word_recall_min"), 0.33)
    _check_max("max_bigram_repeat_excess", g.get("max_bigram_repeat_excess_max"), 1.0)
    _check_max("pitch_glitch_rate", g.get("pitch_glitch_rate_max"), 0.002)
    _check_max("octave_jump_count", g.get("octave_jump_count_max"), 1.0)
    _check_min("hnr_db", g.get("hnr_db_min"), 2.0)
    _check_range("spectral_slope_db_khz", g.get("spectral_slope_range"), 1.0)
    _check_max("tail_max_20ms_drop_db", g.get("tail_max_20ms_drop_db_max"), 10.0)
    _check_range("artic_rate_nuclei_s", g.get("artic_rate_range"), 0.6)
    _check_range("rf_range_st", g.get("rf_range_st_range"), 2.0)
    _check_range("rf_resid_sd", g.get("rf_resid_sd_range"), 0.6)
    _check_min("voiced_frac", g.get("voiced_frac_min"), 0.15)

    return {
        "hard_gate_pass": len(failed) == 0,
        "hard_gate_failed_count": len(failed),
        "hard_gate_failed_reasons": failed,
        "soft_penalty": round(float(soft_penalty), 6),
        "cer_cap_used": round(float(cer_cap), 4) if cer_cap is not None else None,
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

    # 1. ASR / completeness (0.25) — calibrated E2+penFB (rank_mode="v1") keeps last_3_word_recall
    # as the 0.10 ranking sub-feature so live scoring and offline CSV replay produce identical winners,
    # while tail_char_cer_18 enforces the hard gate and catastrophic-defect exclusion.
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
    short_gates: Mapping[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
    auto_short_utt_gates: bool = True,
    soft_penalty_weight: float = DEFAULT_SOFT_PENALTY_WEIGHT,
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
    n_short_utt_groups = 0

    for gid in group_order:
        grp = grouped[gid]
        cers = [float(r["cer_pct"]) for r in grp if _is_finite(r.get("cer_pct"))]
        group_min_cer = min(cers) if cers else None

        group_ref_wc = next((wc for r in grp if (wc := _row_ref_word_count(r)) is not None), None)
        use_short = bool(auto_short_utt_gates and group_ref_wc is not None and group_ref_wc <= SHORT_UTT_MAX_WORDS)
        if use_short:
            n_short_utt_groups += 1
            eff_gates: Mapping[str, Any] | None = (
                {**CF40_SHORT_UTT_GATES, **short_gates} if short_gates is not None else CF40_SHORT_UTT_GATES
            )
        else:
            eff_gates = gates

        gate_evals = [evaluate_bo8_hard_gates(r, group_min_cer=group_min_cer, gates=eff_gates) for r in grp]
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
            non_cat = [i for i in pool_idx if not _is_catastrophic_defect(grp[i], gates=eff_gates)]
            fb_pool = non_cat if non_cat else pool_idx
            best_i = max(
                fb_pool,
                key=lambda i: (
                    rank_full[i]["bo8_composite_score"] - float(soft_penalty_weight) * gate_evals[i]["soft_penalty"],
                    -gate_evals[i]["hard_gate_failed_count"],
                    -(float(grp[i]["cer_pct"]) if _is_finite(grp[i].get("cer_pct")) else 999.0),
                    -i,
                ),
            )

        for i, r in enumerate(grp):
            rk = pool_score_by_i.get(i, rank_full[i])
            tcer = _row_tail_char_cer_18(r)
            extra_tcer = {"tail_char_cer_18": tcer} if (tcer is not None and not _is_finite(r.get("tail_char_cer_18"))) else {}
            ann = {
                **r,
                **extra_tcer,
                **gate_evals[i],
                **rk,
                "bo8_group_size": len(grp),
                "bo8_hard_survivors": len(eligible_idx),
                "bo8_used_soft_fallback": used_soft_fallback,
                "bo8_gate_profile": "short_utt" if use_short else "standard",
                "bo8_selected": bool(i == best_i),
            }
            annotated_all.append(ann)
            if i == best_i:
                winners.append(ann)

    return {
        "n_groups": len(group_order),
        "n_hard_survived_groups": n_hard_survived_groups,
        "n_soft_fallback_groups": n_soft_fallback_groups,
        "n_short_utt_groups": n_short_utt_groups,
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
    soft_penalty_weight: float = DEFAULT_SOFT_PENALTY_WEIGHT,
) -> dict[str, Any]:
    """Jointly select ONE matched `(slot, ref_id, seed)` per CF-40 `mp_id` using strictly reference-free signals.

    Guarantees:
      - `orig` and `cf` for each `mp_id` MUST share the exact same `(slot, ref_id, seed)`.
        Cross-slot, cross-speaker (`ref_id`), and cross-seed pairings are strictly rejected.
      - Defaults to `CF40_SHORT_UTT_GATES` unless overridden via `gates`.
      - NEVER reads `score_counterfactual_pair` outputs, counterfactual F0 deltas, or paired Eval v2
        columns — all such fields are stripped on entry.
      - Also extracts the matched baseline slot (`baseline_slot`, default 0; lowest matched slot fallback)
        so single-take `(orig_0, cf_0)` is reported side-by-side vs matched-slot BoN.
    """
    eff_gates = dict(CF40_SHORT_UTT_GATES)
    if gates is not None:
        eff_gates.update(gates)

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

        evals_orig = [evaluate_bo8_hard_gates(r, group_min_cer=min_cer_orig, gates=eff_gates) for r in orig_rows]
        evals_cf = [evaluate_bo8_hard_gates(r, group_min_cer=min_cer_cf, gates=eff_gates) for r in cf_rows]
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
        non_cat_flags = [
            not (
                _is_catastrophic_defect(orig_rows[i], gates=eff_gates)
                or _is_catastrophic_defect(cf_rows[i], gates=eff_gates)
            )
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
            best_i = max(
                pool_idx,
                key=lambda i: (
                    1 if both_no_err[i] else 0,
                    1 if both_voiced_ok[i] else 0,
                    1 if non_cat_flags[i] else 0,
                    scores_full[i] - float(soft_penalty_weight) * joint_soft_pen[i],
                    -joint_fail_cnt[i],
                    -_mean_cer(orig_rows[i], cf_rows[i]),
                    -i,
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


# ---------------------------------------------------------------------------
# 7b. Stage 3.1 Verifier-RAFT Admission & Step 3.1 Promotion Summary
# ---------------------------------------------------------------------------
def admit_raft_winners(
    bo8_sel: Mapping[str, Any],
    *,
    max_soft_penalty: float = 1.5,
    max_winner_cer: float = 12.0,
    require_hard_pass: bool = False,
    gates: Mapping[str, Any] | None = None,
    short_gates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Mark every Bo8 winner with `raft_admitted` and `raft_reject_reason` (strictly ref-free)."""
    winners_in = bo8_sel.get("winners") or []
    annotated_in = bo8_sel.get("annotated_candidates") or []

    std_gates = {**BO8_HARD_GATES, **gates} if gates is not None else dict(BO8_HARD_GATES)
    if short_gates is not None:
        utt_short_gates = {**CF40_SHORT_UTT_GATES, **short_gates}
    elif gates is not None:
        utt_short_gates = {**CF40_SHORT_UTT_GATES, **gates}
    else:
        utt_short_gates = dict(CF40_SHORT_UTT_GATES)

    admitted_by_job: dict[str, tuple[bool, str]] = {}
    winners_out: list[dict[str, Any]] = []
    reject_reason_counts: Counter[str] = Counter()
    n_admitted = 0
    n_admitted_hard = 0
    n_admitted_soft = 0

    for raw_w in winners_in:
        w = _strip_paired_eval_fields(raw_w)
        eff_g = utt_short_gates if str(w.get("bo8_gate_profile") or "") == "short_utt" else std_gates
        reasons: list[str] = []

        if str(w.get("error") or "").strip():
            reasons.append("error")

        hard_pass = bool(w.get("hard_gate_pass"))
        if require_hard_pass and not hard_pass:
            reasons.append("failed_hard_gate")

        sp = _to_float_or_none(w.get("soft_penalty"))
        if not hard_pass and (sp is None or sp > float(max_soft_penalty)):
            reasons.append("soft_penalty_exceeded")

        cer = _to_float_or_none(w.get("cer_pct"))
        if cer is None or cer > float(max_winner_cer):
            reasons.append("cer_exceeded")

        tcer_lim = _to_float_or_none(eff_g.get("tail_char_cer_18_max"))
        tcer = _row_tail_char_cer_18(w)
        if tcer_lim is not None and tcer is not None and tcer > tcer_lim:
            reasons.append("catastrophic_tail_cer")

        bg_lim = _to_float_or_none(eff_g.get("max_bigram_repeat_excess_max"))
        bg = _to_float_or_none(w.get("max_bigram_repeat_excess"))
        if bg_lim is not None and bg is not None and bg > bg_lim:
            reasons.append("catastrophic_bigram_loop")

        oct_lim = _to_float_or_none(eff_g.get("octave_jump_count_max"))
        oct_cnt = _to_float_or_none(w.get("octave_jump_count"))
        if oct_lim is not None and oct_cnt is not None and oct_cnt > oct_lim:
            reasons.append("octave_jump")

        cliff_lim = _to_float_or_none(eff_g.get("tail_max_20ms_drop_db_max"))
        cliff = _to_float_or_none(w.get("tail_max_20ms_drop_db"))
        if cliff_lim is not None and cliff is not None and cliff > cliff_lim:
            reasons.append("hard_tail_cliff")

        admitted = len(reasons) == 0
        reason_str = ";".join(reasons)
        if admitted:
            n_admitted += 1
            if hard_pass:
                n_admitted_hard += 1
            else:
                n_admitted_soft += 1
        else:
            for rs in reasons:
                reject_reason_counts[rs] += 1

        jid = str(w.get("job_id") or "")
        admitted_by_job[jid] = (admitted, reason_str)
        winners_out.append(
            {
                **w,
                "raft_admitted": admitted,
                "raft_reject_reason": reason_str,
            }
        )

    annotated_out: list[dict[str, Any]] = []
    for raw_c in annotated_in:
        c = _strip_paired_eval_fields(raw_c)
        jid = str(c.get("job_id") or "")
        if bool(c.get("bo8_selected")) and jid in admitted_by_job:
            adm, rsn = admitted_by_job[jid]
        else:
            adm, rsn = False, "not_selected"
        annotated_out.append(
            {
                **c,
                "raft_admitted": adm,
                "raft_reject_reason": rsn,
            }
        )

    admitted_rows = [w for w in winners_out if w["raft_admitted"]]

    def _mean(col: str) -> float | None:
        xs = [float(r[col]) for r in admitted_rows if _is_finite(r.get(col))]
        return round(float(np.mean(xs)), 4) if xs else None

    admitted_t4 = sum(1 for r in admitted_rows if bool(r.get("tier4_all_pass")))
    admitted_metrics = {
        "cer_pct_mean": _mean("cer_pct"),
        "tail_char_cer_18_mean": _mean("tail_char_cer_18"),
        "hnr_db_mean": _mean("hnr_db"),
        "pitch_glitch_rate_mean": (
            round(float(np.mean([float(r["pitch_glitch_rate"]) for r in admitted_rows if _is_finite(r.get("pitch_glitch_rate"))])), 6)
            if any(_is_finite(r.get("pitch_glitch_rate")) for r in admitted_rows)
            else None
        ),
        "cmd_tone_bacc_2class_mean": _mean("cmd_tone_bacc_2class"),
        "cmd_hl_delta_st_mean": _mean("cmd_hl_delta_st"),
        "octave_jump_total": int(sum(int(r.get("octave_jump_count") or 0) for r in admitted_rows)),
        "tier4_clip_all_pass_rate": round(admitted_t4 / float(max(1, len(admitted_rows))), 4) if admitted_rows else None,
    }

    return {
        "n_winners": len(winners_out),
        "n_admitted": n_admitted,
        "n_rejected": len(winners_out) - n_admitted,
        "admission_rate": round(n_admitted / float(max(1, len(winners_out))), 4),
        "n_admitted_hard_pass": n_admitted_hard,
        "n_admitted_soft_fallback": n_admitted_soft,
        "reject_reason_counts": dict(sorted(reject_reason_counts.items())),
        "admitted_ref_id_counts": dict(sorted(Counter(str(r.get("ref_id") or "") for r in admitted_rows).items())),
        "admitted_slot_counts": {str(k): int(v) for k, v in sorted(Counter(r.get("slot") for r in admitted_rows).items(), key=lambda kv: str(kv[0]))},
        "admitted_gate_profile_counts": dict(sorted(Counter(str(r.get("bo8_gate_profile") or "standard") for r in admitted_rows).items())),
        "admitted_metrics": admitted_metrics,
        "winners": winners_out,
        "annotated_candidates": annotated_out,
    }


def _extract_step31_arm_metrics(
    eval_doc: Mapping[str, Any] | None,
    cf40_doc: Mapping[str, Any] | None = None,
    *,
    label: str = "",
    prefer_key: str = "single_take",
) -> dict[str, Any] | None:
    """Normalize Eval-30 + CF-40 JSON summaries into a flat canonical dict for Step 3.1 gates."""
    if not eval_doc and not cf40_doc:
        return None

    ev: Mapping[str, Any] = eval_doc or {}
    cf: Mapping[str, Any] = cf40_doc or {}

    if "support_gate" in ev and isinstance(ev["support_gate"], Mapping):
        sg = ev["support_gate"]
        inner = sg.get(prefer_key) or sg.get("single_take") or sg.get("ref_free_bo8") or {}
        if not cf:
            cf = (
                sg.get("cf40_bon") if prefer_key == "ref_free_bo8" and sg.get("cf40_bon") else sg.get("cf40_single_take")
            ) or {}
        ev = inner if isinstance(inner, Mapping) else {}
    elif "overall" in ev and isinstance(ev["overall"], Mapping):
        # stage3_eval_v2 summary format
        merged = dict(ev["overall"])
        if isinstance(ev.get("slices"), Mapping):
            merged["slices"] = ev["slices"]
        ev = merged

    def _pick(*keys: str) -> float | None:
        for k in keys:
            v = _to_float_or_none(ev.get(k))
            if v is not None:
                return v
        return None

    slices = ev.get("slices") if isinstance(ev.get("slices"), Mapping) else {}
    as24 = slices.get("asante_24") if isinstance(slices.get("asante_24"), Mapping) else {}
    as24_bacc = _to_float_or_none(ev.get("asante_24_tone_bacc_2class"))
    if as24_bacc is None and as24:
        as24_bacc = _to_float_or_none(as24.get("tone_bacc_2class"))
        if as24_bacc is None:
            as24_bacc = _to_float_or_none(as24.get("tone_bacc_2class_mean"))

    t4_means = _to_float_or_none(ev.get("tier4_on_means_pass"))
    if t4_means is None and isinstance(ev.get("tier4_on_means"), Mapping):
        t4_means = _to_float_or_none(ev["tier4_on_means"].get("tier4_pass_count"))

    oct_total = _to_float_or_none(ev.get("octave_jump_total"))
    if oct_total is None:
        oct_total = _to_float_or_none(ev.get("octave_jumps"))

    cf_flip = _to_float_or_none(cf.get("flip_accuracy"))
    if cf_flip is None:
        cf_flip = _to_float_or_none(ev.get("cf40_flip_accuracy"))
    cf_nov = _to_float_or_none(cf.get("no_voiced_f0_count"))
    if cf_nov is None:
        cf_nov = _to_float_or_none(ev.get("cf40_no_voiced_f0"))
    cf_valid = _to_float_or_none(cf.get("n_pairs_valid"))
    if cf_valid is None:
        cf_valid = _to_float_or_none(ev.get("cf40_valid_pairs"))
    cf_total = _to_float_or_none(cf.get("n_pairs_total"))
    if cf_total is None:
        cf_total = _to_float_or_none(ev.get("cf40_total_pairs"))
    cf_df0 = _to_float_or_none(cf.get("mean_signed_delta_f0_st"))

    return {
        "label": label or str(ev.get("label") or ev.get("set_name") or ""),
        "tone_bacc_2class": _pick("tone_bacc_2class", "tone_bacc_2class_mean"),
        "asante_24_tone_bacc_2class": as24_bacc,
        "unit_r": _pick("unit_r", "unit_r_mean"),
        "cer_pct": _pick("cer_pct", "cer_pct_mean"),
        "tier4_on_means_pass": int(round(t4_means)) if t4_means is not None else None,
        "tier4_clip_all_pass_rate": _pick("tier4_clip_all_pass_rate"),
        "pitch_glitch_rate": _pick("pitch_glitch_rate", "pitch_glitch_rate_mean"),
        "hnr_db": _pick("hnr_db", "hnr_db_mean"),
        "octave_jump_total": int(round(oct_total)) if oct_total is not None else None,
        "cf40_flip_accuracy": cf_flip,
        "cf40_no_voiced_f0": int(round(cf_nov)) if cf_nov is not None else None,
        "cf40_valid_pairs": int(round(cf_valid)) if cf_valid is not None else None,
        "cf40_total_pairs": int(round(cf_total)) if cf_total is not None else None,
        "cf40_mean_signed_delta_f0_st": cf_df0,
    }


def evaluate_step31_promotion_gates(
    metrics: Mapping[str, Any] | None,
    *,
    gates: Mapping[str, Any] | None = None,
    treat_missing_as_na: bool = False,
) -> dict[str, Any]:
    """Evaluate all 11 Stage 3.1 Verifier-RAFT promotion gates on a normalized arm metrics dict.

    When `treat_missing_as_na=True` (used for historical reference baselines such as `arm_d_s300`
    that did not record every Stage 3.1 metric), missing fields evaluate to `None` (`na_gates`)
    instead of counting as failures, while still keeping `all_pass=False` if any gate is N/A.
    """
    g = dict(STEP31_PROMOTION_GATES)
    if gates:
        g.update(gates)

    gate_names = (
        "pass_tone_bacc_2class",
        "pass_asante_24",
        "pass_unit_r",
        "pass_cer",
        "pass_tier4_means",
        "pass_tier4_clip_rate",
        "pass_pitch_glitch",
        "pass_hnr",
        "pass_octave_jumps",
        "pass_cf40_flip",
        "pass_cf40_no_voiced_f0",
    )

    if not metrics:
        empty_checks: dict[str, bool | None] = {
            k: (None if treat_missing_as_na else False) for k in gate_names
        }
        return {
            "checks": empty_checks,
            "n_passed": 0,
            "n_evaluated": 0 if treat_missing_as_na else len(empty_checks),
            "n_total": len(empty_checks),
            "failed_gates": [] if treat_missing_as_na else list(empty_checks.keys()),
            "na_gates": list(empty_checks.keys()) if treat_missing_as_na else [],
            "all_pass": False,
        }

    def _ge(key: str, lim: float) -> bool | None:
        v = _to_float_or_none(metrics.get(key))
        if v is None:
            return None if treat_missing_as_na else False
        return bool(v >= float(lim))

    def _le(key: str, lim: float) -> bool | None:
        v = _to_float_or_none(metrics.get(key))
        if v is None:
            return None if treat_missing_as_na else False
        return bool(v <= float(lim))

    checks: dict[str, bool | None] = {
        "pass_tone_bacc_2class": _ge("tone_bacc_2class", float(g["min_tone_bacc_2class"])),
        "pass_asante_24": _ge("asante_24_tone_bacc_2class", float(g["min_asante_24_tone_bacc_2class"])),
        "pass_unit_r": _ge("unit_r", float(g["min_unit_r"])),
        "pass_cer": _le("cer_pct", float(g["max_cer_pct"])),
        "pass_tier4_means": _ge("tier4_on_means_pass", float(g["min_tier4_on_means_pass"])),
        "pass_tier4_clip_rate": _ge("tier4_clip_all_pass_rate", float(g["min_tier4_clip_all_pass_rate"])),
        "pass_pitch_glitch": _le("pitch_glitch_rate", float(g["max_pitch_glitch_rate"])),
        "pass_hnr": _ge("hnr_db", float(g["min_hnr_db"])),
        "pass_octave_jumps": _le("octave_jump_total", float(g["max_octave_jump_total"])),
        "pass_cf40_flip": _ge("cf40_flip_accuracy", float(g["min_cf40_flip_accuracy"])),
        "pass_cf40_no_voiced_f0": _le("cf40_no_voiced_f0", float(g["max_cf40_no_voiced_f0"])),
    }
    failed = [k for k, ok in checks.items() if ok is False]
    na_gates = [k for k, ok in checks.items() if ok is None]
    n_passed = sum(1 for ok in checks.values() if ok is True)
    n_evaluated = sum(1 for ok in checks.values() if ok is not None)
    return {
        "checks": checks,
        "n_passed": int(n_passed),
        "n_evaluated": int(n_evaluated),
        "n_total": int(len(checks)),
        "failed_gates": failed,
        "na_gates": na_gates,
        "all_pass": bool(len(failed) == 0 and len(na_gates) == 0 and n_evaluated > 0),
    }


def summarize_step31_results(
    *,
    arm_d_s300: Mapping[str, Any] | None = None,
    step30_ref_free_bo8: Mapping[str, Any] | None = None,
    raft_s300: Mapping[str, Any] | None = None,
    raft_s200: Mapping[str, Any] | None = None,
    raft_soup: Mapping[str, Any] | None = None,
    raft_selection_summary: Mapping[str, Any] | None = None,
    gates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Arm D s300, Step 3.0 Ref-Free Bo8, raft_s300, raft_s200, and optional raft_soup
    against all Stage 3.1 promotion gates."""
    eff_gates = dict(STEP31_PROMOTION_GATES)
    if gates:
        eff_gates.update(gates)

    arm_d_m = _extract_step31_arm_metrics(arm_d_s300 or ARM_D_S300_BASELINE, label="Arm D s300")
    s30_m = _extract_step31_arm_metrics(
        step30_ref_free_bo8 or STEP30_REF_FREE_BO8_BASELINE,
        label="Step 3.0 Ref-Free Bo8",
        prefer_key="ref_free_bo8",
    )

    arms: dict[str, dict[str, Any]] = {}
    if arm_d_m is not None:
        arms["arm_d_s300"] = arm_d_m
    if s30_m is not None:
        arms["step30_ref_free_bo8"] = s30_m

    candidate_names: list[str] = []
    for name, raw_doc, lbl in (
        ("raft_s300", raft_s300, "Stage 3.1 RAFT s300"),
        ("raft_s200", raft_s200, "Stage 3.1 RAFT s200"),
        ("raft_soup", raft_soup, "Stage 3.1 RAFT Soup"),
    ):
        if raw_doc is not None:
            m = _extract_step31_arm_metrics(raw_doc, label=lbl)
            if m is not None:
                arms[name] = m
                candidate_names.append(name)

    baseline_arm_names = {"arm_d_s300", "step30_ref_free_bo8"}
    gate_evals = {
        name: evaluate_step31_promotion_gates(
            m,
            gates=eff_gates,
            treat_missing_as_na=(name in baseline_arm_names),
        )
        for name, m in arms.items()
    }

    def _cand_rank_key(name: str) -> tuple[int, int, float]:
        ge = gate_evals[name]
        m = arms[name]
        bacc = _to_float_or_none(m.get("tone_bacc_2class")) or 0.0
        ur = _to_float_or_none(m.get("unit_r")) or 0.0
        cer = _to_float_or_none(m.get("cer_pct"))
        cer_pen = 0.01 * cer if cer is not None else 1.0
        return (1 if ge["all_pass"] else 0, int(ge["n_passed"]), float(bacc + 0.5 * ur - cer_pen))

    passing_cands = [n for n in candidate_names if gate_evals[n]["all_pass"]]
    promoted_arm = max(passing_cands, key=_cand_rank_key) if passing_cands else None
    best_candidate_arm = max(candidate_names, key=_cand_rank_key) if candidate_names else None

    if promoted_arm is not None:
        verdict = "PROMOTE"
        recommendation = (
            f"Promote `{promoted_arm}` as the new Stage 3.1 single-take checkpoint (clears all "
            f"{gate_evals[promoted_arm]['n_total']}/{gate_evals[promoted_arm]['n_total']} promotion gates). "
            "Proceed to Amos ear-check on the 7 matched clips and Stage 3.2 VRPO-APO-zero."
        )
    elif best_candidate_arm is not None:
        bm = arms[best_candidate_arm]
        arm_d_bacc = _to_float_or_none((arm_d_m or {}).get("tone_bacc_2class")) or 0.7128
        arm_d_cer = _to_float_or_none((arm_d_m or {}).get("cer_pct")) or 9.29
        b_bacc = _to_float_or_none(bm.get("tone_bacc_2class"))
        b_cer = _to_float_or_none(bm.get("cer_pct"))
        improved = bool((b_bacc is not None and b_bacc > arm_d_bacc) or (b_cer is not None and b_cer < arm_d_cer))
        verdict = "PARTIAL_IMPROVEMENT" if improved else "HOLD_ARM_D"
        failed_str = ", ".join(gate_evals[best_candidate_arm]["failed_gates"])
        recommendation = (
            f"Best Stage 3.1 candidate `{best_candidate_arm}` passed "
            f"{gate_evals[best_candidate_arm]['n_passed']}/{gate_evals[best_candidate_arm]['n_total']} gates "
            f"(failed: {failed_str}). Review deltas & ear-checks before promoting over Arm D s300."
        )
    else:
        verdict = "HOLD_ARM_D"
        recommendation = "No Stage 3.1 candidate summaries provided."

    def _deltas_vs(ref_m: Mapping[str, Any] | None, cand_m: Mapping[str, Any]) -> dict[str, float | None]:
        if not ref_m:
            return {}
        out_d: dict[str, float | None] = {}
        for col in ("tone_bacc_2class", "asante_24_tone_bacc_2class", "unit_r", "cer_pct", "tier4_clip_all_pass_rate", "pitch_glitch_rate", "hnr_db", "cf40_flip_accuracy"):
            rv = _to_float_or_none(ref_m.get(col))
            cv = _to_float_or_none(cand_m.get(col))
            out_d[f"delta_{col}"] = round(cv - rv, 6 if col == "pitch_glitch_rate" else 4) if (rv is not None and cv is not None) else None
        return out_d

    return {
        "verdict": verdict,
        "promoted_arm": promoted_arm,
        "best_candidate_arm": best_candidate_arm,
        "recommendation": recommendation,
        "promotion_gates": eff_gates,
        "arms": arms,
        "gate_evaluations": gate_evals,
        "deltas_vs_arm_d_s300": {n: _deltas_vs(arm_d_m, arms[n]) for n in candidate_names},
        "deltas_vs_step30_bo8": {n: _deltas_vs(s30_m, arms[n]) for n in candidate_names},
        "raft_selection_summary": dict(raft_selection_summary) if raft_selection_summary else None,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def format_step31_summary_md(summary: Mapping[str, Any]) -> str:
    """Format `step31_summary.json` into a readable Stage 3.1 promotion report."""
    arms = summary.get("arms") or {}
    ge = summary.get("gate_evaluations") or {}
    gates = summary.get("promotion_gates") or STEP31_PROMOTION_GATES

    arm_order = [k for k in ("arm_d_s300", "step30_ref_free_bo8", "raft_s300", "raft_s200", "raft_soup") if k in arms]
    col_labels = {
        "arm_d_s300": "Arm D `s300`",
        "step30_ref_free_bo8": "Step 3.0 Bo8",
        "raft_s300": "`raft_s300`",
        "raft_s200": "`raft_s200`",
        "raft_soup": "`raft_soup`",
    }

    def _fmt(val: Any, spec: str = ".4f", suf: str = "", scale: float = 1.0) -> str:
        fv = _to_float_or_none(val)
        return f"{fv * scale:{spec}}{suf}" if fv is not None else "—"

    lines = [
        f"# Stage 3.1 Verifier-RAFT Summary: **{summary.get('verdict', 'UNKNOWN')}**",
        "",
        f"> {summary.get('recommendation', '')}",
        "",
        f"- **Promoted arm:** `{summary.get('promoted_arm') or 'None'}`",
        f"- **Best candidate arm:** `{summary.get('best_candidate_arm') or 'None'}`",
        "",
        "## Promotion Gate Comparison",
        "",
        "| Metric | Stage 3.1 Gate | " + " | ".join(col_labels[k] for k in arm_order) + " |",
        "|---|---:|" + "---:|" * len(arm_order),
    ]

    metric_rows = [
        ("`tone_bacc_2class` (Locked-30)", f">= {gates['min_tone_bacc_2class']:.3f}", "tone_bacc_2class", ".4f", "", 1.0),
        ("`asante_24` `tone_bacc_2class`", f">= {gates['min_asante_24_tone_bacc_2class']:.3f}", "asante_24_tone_bacc_2class", ".4f", "", 1.0),
        ("`unit_r`", f">= {gates['min_unit_r']:.3f}", "unit_r", ".4f", "", 1.0),
        ("Griot `CER`", f"<= {gates['max_cer_pct']:.1f}%", "cer_pct", ".2f", "%", 1.0),
        ("Tier-4 on means", f">= {int(gates['min_tier4_on_means_pass'])}/6", "tier4_on_means_pass", ".0f", "/6", 1.0),
        ("Per-clip Tier-4 6/6", f">= {gates['min_tier4_clip_all_pass_rate'] * 100.0:.0f}%", "tier4_clip_all_pass_rate", ".1f", "%", 100.0),
        ("`pitch_glitch_rate`", f"<= {gates['max_pitch_glitch_rate']:.4f}", "pitch_glitch_rate", ".5f", "", 1.0),
        ("`hnr_db`", f">= {gates['min_hnr_db']:.1f} dB", "hnr_db", ".2f", " dB", 1.0),
        ("`octave_jump_total`", f"<= {int(gates['max_octave_jump_total'])}", "octave_jump_total", ".0f", "", 1.0),
        ("CF-40 `flip_accuracy`", f">= {gates['min_cf40_flip_accuracy'] * 100.0:.0f}%", "cf40_flip_accuracy", ".1f", "%", 100.0),
        ("CF-40 `no_voiced_f0`", f"== {int(gates['max_cf40_no_voiced_f0'])}", "cf40_no_voiced_f0", ".0f", "", 1.0),
    ]
    for label, thresh, key, spec, suf, scale in metric_rows:
        vals = [_fmt(arms[a].get(key), spec, suf, scale) for a in arm_order]
        lines.append(f"| {label} | {thresh} | " + " | ".join(vals) + " |")

    def _pass_cell(ev_g: Mapping[str, Any]) -> str:
        n_p = int(ev_g["n_passed"])
        n_ev = int(ev_g.get("n_evaluated", ev_g["n_total"]))
        n_na = len(ev_g.get("na_gates") or [])
        if ev_g["all_pass"]:
            return f"**{n_p}/{ev_g['n_total']}**"
        if n_na > 0:
            return f"{n_p}/{n_ev} ({n_na} —)"
        return f"{n_p}/{ev_g['n_total']}"

    pass_cells = [_pass_cell(ge[a]) for a in arm_order]
    lines.append("| **Promotion Gates Passed** | **11/11** | " + " | ".join(pass_cells) + " |")
    lines.append("")

    for a in arm_order:
        if a.startswith("raft_"):
            ev_g = ge[a]
            status = "PASS" if ev_g["all_pass"] else f"FAIL ({', '.join(ev_g['failed_gates'])})"
            lines.append(f"- **{col_labels[a]}:** `{ev_g['n_passed']}/{ev_g['n_total']}` — {status}")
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


def _eval30_selection_signature(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """Canonical ordered `(prompt_id, job_id)` signature for deduplicating identical Eval-30 arms."""
    return [
        (str(r.get("prompt_id") or r.get("id") or r.get("k") or ""), str(r.get("job_id") or ""))
        for r in rows
    ]


def _clone_eval30_result(
    clips: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    set_name: str,
    diagnostic_only: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deep-copy an already-computed Eval-30 `(clips, summary)` pair under a new `set_name`."""
    cloned_clips = [copy.deepcopy(dict(c)) for c in clips]
    for c in cloned_clips:
        c["set"] = set_name
    cloned_summary = copy.deepcopy(dict(summary))
    cloned_summary["set_name"] = set_name
    if diagnostic_only is not None:
        cloned_summary["diagnostic_only"] = bool(diagnostic_only)
    return cloned_clips, cloned_summary


def _cmd_score_bo8(args: argparse.Namespace) -> int:
    jobs, refs = _load_manifest(args.manifest)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gates: dict[str, Any] | None = None
    short_gates: dict[str, Any] | None = None
    weights: dict[str, float] | None = None
    soft_penalty_weight = DEFAULT_SOFT_PENALTY_WEIGHT
    if getattr(args, "selector_config", None):
        gates, short_gates, weights, soft_penalty_weight = load_selector_config(args.selector_config)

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
        bo8_sel = select_bo8_winners(
            scored,
            group_key="prompt_id",
            gates=gates,
            short_gates=short_gates,
            weights=weights,
            soft_penalty_weight=soft_penalty_weight,
        )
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
            st_sig = _eval30_selection_signature(single_take_rows)
            bo8_sig = _eval30_selection_signature(bo8_sel["winners"])
            all_sig = _eval30_selection_signature(bo8_sel["annotated_candidates"])

            st_clips, single_eval_summary = _score_paired_eval30_rows(
                single_take_rows, real_audio_map, set_name="step30_single_take"
            )
            if bo8_sig == st_sig:
                bo8_clips, bo8_eval_summary = _clone_eval30_result(
                    st_clips, single_eval_summary, set_name="step30_ref_free_bo8"
                )
            else:
                bo8_clips, bo8_eval_summary = _score_paired_eval30_rows(
                    bo8_sel["winners"], real_audio_map, set_name="step30_ref_free_bo8"
                )

            if all_sig == st_sig:
                ora_clips, oracle_eval_summary = _clone_eval30_result(
                    st_clips, single_eval_summary, set_name="oracle_bo8", diagnostic_only=True
                )
            else:
                ora_clips, oracle_eval_summary = select_oracle_bo8_upper_bound(
                    bo8_sel["annotated_candidates"], real_audio_map
                )
            _write_rows_csv(out_dir / "eval30_single_take_per_clip.csv", st_clips)
            _write_rows_csv(out_dir / "eval30_ref_free_bo8_per_clip.csv", bo8_clips)
            _write_rows_csv(out_dir / "eval30_oracle_bo8_per_clip.csv", ora_clips)

            # Corpus-level Griot ASR summary via stage3_bakeoff.score_asr_griot(..., transcribe_fn=...)
            if sentences and bundle.active_scorers.get("griot_asr"):
                st_asr = run_eval30_corpus_griot_asr(single_take_rows, sentences, out_dir / "asr_single_take", bundle)
                bo8_asr = (
                    copy.deepcopy(st_asr)
                    if bo8_sig == st_sig
                    else run_eval30_corpus_griot_asr(bo8_sel["winners"], sentences, out_dir / "asr_ref_free_bo8", bundle)
                )
                ora_sig = _eval30_selection_signature(ora_clips)
                if all_sig == st_sig or ora_sig == st_sig:
                    ora_asr = copy.deepcopy(st_asr)
                elif ora_sig == bo8_sig:
                    ora_asr = copy.deepcopy(bo8_asr)
                else:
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

    short_gates: dict[str, Any] | None = None
    weights: dict[str, float] | None = None
    soft_penalty_weight = DEFAULT_SOFT_PENALTY_WEIGHT
    if getattr(args, "selector_config", None):
        _, short_gates, weights, soft_penalty_weight = load_selector_config(args.selector_config)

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
        sel = select_cf40_matched_slot_winners(
            scored,
            gates=short_gates,
            weights=weights,
            baseline_slot=0,
            soft_penalty_weight=soft_penalty_weight,
        )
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


def _cmd_score_raft_rollouts(args: argparse.Namespace) -> int:
    jobs, refs = _load_manifest(args.manifest)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.selector_config:
        gates, short_gates, weights, soft_penalty_weight = load_selector_config(args.selector_config)
    else:
        gates = dict(BO8_HARD_GATES)
        short_gates = dict(CF40_SHORT_UTT_GATES)
        weights = dict(BO8_RANK_WEIGHTS)
        soft_penalty_weight = DEFAULT_SOFT_PENALTY_WEIGHT

    if bool(args.raft_high_yield):
        hy_glitch = float(RAFT_HIGH_YIELD_GATES["pitch_glitch_rate_max"])
        cur_g = _to_float_or_none(gates.get("pitch_glitch_rate_max"))
        gates["pitch_glitch_rate_max"] = max(cur_g, hy_glitch) if cur_g is not None else hy_glitch
        cur_sg = _to_float_or_none(short_gates.get("pitch_glitch_rate_max"))
        short_gates["pitch_glitch_rate_max"] = max(cur_sg, hy_glitch) if cur_sg is not None else hy_glitch

    bundle = SingleLoadScorerBundle(
        device=args.device,
        griot_dir=args.griot_dir,
        secondary_asr=args.secondary_asr,
        enable_audiobox=not args.no_audiobox,
        enable_wavlm_sv=not args.no_wavlm_sv,
        enable_utmosv2=bool(getattr(args, "enable_utmosv2", False)),
    )
    try:
        scored = score_candidate_batch(jobs, refs, scorer_bundle=bundle)
        bo8_sel = select_bo8_winners(
            scored,
            group_key="prompt_id",
            gates=gates,
            short_gates=short_gates,
            weights=weights,
            auto_short_utt_gates=True,
            soft_penalty_weight=soft_penalty_weight,
        )
        adm = admit_raft_winners(
            bo8_sel,
            max_soft_penalty=float(args.max_soft_penalty),
            max_winner_cer=float(args.max_winner_cer),
            require_hard_pass=bool(args.require_hard_pass),
            gates=gates,
            short_gates=short_gates,
        )
        _write_rows_csv(out_dir / "raft_all_candidates.csv", adm["annotated_candidates"])
        _write_rows_csv(out_dir / "raft_winners.csv", adm["winners"])

        summary = {
            "n_candidates": len(scored),
            "n_prompts": bo8_sel["n_groups"],
            "n_winners": adm["n_winners"],
            "n_admitted": adm["n_admitted"],
            "n_rejected": adm["n_rejected"],
            "admission_rate": adm["admission_rate"],
            "n_hard_survived_groups": bo8_sel["n_hard_survived_groups"],
            "n_soft_fallback_groups": bo8_sel["n_soft_fallback_groups"],
            "n_short_utt_groups": bo8_sel["n_short_utt_groups"],
            "hard_survival_rate": bo8_sel["hard_survival_rate"],
            "n_admitted_hard_pass": adm["n_admitted_hard_pass"],
            "n_admitted_soft_fallback": adm["n_admitted_soft_fallback"],
            "reject_reason_counts": adm["reject_reason_counts"],
            "admitted_ref_id_counts": adm["admitted_ref_id_counts"],
            "admitted_slot_counts": adm["admitted_slot_counts"],
            "admitted_gate_profile_counts": adm["admitted_gate_profile_counts"],
            "admitted_metrics": adm["admitted_metrics"],
            "selector_config": {
                "config_path": str(args.selector_config) if args.selector_config else None,
                "raft_high_yield": bool(args.raft_high_yield),
                "max_soft_penalty": float(args.max_soft_penalty),
                "max_winner_cer": float(args.max_winner_cer),
                "require_hard_pass": bool(args.require_hard_pass),
                "soft_penalty_weight": float(soft_penalty_weight),
                "gates": gates,
                "short_gates": short_gates,
                "weights": weights,
            },
            "active_scorers": bundle.active_scorers,
            "secondary_asr_active": bundle.secondary_asr_active,
            "scorer_errors": bundle.scorer_errors,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        W2.write_json_atomic(out_dir / "raft_selection_summary.json", summary)
        print(
            json.dumps(
                {
                    "n_candidates": summary["n_candidates"],
                    "n_prompts": summary["n_prompts"],
                    "n_admitted": summary["n_admitted"],
                    "admission_rate": summary["admission_rate"],
                    "hard_survival_rate": summary["hard_survival_rate"],
                    "active_scorers": bundle.active_scorers,
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        bundle.close()
    return 0


def _cmd_summarize_step31(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _load_opt(p: str | None) -> dict[str, Any] | None:
        if not p:
            return None
        return json.loads(Path(p).read_text(encoding="utf-8"))

    step30_doc = _load_opt(args.step30_summary)
    arm_d_doc = _load_opt(args.arm_d_eval)
    if arm_d_doc is None and step30_doc and isinstance(step30_doc.get("support_gate"), Mapping):
        arm_d_doc = step30_doc["support_gate"].get("arm_d_s300_baseline")

    def _merge_arm(eval_p: str | None, cf_p: str | None, label: str) -> dict[str, Any] | None:
        ev = _load_opt(eval_p)
        cf = _load_opt(cf_p)
        if ev is None and cf is None:
            return None
        return _extract_step31_arm_metrics(ev, cf, label=label)

    raft_s300_m = _merge_arm(args.raft_s300_eval, args.raft_s300_cf40, "Stage 3.1 RAFT s300")
    raft_s200_m = _merge_arm(args.raft_s200_eval, args.raft_s200_cf40, "Stage 3.1 RAFT s200")
    raft_soup_m = _merge_arm(args.raft_soup_eval, args.raft_soup_cf40, "Stage 3.1 RAFT Soup")
    raft_sel_doc = _load_opt(args.raft_selection_summary)

    summary = summarize_step31_results(
        arm_d_s300=arm_d_doc,
        step30_ref_free_bo8=step30_doc,
        raft_s300=raft_s300_m,
        raft_s200=raft_s200_m,
        raft_soup=raft_soup_m,
        raft_selection_summary=raft_sel_doc,
    )
    W2.write_json_atomic(out_dir / "step31_summary.json", summary)
    W2.write_text_atomic(out_dir / "step31_summary.md", format_step31_summary_md(summary))
    print(
        json.dumps(
            {
                "verdict": summary["verdict"],
                "promoted_arm": summary["promoted_arm"],
                "best_candidate_arm": summary["best_candidate_arm"],
                "gate_pass_counts": {
                    k: (
                        f"{v['n_passed']}/{v['n_evaluated']} ({len(v['na_gates'])} —)"
                        if v.get("na_gates")
                        else f"{v['n_passed']}/{v['n_total']}"
                    )
                    for k, v in summary["gate_evaluations"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 3 Step 3.0 / 3.1 single-load batch scorer & Selector v2")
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
    sp_bo.add_argument("--selector-config", default=None)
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
    sp_cf.add_argument("--selector-config", default=None)
    sp_cf.add_argument("--cf-prompts", required=True)
    sp_cf.set_defaults(func=_cmd_score_cf40)

    sp_raft = sub.add_parser("score-raft-rollouts", help="Score Stage 3.1 RAFT rollouts & admit winners (ref-free)")
    _add_common(sp_raft)
    sp_raft.add_argument("--selector-config", default=None)
    sp_raft.add_argument("--raft-high-yield", action="store_true")
    sp_raft.add_argument("--max-soft-penalty", type=float, default=1.5)
    sp_raft.add_argument("--max-winner-cer", type=float, default=12.0)
    sp_raft.add_argument("--require-hard-pass", action="store_true")
    sp_raft.set_defaults(func=_cmd_score_raft_rollouts)

    sp_s31 = sub.add_parser("summarize-step31", help="Compare Stage 3.1 RAFT checkpoints vs promotion gates")
    sp_s31.add_argument("--out-dir", required=True)
    sp_s31.add_argument("--step30-summary", default=None)
    sp_s31.add_argument("--arm-d-eval", default=None)
    sp_s31.add_argument("--raft-s300-eval", default=None)
    sp_s31.add_argument("--raft-s300-cf40", default=None)
    sp_s31.add_argument("--raft-s200-eval", default=None)
    sp_s31.add_argument("--raft-s200-cf40", default=None)
    sp_s31.add_argument("--raft-soup-eval", default=None)
    sp_s31.add_argument("--raft-soup-cf40", default=None)
    sp_s31.add_argument("--raft-selection-summary", default=None)
    sp_s31.set_defaults(func=_cmd_summarize_step31)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
