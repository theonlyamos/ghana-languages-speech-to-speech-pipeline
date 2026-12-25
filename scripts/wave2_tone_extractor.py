#!/usr/bin/env python3
"""Stage 3 Wave 2 Step 2.1 — Acoustic Pseudo-Tone Extractor & Calibration Pipeline.

Produces a clean, leakage-free, tone-marked Asante Twi corpus in standardized JSONL format
from three primary speech sources (`waxal_twi`, `BibleTTS` Asante, and top-speaker
`new-twi-tts-aligned-ipa`), combining:

  1. Clean data ingestion with strict zero-leakage `ExclusionIndex` filtering out all
     `eval_sentences_30.json`, `minimal_pairs_40.json` (`twi_text`), optional
     `twi_tts_eval_220.tsv` / WAXAL `aka-test` texts, and all Fante clips.
  2. Vowel-nucleus / TBU forced alignment (MMS-300M / Wav2Vec2 CTC character-level aligner
     with a deterministic acoustic intensity-peak CPU fallback) paired with 2-pass
     speaker-adaptive Praat/Parselmouth F0 extraction that fixes the ~25 ms `f0_st()`
     timestamp offset bug via `p.xs()[0]`.
  3. 3-component ensemble surface-tone extractor (`H`, `L`, `!H`):
       (a) 3-state Akan terraced-tone Viterbi/HMM decoder from `scripts/twi_tone_bootstrap.py`
       (b) Continuous `AfriHuBERT` mid-layer (layers 6-8) vowel-nucleus probe (with
           deterministic spectral-prosodic fallback on CPU when weights are not loaded)
       (c) Lightweight `ToneCL`-style supervised contrastive 1D CNN calibrated on the
           208-page Wiktionary Akan tone lexicon + optional Amos 60-syllable gold JSON
     fused with strict Akan phonological legality decoding (`!H` never utterance-initial
     and never immediately after `L`).
  4. Standardized JSONL export per utterance:
       `{id, speaker_id, source, audio_path, untoned_text, toned_unicode, toned_ascii,
         tbu_tones, tbu_confidences, mean_confidence, split}`
  5. Kill-Gate 2.1 evaluator (`--eval-calibration`) computing syllable tone accuracy vs
     held-out labeled syllables (PASS target: `>= 85.0%`).

All heavy ML imports (`torch`, `transformers`, `datasets`, `pyarrow`) are strictly lazy so
unit tests and calibration scoring run cleanly and deterministically on CPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# ---------------------------------------------------------------------------
# Interop with `scripts/twi_tone_bootstrap.py` (exact symbols & serializers)
# ---------------------------------------------------------------------------
_USING_BOOTSTRAP_FALLBACK = False
try:
    import twi_tone_bootstrap as B  # type: ignore[import-not-found]

    TONE_STATES: tuple[str, str, str] = B.TONE_STATES
    VALID_TONE_LABELS: frozenset[str] = B.VALID_TONE_LABELS
    DOWNSTEP_SIGN: str = B.DOWNSTEP_SIGN
    TONE_COMBINING_MARKS: frozenset[str] = B.TONE_COMBINING_MARKS
    AKAN_VOWELS: frozenset[str] = B.AKAN_VOWELS
    AKAN_NASALS: frozenset[str] = B.AKAN_NASALS
    AKAN_TBU_CHARS: frozenset[str] = B.AKAN_TBU_CHARS
    AkanViterbiConfig = B.AkanViterbiConfig
    decode_akan_tones_viterbi = B.decode_akan_tones_viterbi
    find_akan_tbu_positions = B.find_akan_tbu_positions
    apply_surface_tones = B.apply_surface_tones
    strip_surface_tones = B.strip_surface_tones
    write_json_atomic = B.write_json_atomic
    _BOOTSTRAP_IS_FANTE_TEXT = B.is_fante_text
    _build_terrace_means = B._build_terrace_means
    _log_gauss = B._log_gauss
    _log_prob_safe = B._log_prob_safe
except ImportError:
    _USING_BOOTSTRAP_FALLBACK = True

    TONE_STATES = ("H", "L", "!H")
    VALID_TONE_LABELS = frozenset(TONE_STATES)

    COMBINING_GRAVE = "\u0300"
    COMBINING_ACUTE = "\u0301"
    COMBINING_CIRCUMFLEX = "\u0302"
    COMBINING_MACRON = "\u0304"
    COMBINING_DOUBLE_ACUTE = "\u030B"
    COMBINING_CARON = "\u030C"
    COMBINING_DOUBLE_GRAVE = "\u030F"
    DOWNSTEP_SIGN = "\uA71C"

    TONE_COMBINING_MARKS = frozenset(
        {
            COMBINING_GRAVE,
            COMBINING_ACUTE,
            COMBINING_CIRCUMFLEX,
            COMBINING_MACRON,
            COMBINING_DOUBLE_ACUTE,
            COMBINING_CARON,
            COMBINING_DOUBLE_GRAVE,
        }
    )

    AKAN_VOWELS = frozenset("aAeEɛƐiIoOɔƆuU")
    AKAN_NASALS = frozenset("mMnN")
    AKAN_TBU_CHARS = AKAN_VOWELS | AKAN_NASALS

    def _json_safe_fallback(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _json_safe_fallback(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe_fallback(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return _json_safe_fallback(obj.tolist())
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

    def write_json_atomic(path: Path | str, obj: Any) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text(
            json.dumps(_json_safe_fallback(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, dst)
        return dst

    @dataclass(frozen=True)
    class AkanViterbiConfig:  # type: ignore[no-redef]
        mu_h: float = 2.0
        mu_l: float = -2.0
        downstep_st: float = 1.75
        l_terrace_factor: float = 0.25
        min_hl_gap_st: float = 1.5
        sigma_f0: float = 1.2
        sigma_df0: float = 1.0
        sigma_intercept_prior: float = 2.5
        max_downsteps: int = 6
        slope_min: float = -2.0
        slope_max: float = 0.0
        init_probs: tuple[float, float, float] = (0.5, 0.5, 0.0)
        trans_from_h: tuple[float, float, float] = (0.40, 0.32, 0.28)
        trans_from_l: tuple[float, float, float] = (0.50, 0.50, 0.0)
        trans_from_downstep_h: tuple[float, float, float] = (0.40, 0.38, 0.22)
        refinement_iters: int = 2

    def _theil_sen_slope(x: np.ndarray, y: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        n = len(x)
        if n < 2:
            return 0.0
        iu, ju = np.triu_indices(n, k=1)
        dx = x[ju] - x[iu]
        dy = y[ju] - y[iu]
        valid = np.abs(dx) > 1e-12
        if not np.any(valid):
            return 0.0
        return float(np.median(dy[valid] / dx[valid]))

    def _log_prob_safe(p: float) -> float:
        return math.log(p) if p > 0.0 else -math.inf

    def _log_gauss(x: float, mu: float, sigma: float) -> float:
        z = (x - mu) / sigma
        return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)

    def _build_terrace_means(cfg: AkanViterbiConfig) -> np.ndarray:
        n_levels = cfg.max_downsteps + 1
        means = np.zeros((n_levels, 3), dtype=float)
        for d in range(n_levels):
            mu_h_d = cfg.mu_h - d * cfg.downstep_st
            mu_l_d = min(
                cfg.mu_l - cfg.l_terrace_factor * d * cfg.downstep_st,
                mu_h_d - cfg.min_hl_gap_st,
            )
            means[d, 0] = mu_h_d
            means[d, 1] = mu_l_d
            means[d, 2] = mu_h_d - 0.5 * cfg.downstep_st
        return means

    def _viterbi_fixed_trend(
        dt: np.ndarray,
        y: np.ndarray,
        slope: float,
        intercept: float,
        cfg: AkanViterbiConfig,
    ) -> tuple[list[str], list[int], np.ndarray, np.ndarray, float]:
        n_obs = len(y)
        n_levels = cfg.max_downsteps + 1
        n_states = n_levels * 3
        means = _build_terrace_means(cfg)

        resid = y - slope * dt - intercept
        delta = np.zeros(n_obs, dtype=float)
        if n_obs > 1:
            delta[1:] = np.diff(resid)

        log_init = [_log_prob_safe(p) for p in cfg.init_probs]
        trans_rows = (
            [_log_prob_safe(p) for p in cfg.trans_from_h],
            [_log_prob_safe(p) for p in cfg.trans_from_l],
            [_log_prob_safe(p) for p in cfg.trans_from_downstep_h],
        )

        dp = np.full((n_obs, n_states), -np.inf, dtype=float)
        back = np.full((n_obs, n_states), -1, dtype=int)

        for tone_id in (0, 1):
            if math.isfinite(log_init[tone_id]):
                dp[0, tone_id] = log_init[tone_id] + _log_gauss(
                    float(resid[0]), float(means[0, tone_id]), cfg.sigma_f0
                )

        transitions: list[tuple[int, int, float, float]] = []
        for prev_d in range(n_levels):
            for prev_t in range(3):
                prev_s = prev_d * 3 + prev_t
                mu_prev = float(means[prev_d, prev_t])
                for curr_t in range(3):
                    log_tr = trans_rows[prev_t][curr_t]
                    if not math.isfinite(log_tr):
                        continue
                    if curr_t == 2:
                        if prev_t == 1 or prev_d >= cfg.max_downsteps:
                            continue
                        curr_d = prev_d + 1
                    else:
                        curr_d = prev_d
                    curr_s = curr_d * 3 + curr_t
                    expected_df0 = float(means[curr_d, curr_t]) - mu_prev
                    transitions.append((prev_s, curr_s, log_tr, expected_df0))

        for i in range(1, n_obs):
            ri = float(resid[i])
            di = float(delta[i])
            em_f0 = np.empty(n_states, dtype=float)
            for d in range(n_levels):
                for t_id in range(3):
                    em_f0[d * 3 + t_id] = _log_gauss(ri, float(means[d, t_id]), cfg.sigma_f0)

            prev_dp = dp[i - 1]
            curr_dp = dp[i]
            curr_back = back[i]
            for prev_s, curr_s, log_tr, exp_df0 in transitions:
                prev_val = prev_dp[prev_s]
                if not math.isfinite(prev_val):
                    continue
                cand = prev_val + log_tr + em_f0[curr_s] + _log_gauss(di, exp_df0, cfg.sigma_df0)
                if cand > curr_dp[curr_s]:
                    curr_dp[curr_s] = cand
                    curr_back[curr_s] = prev_s

        best_last = int(np.argmax(dp[n_obs - 1]))
        best_ll = float(dp[n_obs - 1, best_last])
        penalized_ll = best_ll - 0.5 * (intercept / cfg.sigma_intercept_prior) ** 2

        state_path = [0] * n_obs
        cur = best_last
        for i in range(n_obs - 1, -1, -1):
            state_path[i] = cur
            cur = int(back[i, cur]) if i > 0 else -1

        tones = [TONE_STATES[s % 3] for s in state_path]
        terraces = [s // 3 for s in state_path]
        return tones, terraces, resid, delta, penalized_ll

    def decode_akan_tones_viterbi(
        observations: Sequence[tuple[float, float | None]],
        config: AkanViterbiConfig | None = None,
    ) -> dict[str, Any]:
        cfg = config or AkanViterbiConfig()
        n_total = len(observations)
        times_all = np.array([float(obs[0]) for obs in observations], dtype=float)
        f0_all = np.array(
            [np.nan if obs[1] is None else float(obs[1]) for obs in observations],
            dtype=float,
        )
        valid_mask = np.isfinite(times_all) & np.isfinite(f0_all)
        valid_idx = np.flatnonzero(valid_mask)

        if len(valid_idx) == 0:
            return {
                "tones": [None] * n_total,
                "terrace_levels": [None] * n_total,
                "slope_st_per_s": 0.0,
                "intercept_st": 0.0,
                "f0_resid_st": [None] * n_total,
                "delta_f0_st": [None] * n_total,
                "log_likelihood": 0.0,
                "times_s": times_all.tolist(),
                "f0_st": [None if not np.isfinite(v) else float(v) for v in f0_all],
            }

        t_valid = times_all[valid_idx]
        y_valid = f0_all[valid_idx]
        dt = t_valid - t_valid[0]
        n_valid = len(valid_idx)

        if n_valid == 1:
            mid = 0.5 * (cfg.mu_h + cfg.mu_l)
            tone0 = "H" if float(y_valid[0]) >= mid else "L"
            tones_out: list[str | None] = [None] * n_total
            terr_out: list[int | None] = [None] * n_total
            resid_out: list[float | None] = [None] * n_total
            delta_out: list[float | None] = [None] * n_total
            idx0 = int(valid_idx[0])
            tones_out[idx0] = tone0
            terr_out[idx0] = 0
            resid_out[idx0] = float(y_valid[0])
            delta_out[idx0] = 0.0
            ll0 = _log_gauss(
                float(y_valid[0]), cfg.mu_h if tone0 == "H" else cfg.mu_l, cfg.sigma_f0
            ) + math.log(0.5)
            return {
                "tones": tones_out,
                "terrace_levels": terr_out,
                "slope_st_per_s": 0.0,
                "intercept_st": 0.0,
                "f0_resid_st": resid_out,
                "delta_f0_st": delta_out,
                "log_likelihood": float(ll0),
                "times_s": times_all.tolist(),
                "f0_st": [None if not np.isfinite(v) else float(v) for v in f0_all],
            }

        if n_valid >= 3 and float(np.max(dt) - np.min(dt)) > 1e-6:
            m_ts = float(np.clip(_theil_sen_slope(dt, y_valid), cfg.slope_min, cfg.slope_max))
            grid = [m_ts, 0.0, -0.5, -1.0, -1.5, -2.0]
            cand_slopes = sorted({float(np.clip(m, cfg.slope_min, cfg.slope_max)) for m in grid})
        else:
            cand_slopes = [0.0]

        best_score = -math.inf
        best_slope = 0.0
        best_intercept = 0.0
        best_tones: list[str] = []
        best_terraces: list[int] = []
        best_resid = np.zeros(n_valid, dtype=float)
        best_delta = np.zeros(n_valid, dtype=float)

        for m in cand_slopes:
            r_m = y_valid - m * dt
            cand_intercepts = [0.0]
            span = float(np.max(r_m) - np.min(r_m))
            if span >= 1.5:
                b_mid = 0.5 * (float(np.percentile(r_m, 95)) + float(np.percentile(r_m, 5)))
                cand_intercepts.append(b_mid)
            for b in cand_intercepts:
                tones_c, terr_c, resid_c, delta_c, ll_c = _viterbi_fixed_trend(dt, y_valid, m, b, cfg)
                if ll_c > best_score:
                    best_score = ll_c
                    best_slope = m
                    best_intercept = b
                    best_tones = tones_c
                    best_terraces = terr_c
                    best_resid = resid_c
                    best_delta = delta_c

        if n_valid >= 3 and float(np.max(dt) - np.min(dt)) > 1e-6:
            means = _build_terrace_means(cfg)
            tone_to_id = {t: idx for idx, t in enumerate(TONE_STATES)}
            for _ in range(cfg.refinement_iters):
                state_mu = np.array(
                    [means[d, tone_to_id[t_lbl]] for t_lbl, d in zip(best_tones, best_terraces)],
                    dtype=float,
                )
                y_adj = y_valid - state_mu
                m_ref = float(np.clip(_theil_sen_slope(dt, y_adj), cfg.slope_min, cfg.slope_max))
                b_raw = float(np.median(y_adj - m_ref * dt))
                prec_data = n_valid / (cfg.sigma_f0**2)
                prec_prior = 1.0 / (cfg.sigma_intercept_prior**2)
                b_map = b_raw * (prec_data / (prec_data + prec_prior))

                improved = False
                for b_cand in (b_map, b_raw, 0.0):
                    tones_c, terr_c, resid_c, delta_c, ll_c = _viterbi_fixed_trend(
                        dt, y_valid, m_ref, b_cand, cfg
                    )
                    if ll_c > best_score + 1e-9:
                        best_score = ll_c
                        best_slope = m_ref
                        best_intercept = b_cand
                        best_tones = tones_c
                        best_terraces = terr_c
                        best_resid = resid_c
                        best_delta = delta_c
                        improved = True
                if not improved:
                    break

        tones_out = [None] * n_total
        terr_out = [None] * n_total
        resid_out = [None] * n_total
        delta_out = [None] * n_total
        for k_pos, orig_i in enumerate(valid_idx):
            i = int(orig_i)
            tones_out[i] = best_tones[k_pos]
            terr_out[i] = int(best_terraces[k_pos])
            resid_out[i] = float(best_resid[k_pos])
            delta_out[i] = float(best_delta[k_pos])

        return {
            "tones": tones_out,
            "terrace_levels": terr_out,
            "slope_st_per_s": float(best_slope),
            "intercept_st": float(best_intercept),
            "f0_resid_st": resid_out,
            "delta_f0_st": delta_out,
            "log_likelihood": float(best_score),
            "times_s": times_all.tolist(),
            "f0_st": [None if not np.isfinite(v) else float(v) for v in f0_all],
        }

    def find_akan_tbu_positions(text: str) -> list[int]:
        positions: list[int] = []
        n = len(text)
        for i, ch in enumerate(text):
            if ch in AKAN_VOWELS:
                positions.append(i)
                continue
            if ch in AKAN_NASALS:
                next_ch = text[i + 1] if i + 1 < n else ""
                if next_ch in AKAN_VOWELS:
                    continue
                if (
                    ch in ("n", "N")
                    and next_ch in ("y", "Y", "w", "W")
                    and i + 2 < n
                    and text[i + 2] in AKAN_VOWELS
                ):
                    continue
                positions.append(i)
        return positions

    def apply_surface_tones(
        text: str,
        tones: Sequence[str | None],
        *,
        style: str = "unicode",
        strict: bool = False,
    ) -> str:
        if style not in ("unicode", "ascii"):
            raise ValueError(f"Unsupported tone style: {style!r} (expected 'unicode' or 'ascii')")
        tbu_positions = find_akan_tbu_positions(text)
        if strict and len(tones) != len(tbu_positions):
            raise ValueError(
                f"Tone count ({len(tones)}) does not match Akan TBU count ({len(tbu_positions)}) in {text!r}"
            )
        pos_to_tone: dict[int, str] = {}
        for pos, tone in zip(tbu_positions, tones):
            if tone is None:
                continue
            if tone not in VALID_TONE_LABELS:
                raise ValueError(
                    f"Invalid Akan tone label {tone!r}; expected one of {sorted(VALID_TONE_LABELS)}"
                )
            pos_to_tone[pos] = tone

        out: list[str] = []
        for idx, ch in enumerate(text):
            tone = pos_to_tone.get(idx)
            if tone is None:
                out.append(ch)
                continue
            if style == "ascii":
                out.append(f"{ch}:{tone}")
            else:
                if tone == "H":
                    out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE))
                elif tone == "L":
                    out.append(unicodedata.normalize("NFC", ch + COMBINING_GRAVE))
                else:
                    out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE) + DOWNSTEP_SIGN)
        return "".join(out)

    _ASCII_TONE_TAG_RE = re.compile(r"(?<=[AaEeƐɛIiOoƆɔUuMmNn]):(?:!H|H|L)")

    def strip_surface_tones(toned_text: str, *, style: str = "auto") -> str:
        if style not in ("auto", "unicode", "ascii"):
            raise ValueError(f"Unsupported strip style: {style!r} (expected 'auto', 'unicode', or 'ascii')")
        text = toned_text
        if style in ("auto", "ascii"):
            text = _ASCII_TONE_TAG_RE.sub("", text)
        if style in ("auto", "unicode"):
            text = text.replace(DOWNSTEP_SIGN, "")
            nfd = unicodedata.normalize("NFD", text)
            stripped = "".join(ch for ch in nfd if ch not in TONE_COMBINING_MARKS)
            text = unicodedata.normalize("NFC", stripped)
        return text

    _BOOTSTRAP_IS_FANTE_TEXT = None


# ---------------------------------------------------------------------------
# Constants, Default Paths, and Standardized Output Schema
# ---------------------------------------------------------------------------
TONE_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(TONE_STATES)}
IDX_TO_TONE: dict[int, str] = {i: t for i, t in enumerate(TONE_STATES)}

DEFAULT_EVAL_30_PATH = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_MINIMAL_PAIRS_PATH = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"
DEFAULT_EVAL_220_PATH = REPO_ROOT / "scripts" / "synth_exclude" / "twi_tts_eval_220.tsv"
DEFAULT_WIKTIONARY_JSON = REPO_ROOT / "results" / "stage3_tone_distill" / "wiktionary_akan_tones.json"
DEFAULT_AMOS_CALIBRATION_JSON = (
    REPO_ROOT / "results" / "stage3_tone_distill" / "amos_syllable_calibration_template.json"
)
DEFAULT_DRIVE_OUT_SUBDIR = "ghana_sts/tts_stage3/wave2_tone"

WAXAL_REPO = "google/WaxalNLP"
WAXAL_TWI_PARQUET_FILES: tuple[str, ...] = (
    "data/TTS/twi/twi-train-00000.parquet",
    "data/TTS/twi/twi-validation-00000.parquet",
    "data/TTS/twi/twi-test-00000.parquet",
)
WAXAL_AKA_TEST_FILE = "data/ASR/aka/aka-test-00000.parquet"
NEW_TWI_TTS_REPO = "ghanaopenai/new-twi-tts-aligned-ipa"
EXCLUDED_WAXAL_TWI_IDS: frozenset[str] = frozenset({"twi_898", "twi_50"})

DEFAULT_ALIGNER_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
DEFAULT_AFRIHUBERT_MODEL = "ajesujoba/AfriHuBERT"
DEFAULT_AFRIHUBERT_LAYERS: tuple[int, ...] = (6, 7, 8)
ALIGNER_SR = 16000
F0_HOP_S = 0.01
PITCH_FLOOR_HZ = 65.0
PITCH_CEILING_HZ = 420.0
ADAPTIVE_FLOOR_MULT = 0.55
ADAPTIVE_CEIL_MULT = 2.0
TONECL_PATCH_FRAMES = 16
TONECL_PATCH_CHANNELS = 5
KILL_GATE_2_1_TARGET = 0.85

STANDARD_JSONL_FIELDS: tuple[str, ...] = (
    "id",
    "speaker_id",
    "source",
    "audio_path",
    "untoned_text",
    "toned_unicode",
    "toned_ascii",
    "tbu_tones",
    "tbu_confidences",
    "mean_confidence",
    "speaker_ref_hz",
    "split",
)

# Step 2.3 (`scripts/wave2_toned_tts.py`) compatibility alias fields emitted alongside
# STANDARD_JSONL_FIELDS so Step 2.1 JSONLs feed directly into Steps 2.2 and 2.3.
STEP23_COMPAT_FIELDS: tuple[str, ...] = (
    "toned_text",
    "speaker",
    "duration",
    "language_id",
    "tone_sequence",
    "tone_style",
)
DEFAULT_LANGUAGE_ID = "twi-asante"

# ---------------------------------------------------------------------------
# Text Normalization, Zero-Leakage ExclusionIndex & High-Precision Fante Filter
# ---------------------------------------------------------------------------
LOOKALIKES = str.maketrans(
    {
        "\u2184": "ɔ",
        "\u2183": "Ɔ",
        "ε": "ɛ",
        "Ε": "Ɛ",
        "ϵ": "ɛ",
        "є": "ɛ",
        "ℇ": "Ɛ",
        "ԑ": "ɛ",
        "Ԑ": "Ɛ",
        "ͻ": "ɔ",
        "ↄ": "ɔ",
        "Ↄ": "Ɔ",
        "ᴐ": "ɔ",
        "\xa0": " ",
        "\u200b": "",
        "\t": " ",
        "‘": "'",
        "’": "'",
        "`": "'",
        "ʼ": "'",
        "“": '"',
        "”": '"',
        "–": "-",
    }
)

_URL_RE = re.compile(r"https?://\S+")
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_NUM_OR_EMPTY_PAREN_RE = re.compile(r"\(\s*\d+(?:st|nd|rd|th)?\s*\)|\(\s*\)", re.IGNORECASE)
_REDUNDANT_ACRONYM_PAREN_RE = re.compile(r"\((?:CPP|UEW|UN|ECG|UK|MMT)\)")
_NPP_NDC_BEFORE_E_RE = re.compile(r"\((?:NPP|NDC)\)(?=\s+[Ɛɛ])")
_LEADING_NDC_CLOSE_RE = re.compile(r"^\s*NDC\)\s*")
_SPOKEN_ACRONYM_PAREN_RE = re.compile(r"\(([A-Za-z]+)\)")
_LIST_PREFIX_RE = re.compile(r"(?:^|(?<=\n)|(?<=[.!?]\s))\s*\d+\.\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ ]+([.,?!;:])")
_ROMANIZE_MAP = str.maketrans({"ɛ": "e", "ε": "e", "ɔ": "o", "ↄ": "o", "ͻ": "o"})
_CTC_SPECIAL_CHARS = frozenset({"|", "*", " ", "\t", "\n"})

# Union of Stage 3 high-precision Fante markers (verified 0/2,848 FP on Asante/Akuapem Twi)
# plus audited Eval-30 Fante patterns (`lebɔ`, `ɔletwa`, `ntar`, `atar`, `kaal`, `ndua`, `kɔ do`, ...)
FANTE_MARKERS: tuple[str, ...] = (
    "hɔn",
    "nnyimpa",
    "nyimpa",
    "wɔdze",
    "ɔdze",
    "yɛdze",
    "dze",
    "mbɔfra",
    "mbofra",
    "mbasiafo",
    "mbenyinfo",
    "mbenyimba",
    "ndzɛmba",
    "adze",
    "ahyɛnsodze",
    "tsena",
    "tsenatsena",
    "tsir",
    "ekyir",
    "enyim",
    "ɔtse",
    "wɔtse",
    "tse",
    "ebien",
    "ɛkor",
    "lebɔ",
    "ɔletwa",
    "ntar",
    "atar",
    "kaal",
    "ndua",
)
_FANTE_WORD_RE = re.compile(r"(?<!\w)(" + "|".join(FANTE_MARKERS) + r")(?!\w)", re.IGNORECASE)
_FANTE_PHRASE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bkɔ\s+do\b", re.IGNORECASE),
    re.compile(r"\bagua\s+do\b", re.IGNORECASE),
    re.compile(r"\bpaake\s+no\s+do\b", re.IGNORECASE),
)
_FANTE_DE_RE = re.compile(r"(?<!\w)dɛ(?!\w)", re.IGNORECASE)
_TWI_SWEET_DE_RE = re.compile(r"(?<!\w)(?:ɛ?n?yɛ|ayɛ)\s+dɛ(?!\w)", re.IGNORECASE)

# BibleTTS text restoration constants (compatible with train_tts_f5.py)
BIBLE_STEM = re.compile(r"^([0-9A-Z]{3})_(\d+)_Verse_(\d+)$")
USFM_TO_VPL = {
    "SNG": "SOL",
    "EZK": "EZE",
    "JOL": "JOE",
    "NAM": "NAH",
    "MRK": "MAR",
    "JHN": "JOH",
    "PHP": "PHI",
    "JAS": "JAM",
    "1JN": "1JO",
    "2JN": "2JO",
    "3JN": "3JO",
}
USFM_MARKER = re.compile(r"^(nd|wj|qs|tcr?\d+|thr?\d+)$")


def normalize_text(text: str) -> str:
    """Normalize Twi text (NFC, lookalikes, collapsed whitespace, no stray tone tags)."""
    raw = strip_surface_tones(str(text or ""), style="auto")
    return " ".join(unicodedata.normalize("NFC", raw).translate(LOOKALIKES).split())


def clean_waxal_text_safe(text: str) -> str:
    """Clean google/WaxalNLP twi_tts transcripts (delegating to waxal_twi_clean if present)."""
    try:
        import waxal_twi_clean as W  # type: ignore[import-not-found]

        return normalize_text(W.clean_waxal_text(text, keep_newlines=False))
    except ImportError:
        pass
    if not text:
        return ""
    t = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")
    t = t.translate(LOOKALIKES).replace("\\", "")
    t = _URL_RE.sub(" ", t)
    t = t.replace("simma [du]", "simma du")
    t = t.replace("Queen Elizabeth [II] wɔ", "Queen Elizabeth a ɔtɔ so mmienu wɔ")
    t = _BRACKET_RE.sub(" ", t)
    t = _NUM_OR_EMPTY_PAREN_RE.sub(" ", t)
    t = _REDUNDANT_ACRONYM_PAREN_RE.sub(" ", t)
    t = _NPP_NDC_BEFORE_E_RE.sub(" ", t)
    t = _LEADING_NDC_CLOSE_RE.sub("", t)
    t = _SPOKEN_ACRONYM_PAREN_RE.sub(r"\1", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    t = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", t)
    t = _LIST_PREFIX_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", t)
    return normalize_text(t)


def is_latin_text(text: str) -> bool:
    """Return True iff every alphabetic character belongs to Latin script."""
    return all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in text)


def normalize_for_match(text: str) -> str:
    """Canonical lowercase accent-free text normalization for leakage matching."""
    t = strip_surface_tones(str(text or ""), style="auto")
    t = unicodedata.normalize("NFC", t).translate(LOOKALIKES).lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"[^\w\s']", " ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def match_sentences(text: str, min_chars: int = 25) -> list[str]:
    """Return normalized constituent sentences with length >= `min_chars`."""
    out: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        n = normalize_for_match(piece)
        if len(n) >= min_chars:
            out.append(n)
    return out


def build_exclusion_blocklist(
    texts: Sequence[str],
    min_sentence_chars: int = 25,
) -> tuple[set[str], set[str]]:
    full = {normalize_for_match(t) for t in texts if normalize_for_match(t)}
    sents = {s for t in texts for s in match_sentences(t, min_sentence_chars)}
    return full, sents


def load_exclusion_texts(path: Path | str) -> list[str]:
    """Load held-out reference texts from JSON/JSONL/TSV/CSV/Parquet/TXT.

    Supports `eval_sentences_30.json` (`text`), `minimal_pairs_40.json` (`twi_text`),
    WAXAL parquet (`transcription`), and Wave 2 JSONLs (`untoned_text`).
    """
    p = Path(path)
    suf = p.suffix.lower()
    text_keys = ("text", "twi_text", "transcription", "sentence", "untoned_text")
    if suf == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        items = obj if isinstance(obj, list) else obj.get("sentences") or obj.get("items") or []
        if not isinstance(items, list):
            raise ValueError(f"Unsupported JSON exclusion structure in {p}")
        out: list[str] = []
        for item in items:
            if isinstance(item, str):
                if item.strip():
                    out.append(item)
            elif isinstance(item, dict):
                for key in text_keys:
                    val = item.get(key)
                    if val:
                        out.append(str(val))
                        break
        return out
    if suf == ".jsonl":
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                for key in text_keys:
                    val = item.get(key)
                    if val:
                        out.append(str(val))
                        break
        return out
    if suf in (".tsv", ".csv"):
        delim = "\t" if suf == ".tsv" else ","
        with open(p, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            cols = reader.fieldnames or []
            col = next((c for c in text_keys if c in cols), None)
            if col is None:
                raise ValueError(f"No text/transcription column in {p} (columns: {cols})")
            return [str(r[col]) for r in reader if r.get(col)]
    if suf == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(p))
        cols = pf.schema_arrow.names
        col = next((c for c in text_keys if c in cols), None)
        if col is None:
            raise ValueError(f"No transcription/text column in {p} (columns: {cols})")
        tab = pq.read_table(str(p), columns=[col])
        return [str(x) for x in tab.column(col).to_pylist() if x]
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


class ExclusionIndex:
    """Strict zero-leakage exclusion index across held-out eval & minimal-pair sources."""

    def __init__(self, min_sentence_chars: int = 25):
        self.min_sentence_chars = int(min_sentence_chars)
        self.by_source: dict[str, tuple[set[str], set[str], int]] = {}
        self.all_full: set[str] = set()
        self.all_sents: set[str] = set()
        self.source_counts: dict[str, dict[str, int]] = {}

    def add_source(
        self,
        name: str,
        texts: Sequence[str],
        *,
        min_sentence_chars: int | None = None,
    ) -> None:
        ms = self.min_sentence_chars if min_sentence_chars is None else int(min_sentence_chars)
        full, sents = build_exclusion_blocklist(texts, ms)
        self.by_source[name] = (full, sents, ms)
        self.all_full.update(full)
        self.all_sents.update(sents)
        self.source_counts[name] = {
            "rows": len(texts),
            "full_unique": len(full),
            "sentences_unique": len(sents),
        }

    def check(self, text: str) -> dict[str, Any] | None:
        """Return match metadata if `text` leaks any held-out full text or constituent sentence."""
        norm = normalize_for_match(text)
        if not norm:
            return None
        padded_norm = f" {norm} "
        full_hit = norm in self.all_full
        matched_sources: list[str] = []
        sent_hit = False
        for name, (s_full, s_sents, ms) in self.by_source.items():
            if norm in s_full:
                matched_sources.append(name)
                continue
            cand_sents = match_sentences(text, ms)
            if any(s in s_sents for s in cand_sents) or any(
                f" {s} " in padded_norm for s in s_sents
            ):
                sent_hit = True
                matched_sources.append(name)
        if not full_hit and not sent_hit:
            return None
        return {"match_type": "full" if full_hit else "sentence", "sources": matched_sources}


def build_wave2_exclusions(
    *,
    eval_30_path: Path | str | None = DEFAULT_EVAL_30_PATH,
    minimal_pairs_path: Path | str | None = DEFAULT_MINIMAL_PAIRS_PATH,
    eval_220_path: Path | str | None = DEFAULT_EVAL_220_PATH,
    waxal_test_file: Path | str | None = None,
    extra_files: Sequence[Path | str] = (),
    load_waxal_test: bool = False,
    min_sentence_chars: int = 25,
    require_explicit_paths: bool = True,
) -> ExclusionIndex:
    """Build the strict zero-leakage exclusion index for Wave 2 Step 2.1 extraction."""
    idx = ExclusionIndex(min_sentence_chars=min_sentence_chars)

    def _maybe_add(
        label: str,
        path_val: Path | str | None,
        default_path: Path,
        ms_override: int | None = None,
    ) -> None:
        if not path_val:
            return
        p = Path(path_val)
        if p.exists():
            idx.add_source(label, load_exclusion_texts(p), min_sentence_chars=ms_override)
        elif require_explicit_paths and Path(path_val) != default_path:
            raise FileNotFoundError(f"Exclusion file not found: {p}")

    _maybe_add("eval_sentences_30", eval_30_path, DEFAULT_EVAL_30_PATH)
    # Minimal-pair sentences are shorter (~17-45 chars), so use 15-char sentence threshold
    _maybe_add("minimal_pairs_40", minimal_pairs_path, DEFAULT_MINIMAL_PAIRS_PATH, ms_override=15)
    _maybe_add("eval_sentences_220", eval_220_path, DEFAULT_EVAL_220_PATH)

    if waxal_test_file:
        p = Path(waxal_test_file)
        if not p.exists():
            raise FileNotFoundError(f"WAXAL test exclusion file not found: {p}")
        idx.add_source("waxal_aka_test", load_exclusion_texts(p))
    elif load_waxal_test:
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download(WAXAL_REPO, WAXAL_AKA_TEST_FILE, repo_type="dataset")
        idx.add_source("waxal_aka_test", load_exclusion_texts(dl))

    for ef in extra_files:
        pe = Path(ef)
        if not pe.exists():
            raise FileNotFoundError(f"Extra exclusion file not found: {pe}")
        idx.add_source(f"extra:{pe.name}", load_exclusion_texts(pe))

    return idx


def fante_markers_in(text: str) -> list[str]:
    """Return high-precision Fante lexical/phonological markers detected in `text`."""
    norm = normalize_text(text)
    if not norm:
        return []
    hits = [m.group(1).lower() for m in _FANTE_WORD_RE.finditer(norm)]
    for pat in _FANTE_PHRASE_RES:
        if pat.search(norm):
            hits.append(pat.pattern)
    masked = _TWI_SWEET_DE_RE.sub(" ", norm)
    if _FANTE_DE_RE.search(masked):
        hits.append("dɛ")
    if _BOOTSTRAP_IS_FANTE_TEXT is not None and not hits and _BOOTSTRAP_IS_FANTE_TEXT(norm):
        hits.append("bootstrap_fante_pattern")
    return hits


def is_fante_utterance(
    text: str,
    *,
    dialect: str | None = None,
    source: str | None = None,
    speaker_id: str | None = None,
) -> bool:
    """Return True if an utterance is Fante by metadata OR lexical markers."""
    for meta in (dialect, source, speaker_id):
        if meta and ("fante" in str(meta).lower() or "fanti" in str(meta).lower() or "fat_" in str(meta).lower()):
            return True
    return bool(fante_markers_in(text))


# ---------------------------------------------------------------------------
# Audio Loading, Resampling & 2-Pass Adaptive-Bounds Praat/Parselmouth F0
# ---------------------------------------------------------------------------
def load_audio_mono(
    audio: Any,
    target_sr: int = ALIGNER_SR,
) -> tuple[np.ndarray, int, float]:
    """Decode WAV/FLAC/bytes/dict/ndarray to mono float32 at `target_sr`.

    Returns `(wav_resampled, target_sr, duration_s)`.
    """
    from scipy.signal import resample_poly

    if isinstance(audio, np.ndarray):
        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1).astype(np.float32)
        sr = int(target_sr)
        dur = float(len(wav) / sr) if sr > 0 else 0.0
        return np.ascontiguousarray(wav, dtype=np.float32), sr, dur

    import soundfile as sf

    if isinstance(audio, dict):
        if audio.get("array") is not None and audio.get("sampling_rate"):
            wav = np.asarray(audio["array"], dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1).astype(np.float32)
            sr = int(audio["sampling_rate"])
        elif audio.get("bytes"):
            data, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
            wav = data.mean(axis=1).astype(np.float32)
        elif audio.get("path"):
            data, sr = sf.read(str(audio["path"]), dtype="float32", always_2d=True)
            wav = data.mean(axis=1).astype(np.float32)
        else:
            raise ValueError("audio dict has no 'array', 'bytes', or 'path'")
    elif isinstance(audio, (bytes, bytearray, memoryview)):
        data, sr = sf.read(io.BytesIO(bytes(audio)), dtype="float32", always_2d=True)
        wav = data.mean(axis=1).astype(np.float32)
    else:
        data, sr = sf.read(str(audio), dtype="float32", always_2d=True)
        wav = data.mean(axis=1).astype(np.float32)

    if len(wav) == 0 or sr <= 0:
        raise ValueError(f"Empty or invalid audio (frames={len(wav)}, sr={sr})")
    dur = float(len(wav) / sr)
    if int(sr) != int(target_sr):
        g = math.gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
        sr = int(target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr), dur


def _fallback_autocorr_f0(
    y: np.ndarray,
    sr: int,
    hop_s: float,
    pitch_floor: float,
    pitch_ceiling: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic NumPy autocorrelation pitch tracker used only if Parselmouth is absent."""
    hop = max(1, int(round(sr * hop_s)))
    win = max(int(round(sr * 0.04)), int(math.ceil(2.5 * sr / max(pitch_floor, 40.0))))
    n_frames = 1 + len(y) // hop
    times = np.arange(n_frames, dtype=np.float64) * hop_s
    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    min_lag = max(1, int(math.floor(sr / max(pitch_ceiling, 80.0))))
    max_lag = min(win // 2, int(math.ceil(sr / max(pitch_floor, 40.0))))
    if max_lag <= min_lag:
        return times, f0

    pad_l = win // 2
    padded = np.pad(y.astype(np.float64), (pad_l, win), mode="constant")
    window = np.hanning(win)
    for i in range(n_frames):
        c = i * hop + pad_l
        seg = padded[c - pad_l : c - pad_l + win] * window
        energy = float(np.dot(seg, seg))
        if energy < 1e-6:
            continue
        spec = np.fft.rfft(seg, n=2 * win)
        ac = np.fft.irfft(spec * np.conj(spec))[: max_lag + 1]
        if ac[0] <= 1e-12:
            continue
        ac_norm = ac / ac[0]
        sub = ac_norm[min_lag : max_lag + 1]
        pk = int(np.argmax(sub))
        if sub[pk] >= 0.45:
            lag = min_lag + pk
            f0[i] = float(sr) / float(lag)
    return times, f0


def extract_f0_track_v2(
    wav: np.ndarray,
    sr: int = ALIGNER_SR,
    *,
    hop_s: float = F0_HOP_S,
    adaptive: bool = True,
    pitch_floor: float = PITCH_FLOOR_HZ,
    pitch_ceiling: float = PITCH_CEILING_HZ,
    speaker_ref_hz: float | None = None,
) -> dict[str, Any]:
    """Extract frame-aligned 10 ms F0 (Hz & speaker-normalized semitones) and intensity.

    Fixes two verified defects from Stage 3 Eval v1 `f0_st()`:
      1. Shifts Praat's pitch track by `t0 = int(round(p.xs()[0] / hop_s))` so frame `i`
         is strictly aligned with `i * hop_s` seconds (eliminating the ~25 ms offset bug).
      2. Runs 2-pass speaker-adaptive pitch bounds `[max(55, 0.55*med), min(500, 2.0*med)]`
         to eliminate octave-halving/doubling errors.
    """
    y64 = np.asarray(wav, dtype=np.float64).reshape(-1)
    hop = max(1, int(round(sr * hop_s)))
    n_frames = 1 + len(y64) // hop
    times_s = np.arange(n_frames, dtype=np.float64) * hop_s
    f0_hz = np.full(n_frames, np.nan, dtype=np.float64)
    intensity_db = np.full(n_frames, -120.0, dtype=np.float64)

    min_samples = int(math.ceil(3.2 * sr / max(float(pitch_floor), 1.0)))
    used_floor = float(pitch_floor)
    used_ceil = float(pitch_ceiling)
    used_backend = "parselmouth"

    if len(y64) < min_samples or not np.any(np.abs(y64) > 0):
        return {
            "times_s": times_s,
            "f0_hz": f0_hz,
            "f0_st": np.full(n_frames, np.nan, dtype=np.float64),
            "intensity_db": intensity_db,
            "ref_hz": float(speaker_ref_hz) if speaker_ref_hz else None,
            "pitch_floor_hz": used_floor,
            "pitch_ceiling_hz": used_ceil,
            "t0_frame_shift": 0,
            "backend": "empty",
        }

    t0_shift = 0
    try:
        import parselmouth

        snd = parselmouth.Sound(y64, sampling_frequency=float(sr))
        p = snd.to_pitch_ac(
            time_step=float(hop_s),
            pitch_floor=float(pitch_floor),
            pitch_ceiling=float(pitch_ceiling),
        )
        if adaptive:
            f1 = p.selected_array["frequency"]
            v1 = f1 > 0
            if int(np.sum(v1)) > 0:
                med1 = float(np.median(f1[v1]))
                used_floor = max(55.0, ADAPTIVE_FLOOR_MULT * med1)
                used_ceil = min(500.0, ADAPTIVE_CEIL_MULT * med1)
                if used_ceil > used_floor + 15.0:
                    try:
                        p = snd.to_pitch_ac(
                            time_step=float(hop_s),
                            pitch_floor=used_floor,
                            pitch_ceiling=used_ceil,
                        )
                    except parselmouth.PraatError:
                        used_floor, used_ceil = float(pitch_floor), float(pitch_ceiling)

        f = p.selected_array["frequency"]
        xs = p.xs()
        if len(f) > 0 and len(xs) > 0:
            t0_shift = int(round(float(xs[0]) / hop_s))
            vals = np.full(len(f), np.nan, dtype=np.float64)
            v = f > 0
            vals[v] = f[v]
            dst_start = max(0, t0_shift)
            src_start = max(0, -t0_shift)
            dst_end = min(n_frames, t0_shift + len(vals))
            if dst_end > dst_start:
                f0_hz[dst_start:dst_end] = vals[src_start : src_start + (dst_end - dst_start)]

        try:
            it = snd.to_intensity(minimum_pitch=max(75.0, used_floor), time_step=float(hop_s))
            iv = it.values[0]
            ixs = it.xs()
            if len(iv) > 0 and len(ixs) > 0:
                it0 = int(round(float(ixs[0]) / hop_s))
                dst_s = max(0, it0)
                src_s = max(0, -it0)
                dst_e = min(n_frames, it0 + len(iv))
                if dst_e > dst_s:
                    intensity_db[dst_s:dst_e] = iv[src_s : src_s + (dst_e - dst_s)]
        except Exception:
            pass
    except Exception:
        used_backend = "numpy_autocorr"
        _, f1 = _fallback_autocorr_f0(y64, sr, hop_s, pitch_floor, pitch_ceiling)
        if adaptive and np.any(np.isfinite(f1)):
            med1 = float(np.nanmedian(f1))
            used_floor = max(55.0, ADAPTIVE_FLOOR_MULT * med1)
            used_ceil = min(500.0, ADAPTIVE_CEIL_MULT * med1)
            _, f0_hz = _fallback_autocorr_f0(y64, sr, hop_s, used_floor, used_ceil)
        else:
            f0_hz = f1

    # Fill RMS-based intensity where Praat intensity is unavailable or edge-padded
    if np.all(intensity_db <= -119.0):
        for i in range(n_frames):
            lo = max(0, i * hop - hop // 2)
            hi = min(len(y64), lo + hop)
            if hi > lo:
                rms = float(np.sqrt(np.mean(y64[lo:hi] ** 2) + 1e-12))
                intensity_db[i] = 20.0 * math.log10(rms)

    voiced = np.isfinite(f0_hz) & (f0_hz > 0)
    ref_hz: float | None = None
    f0_st = np.full(n_frames, np.nan, dtype=np.float64)
    if np.any(voiced):
        ref_hz = (
            float(speaker_ref_hz)
            if (speaker_ref_hz is not None and speaker_ref_hz > 0)
            else float(np.median(f0_hz[voiced]))
        )
        if ref_hz > 0:
            f0_st[voiced] = 12.0 * np.log2(f0_hz[voiced] / ref_hz)

    return {
        "times_s": times_s,
        "f0_hz": f0_hz,
        "f0_st": f0_st,
        "intensity_db": intensity_db,
        "ref_hz": ref_hz,
        "pitch_floor_hz": used_floor,
        "pitch_ceiling_hz": used_ceil,
        "t0_frame_shift": int(t0_shift),
        "backend": used_backend,
    }


# ---------------------------------------------------------------------------
# Vowel-Nucleus / TBU Forced Alignment (MMS CTC + Deterministic CPU Fallback)
# ---------------------------------------------------------------------------
@dataclass
class TBUAlignment:
    tbu_index: int
    char_index: int
    tbu_char: str
    word_index: int
    word_text: str
    tbu_index_in_word: int
    start_s: float
    end_s: float
    nucleus_time_s: float
    f0_st: float | None
    voiced_ratio: float
    align_score: float


def _romanize_char(ch: str, vocab: dict[str, int]) -> str:
    c = unicodedata.normalize("NFC", ch).lower().translate(_ROMANIZE_MAP)
    c = "".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x))
    c = c.translate(_ROMANIZE_MAP)
    return "".join(x for x in c if x in vocab and x not in _CTC_SPECIAL_CHARS)


def _map_tbus_to_words(text: str) -> list[dict[str, Any]]:
    """Map every Akan TBU character position in `text` to its enclosing word & local index."""
    tbu_positions = find_akan_tbu_positions(text)
    word_spans: list[tuple[int, int, str]] = [
        (m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)
    ]
    out: list[dict[str, Any]] = []
    word_tbu_counters: dict[int, int] = defaultdict(int)
    for tbu_idx, pos in enumerate(tbu_positions):
        w_idx = 0
        w_txt = text[pos]
        for j, (ws, we, wt) in enumerate(word_spans):
            if ws <= pos < we:
                w_idx = j
                w_txt = wt
                break
        local_idx = word_tbu_counters[w_idx]
        word_tbu_counters[w_idx] += 1
        out.append(
            {
                "tbu_index": tbu_idx,
                "char_index": pos,
                "tbu_char": text[pos],
                "word_index": w_idx,
                "word_text": w_txt,
                "tbu_index_in_word": local_idx,
            }
        )
    return out


def ctc_align_tbus(
    emission: np.ndarray,
    text: str,
    vocab: dict[str, int],
    blank_id: int,
    duration_s: float,
) -> list[tuple[float, float, float]] | None:
    """Character-level CTC Viterbi forced alignment returning `(start_s, end_s, score)` per TBU.

    Aligns the full romanized character stream of `text` to `(T, V)` CTC log-probabilities and
    extracts exact `[start_s, end_s]` spans for each Akan TBU character index.
    """
    em = np.asarray(emission, dtype=np.float64)
    if em.ndim != 2 or em.shape[0] == 0 or em.shape[1] == 0 or duration_s <= 0:
        return None
    tbu_positions = find_akan_tbu_positions(text)
    if not tbu_positions:
        return []

    tokens: list[int] = []
    char_to_tok_idx: dict[int, int] = {}
    for ch_idx, ch in enumerate(text):
        rom = _romanize_char(ch, vocab)
        if not rom:
            continue
        char_to_tok_idx[ch_idx] = len(tokens)
        for rc in rom:
            tokens.append(int(vocab[rc]))

    n_tok = len(tokens)
    t_len = int(em.shape[0])
    if n_tok == 0:
        return None

    tok_arr = np.asarray(tokens, dtype=np.int64)
    min_frames = n_tok + (int(np.sum(tok_arr[1:] == tok_arr[:-1])) if n_tok > 1 else 0)
    if t_len < min_frames:
        return None

    n_states = 2 * n_tok + 1
    state_tokens = np.full(n_states, int(blank_id), dtype=np.int64)
    state_tokens[1::2] = tok_arr

    skip_allowed = np.zeros(n_states, dtype=bool)
    if n_tok > 1:
        skip_allowed[3::2] = tok_arr[1:] != tok_arr[:-1]

    neg_inf = -1e30
    prev = np.full(n_states, neg_inf, dtype=np.float64)
    prev[0] = em[0, blank_id]
    prev[1] = em[0, tok_arr[0]]

    backptr = np.zeros((t_len, n_states), dtype=np.int8)
    step1 = np.empty(n_states, dtype=np.float64)
    step2 = np.empty(n_states, dtype=np.float64)

    for t in range(1, t_len):
        step1[0] = neg_inf
        step1[1:] = prev[:-1]
        step2[:2] = neg_inf
        step2[2:] = np.where(skip_allowed[2:], prev[:-2], neg_inf)

        best = prev.copy()
        bp = np.zeros(n_states, dtype=np.int8)

        m1 = step1 > best
        best[m1] = step1[m1]
        bp[m1] = 1

        m2 = step2 > best
        best[m2] = step2[m2]
        bp[m2] = 2

        backptr[t] = bp
        prev = best + em[t, state_tokens]

    end_state = n_states - 1 if prev[n_states - 1] >= prev[n_states - 2] else n_states - 2
    if prev[end_state] <= neg_inf * 0.5:
        return None

    path = np.empty(t_len, dtype=np.int32)
    s = int(end_state)
    for t in range(t_len - 1, -1, -1):
        path[t] = s
        if t > 0:
            s -= int(backptr[t, s])

    char_start = np.full(n_tok, -1, dtype=np.int32)
    char_end = np.full(n_tok, -1, dtype=np.int32)
    odd_mask = (path & 1) == 1
    odd_frames = np.nonzero(odd_mask)[0]
    odd_chars = (path[odd_frames] - 1) >> 1
    if len(odd_frames) == 0:
        return None

    change_idx = np.nonzero(np.concatenate(([True], odd_chars[1:] != odd_chars[:-1])))[0]
    for pos_i, start_pos in enumerate(change_idx):
        c_idx = int(odd_chars[start_pos])
        end_pos = int(change_idx[pos_i + 1] - 1) if pos_i + 1 < len(change_idx) else len(odd_frames) - 1
        char_start[c_idx] = int(odd_frames[start_pos])
        char_end[c_idx] = int(odd_frames[end_pos]) + 1

    if np.any(char_start < 0):
        return None

    frame_dt = float(duration_s) / float(t_len)
    frame_scores = em[np.arange(t_len), state_tokens[path]]

    spans: list[tuple[float, float, float]] = []
    for k_i, ch_pos in enumerate(tbu_positions):
        tok_idx = char_to_tok_idx.get(ch_pos)
        if tok_idx is not None:
            sf = int(char_start[tok_idx])
            ef = max(sf + 1, int(char_end[tok_idx]))
            s_state = 2 * tok_idx + 1
            seg_mask = path[sf:ef] == s_state
            sc = float(np.mean(frame_scores[sf:ef][seg_mask])) if np.any(seg_mask) else 0.0
            spans.append((sf * frame_dt, min(duration_s, ef * frame_dt), sc))
        else:
            frac_s = k_i / float(len(tbu_positions))
            frac_e = (k_i + 1) / float(len(tbu_positions))
            spans.append((frac_s * duration_s, frac_e * duration_s, -5.0))
    return spans


def _refine_tbu_nucleus_and_f0(
    start_s: float,
    end_s: float,
    f0_track: dict[str, Any],
    *,
    fallback_window_s: float = 0.035,
) -> tuple[float, float | None, float]:
    """Locate the vowel-nucleus timestamp inside `[start_s, end_s]` and compute median F0 (st)."""
    times = f0_track["times_s"]
    f0_st = f0_track["f0_st"]
    intensity = f0_track["intensity_db"]
    if len(times) == 0:
        return float(0.5 * (start_s + end_s)), None, 0.0

    # Expand very narrow spans (e.g. single 20 ms CTC frame) slightly for stable pitch reading
    pad = 0.015 if (end_s - start_s) < 0.04 else 0.0
    lo_s = max(0.0, start_s - pad)
    hi_s = min(float(times[-1]) + F0_HOP_S, end_s + pad)
    mask = (times >= lo_s) & (times <= hi_s)
    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        nearest = int(np.argmin(np.abs(times - 0.5 * (start_s + end_s))))
        val = float(f0_st[nearest]) if np.isfinite(f0_st[nearest]) else None
        return float(times[nearest]), val, 1.0 if val is not None else 0.0

    sub_f0 = f0_st[idxs]
    sub_int = intensity[idxs]
    voiced_mask = np.isfinite(sub_f0)
    voiced_ratio = float(np.mean(voiced_mask))

    if np.any(voiced_mask):
        voiced_idxs = idxs[voiced_mask]
        best_local = int(np.argmax(intensity[voiced_idxs]))
        nuc_idx = int(voiced_idxs[best_local])
        nuc_t = float(times[nuc_idx])
        # Sample inner nucleus window around peak (trimming consonant edge transitions)
        win = (times >= max(lo_s, nuc_t - 0.02)) & (times <= min(hi_s, nuc_t + fallback_window_s))
        win_vals = f0_st[win]
        win_vals = win_vals[np.isfinite(win_vals)]
        if len(win_vals) == 0:
            win_vals = sub_f0[voiced_mask]
        med_f0 = float(np.median(win_vals)) if len(win_vals) > 0 else None
        return nuc_t, med_f0, voiced_ratio

    nuc_idx = int(idxs[int(np.argmax(sub_int))])
    return float(times[nuc_idx]), None, 0.0


def fallback_align_tbus(
    wav: np.ndarray,
    sr: int,
    text: str,
    f0_track: dict[str, Any],
) -> list[tuple[float, float, float]]:
    """Deterministic acoustic intensity-peak & active-speech TBU aligner (CPU fallback).

    Uses voiced intensity peaks to anchor syllable nuclei when peak count matches or is close
    to the orthographic TBU count, and falls back to monotonic active-speech allocation
    otherwise so every TBU receives a deterministic, strictly ordered `[start_s, end_s]` span.
    """
    from scipy.signal import find_peaks

    tbu_positions = find_akan_tbu_positions(text)
    n_tbu = len(tbu_positions)
    duration_s = float(len(wav)) / float(sr) if sr > 0 else 0.0
    if n_tbu == 0 or duration_s <= 0:
        return []

    times = f0_track["times_s"]
    f0_st = f0_track["f0_st"]
    intensity = f0_track["intensity_db"]

    if len(times) > 4:
        # Smooth slightly and locate intensity peaks corresponding to syllable nuclei
        min_dist = max(1, int(round(0.08 / F0_HOP_S)))
        peaks, _ = find_peaks(intensity, prominence=2.0, distance=min_dist)
        voiced_peaks = [
            int(pk)
            for pk in peaks
            if np.any(np.isfinite(f0_st[max(0, pk - 2) : min(len(f0_st), pk + 5)]))
        ]
    else:
        voiced_peaks = []

    # Active speech bounds (avoid leading/trailing silence)
    voiced_frames = np.flatnonzero(np.isfinite(f0_st))
    if len(voiced_frames) > 0:
        act_start = max(0.0, float(times[voiced_frames[0]]) - 0.03)
        act_end = min(duration_s, float(times[voiced_frames[-1]]) + 0.03)
    else:
        act_start, act_end = 0.0, duration_s
    if act_end <= act_start + 1e-3:
        act_start, act_end = 0.0, duration_s

    if len(voiced_peaks) == n_tbu:
        # Exact 1-to-1 peak-to-TBU match: build non-overlapping spans centered on each peak
        peak_times = [float(times[pk]) for pk in voiced_peaks]
        spans: list[tuple[float, float, float]] = []
        for i, pt in enumerate(peak_times):
            lo = act_start if i == 0 else 0.5 * (peak_times[i - 1] + pt)
            hi = act_end if i == n_tbu - 1 else 0.5 * (pt + peak_times[i + 1])
            lo = max(0.0, min(lo, pt - 0.02))
            hi = min(duration_s, max(hi, pt + 0.04))
            spans.append((lo, hi, -0.25))
        return spans

    if len(voiced_peaks) > n_tbu:
        # Deterministically select the `n_tbu` strongest peaks while preserving temporal order
        ranked = sorted(voiced_peaks, key=lambda p: (-float(intensity[p]), p))[:n_tbu]
        selected = sorted(ranked)
        peak_times = [float(times[pk]) for pk in selected]
        spans = []
        for i, pt in enumerate(peak_times):
            lo = act_start if i == 0 else 0.5 * (peak_times[i - 1] + pt)
            hi = act_end if i == n_tbu - 1 else 0.5 * (pt + peak_times[i + 1])
            lo = max(0.0, min(lo, pt - 0.02))
            hi = min(duration_s, max(hi, pt + 0.04))
            spans.append((lo, hi, -0.6))
        return spans

    # Proportional allocation within active speech using character position along untoned text
    text_len = max(1, len(text))
    act_dur = act_end - act_start
    rel_pos = [(pos + 0.5) / float(text_len) for pos in tbu_positions]
    lo_r, hi_r = rel_pos[0], rel_pos[-1]
    if hi_r > lo_r + 1e-6:
        centers = [
            act_start + (0.05 + 0.90 * ((r - lo_r) / (hi_r - lo_r))) * act_dur for r in rel_pos
        ]
    else:
        centers = [act_start + (i + 0.5) / float(n_tbu) * act_dur for i in range(n_tbu)]

    # Snap each center to nearest unused voiced peak if close
    if voiced_peaks:
        peak_times = [float(times[pk]) for pk in voiced_peaks]
        used: set[int] = set()
        snapped = list(centers)
        max_snap = max(0.06, 0.45 * act_dur / float(max(1, n_tbu)))
        for i, c in enumerate(centers):
            best_j = -1
            best_d = max_snap
            for j, pt in enumerate(peak_times):
                if j in used:
                    continue
                d = abs(pt - c)
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j >= 0:
                snapped[i] = peak_times[best_j]
                used.add(best_j)
        # Ensure strict monotonicity
        for i in range(1, len(snapped)):
            if snapped[i] <= snapped[i - 1]:
                snapped[i] = min(act_end, snapped[i - 1] + 0.02)
        centers = snapped

    spans = []
    half_w = 0.5 * act_dur / float(max(1, n_tbu))
    for i, c in enumerate(centers):
        lo = max(act_start, (centers[i - 1] + c) * 0.5 if i > 0 else c - half_w)
        hi = min(act_end, (c + centers[i + 1]) * 0.5 if i + 1 < n_tbu else c + half_w)
        if hi <= lo + 0.01:
            hi = min(duration_s, lo + 0.02)
        spans.append((lo, hi, -1.0))
    return spans


class TBUForcedAligner:
    """Vowel-nucleus / TBU forced aligner supporting MMS/Wav2Vec2 CTC + CPU fallback."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        model_id: str = DEFAULT_ALIGNER_MODEL,
        device: str = "auto",
    ):
        if backend not in ("auto", "mms", "wav2vec2", "fallback"):
            raise ValueError(f"Unsupported aligner backend: {backend!r}")
        self.requested_backend = backend
        self.model_id = model_id
        self.requested_device = device
        self.active_backend: str = "fallback" if backend == "fallback" else "uninitialized"
        self._model = None
        self._tokenizer = None
        self._vocab: dict[str, int] = {}
        self._blank_id: int = 0
        self._device: str = "cpu"
        self._dtype = None

    def _try_load_ctc(self) -> bool:
        if self._model is not None:
            return True
        if self.requested_backend == "fallback":
            self.active_backend = "fallback"
            return False
        try:
            import torch
            from transformers import AutoModelForCTC, AutoTokenizer

            if self.requested_device == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = str(self.requested_device)
            if self._device.startswith("cuda") and torch.cuda.is_available():
                self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                self._device = "cpu"
                self._dtype = torch.float32

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = (
                AutoModelForCTC.from_pretrained(self.model_id)
                .to(device=self._device, dtype=self._dtype)
                .eval()
            )
            self._vocab = {str(k): int(v) for k, v in self._tokenizer.get_vocab().items()}
            pad_id = getattr(self._model.config, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self._tokenizer, "pad_token_id", 0)
            self._blank_id = int(pad_id if pad_id is not None else 0)
            self.active_backend = "mms"
            return True
        except Exception:
            if self.requested_backend in ("mms", "wav2vec2"):
                raise
            self.active_backend = "fallback"
            return False

    def _get_emissions(self, wav_16k: np.ndarray, window_sec: float = 30.0, overlap_sec: float = 2.0) -> np.ndarray:
        import torch

        wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        win_samples = max(1, int(round(window_sec * ALIGNER_SR)))
        ov_samples = max(0, min(win_samples // 2, int(round(overlap_sec * ALIGNER_SR))))
        stride_samples = max(1, win_samples - ov_samples)

        def _infer(seg: np.ndarray) -> np.ndarray:
            std = float(np.std(seg))
            if std > 1e-6:
                seg = (seg - float(np.mean(seg))) / math.sqrt(float(np.var(seg)) + 1e-7)
            inp = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
            inp = inp.to(device=self._device, dtype=self._dtype)
            with torch.inference_mode():
                logits = self._model(inp).logits[0]
                return torch.log_softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float32)

        if len(wav) <= win_samples:
            return _infer(wav)

        pieces: list[np.ndarray] = []
        start = 0
        total = len(wav)
        while start < total:
            end = min(total, start + win_samples)
            seg = wav[start:end]
            if len(seg) < int(0.1 * ALIGNER_SR) and pieces:
                break
            em = _infer(seg)
            t_c = int(em.shape[0])
            if t_c > 0:
                fps = t_c / (len(seg) / float(ALIGNER_SR))
                half_ov = int(round((ov_samples / (2.0 * ALIGNER_SR)) * fps))
                trim_l = 0 if start == 0 else min(half_ov, max(0, t_c - 1))
                trim_r = t_c if end >= total else max(trim_l + 1, t_c - half_ov)
                pieces.append(em[trim_l:trim_r])
            if end >= total:
                break
            start += stride_samples
        return np.concatenate(pieces, axis=0) if pieces else np.zeros((0, len(self._vocab)), dtype=np.float32)

    def align(
        self,
        wav_16k: np.ndarray,
        text: str,
        f0_track: dict[str, Any],
        *,
        sr: int = ALIGNER_SR,
        emission_override: np.ndarray | None = None,
        vocab_override: dict[str, int] | None = None,
        blank_id_override: int = 0,
    ) -> list[TBUAlignment]:
        """Align every Akan TBU in `text` to `[start_s, end_s]`, `nucleus_time_s`, and `f0_st`."""
        tbu_meta = _map_tbus_to_words(text)
        if not tbu_meta:
            return []
        duration_s = float(len(wav_16k)) / float(sr) if sr > 0 else 0.0

        raw_spans: list[tuple[float, float, float]] | None = None
        if emission_override is not None and vocab_override is not None:
            raw_spans = ctc_align_tbus(
                emission_override, text, vocab_override, blank_id_override, duration_s
            )
        elif self._try_load_ctc():
            em = self._get_emissions(wav_16k)
            raw_spans = ctc_align_tbus(em, text, self._vocab, self._blank_id, duration_s)

        if raw_spans is None or len(raw_spans) != len(tbu_meta):
            raw_spans = fallback_align_tbus(wav_16k, sr, text, f0_track)

        aligned: list[TBUAlignment] = []
        for meta, (start_s, end_s, score) in zip(tbu_meta, raw_spans):
            nuc_t, f0_val, voiced_ratio = _refine_tbu_nucleus_and_f0(start_s, end_s, f0_track)
            aligned.append(
                TBUAlignment(
                    tbu_index=int(meta["tbu_index"]),
                    char_index=int(meta["char_index"]),
                    tbu_char=str(meta["tbu_char"]),
                    word_index=int(meta["word_index"]),
                    word_text=str(meta["word_text"]),
                    tbu_index_in_word=int(meta["tbu_index_in_word"]),
                    start_s=float(start_s),
                    end_s=float(end_s),
                    nucleus_time_s=float(nuc_t),
                    f0_st=f0_val,
                    voiced_ratio=float(voiced_ratio),
                    align_score=float(score),
                )
            )
        return aligned


# ---------------------------------------------------------------------------
# Wiktionary Gold Lexicon & Amos 60-Syllable Calibration Loaders
# ---------------------------------------------------------------------------
class WiktionaryToneLexicon:
    """Asante-prioritized lookup over the 208-page Wiktionary Akan tone lexicon."""

    _DIALECT_PRIORITY = {"Asante": 0, "Twi": 1, "Akan": 2, "Akuapem": 3}

    def __init__(self, entries: Sequence[dict[str, Any]] = ()):
        self.word_tones: dict[str, list[str]] = {}
        self.ambiguous_words: set[str] = set()
        self.raw_entry_count = len(entries)
        self._index_entries(entries)

    def _index_entries(self, entries: Sequence[dict[str, Any]]) -> None:
        grouped: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
        for e in entries:
            dialect = str(e.get("dialect") or "Akan")
            if dialect.lower() == "fante":
                continue
            orth = normalize_text(str(e.get("orthography") or "")).lower()
            if not orth or orth.startswith("-") or orth.endswith("-") or " " in orth:
                continue
            tones = [str(t) for t in (e.get("tone_sequence") or [])]
            if not tones or any(t not in VALID_TONE_LABELS for t in tones):
                continue
            tbus = find_akan_tbu_positions(orth)
            if len(tbus) != len(tones):
                continue
            prio = self._DIALECT_PRIORITY.get(dialect, 4)
            grouped[orth].append((prio, tones))

        for orth, cands in grouped.items():
            best_prio = min(p for p, _ in cands)
            best_seqs = {tuple(seq) for p, seq in cands if p == best_prio}
            if len(best_seqs) == 1:
                self.word_tones[orth] = list(next(iter(best_seqs)))
            else:
                self.ambiguous_words.add(orth)

    @classmethod
    def from_json(cls, path: Path | str | None) -> "WiktionaryToneLexicon":
        if not path:
            return cls([])
        p = Path(path)
        if not p.exists():
            return cls([])
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data.get("entries", []) if isinstance(data, dict) else data
        return cls(entries)

    def lookup_word(self, word: str) -> list[str] | None:
        clean = re.sub(r"^[^\w]+|[^\w]+$", "", normalize_text(word).lower())
        if not clean:
            return None
        return self.word_tones.get(clean)


def load_amos_calibration_items(path: Path | str | None) -> list[dict[str, Any]]:
    """Load labeled items from an Amos calibration/validation JSON (matching bootstrap template).

    Accepts items where `amos_gold_tone` (or `gold_tone`) is in `{"H", "L", "!H"}` and
    `abstain_reason` is null/empty.
    """
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    raw_items = data.get("items", []) if isinstance(data, dict) else data
    out: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        if item.get("abstain_reason"):
            continue
        gold = item.get("amos_gold_tone") or item.get("gold_tone")
        if gold in VALID_TONE_LABELS:
            rec = dict(item)
            rec["amos_gold_tone"] = str(gold)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Prosodic Feature Extraction (for AfriHuBERT Vowel Probe & ToneCL CNN)
# ---------------------------------------------------------------------------
def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)


def extract_tonecl_patches(
    alignments: Sequence[TBUAlignment],
    f0_track: dict[str, Any],
    hmm_decoded: dict[str, Any],
    *,
    patch_frames: int = TONECL_PATCH_FRAMES,
    context_pad_s: float = 0.04,
) -> np.ndarray:
    """Extract `(N_tbu, 5, patch_frames)` local prosodic contour patches for ToneCL CNN.

    Channels:
      0: speaker-normalized `f0_st` (linearly interpolated over unvoiced frames)
      1: phrase-detrended `f0_resid_st` (using HMM slope & intercept)
      2: local pitch derivative `delta_f0` + transition step from previous TBU
      3: voiced mask `{0.0, 1.0}`
      4: normalized intensity contour
    """
    n_tbu = len(alignments)
    patches = np.zeros((n_tbu, TONECL_PATCH_CHANNELS, patch_frames), dtype=np.float32)
    if n_tbu == 0:
        return patches

    times = f0_track["times_s"]
    f0_st = f0_track["f0_st"]
    intensity = f0_track["intensity_db"]
    slope = float(hmm_decoded.get("slope_st_per_s", 0.0))
    intercept = float(hmm_decoded.get("intercept_st", 0.0))
    t_ref0 = float(alignments[0].nucleus_time_s) if alignments else 0.0

    # Normalize intensity across utterance
    fin_int = intensity[np.isfinite(intensity) & (intensity > -110.0)]
    int_mean = float(np.mean(fin_int)) if len(fin_int) else -30.0
    int_std = float(np.std(fin_int)) + 1e-5 if len(fin_int) else 10.0

    hmm_resids = hmm_decoded.get("f0_resid_st") or [None] * n_tbu
    hmm_deltas = hmm_decoded.get("delta_f0_st") or [None] * n_tbu

    for i, al in enumerate(alignments):
        lo_s = max(0.0, al.start_s - context_pad_s)
        hi_s = max(lo_s + 0.04, al.end_s + context_pad_s)
        grid = np.linspace(lo_s, hi_s, patch_frames, dtype=np.float64)

        if len(times) >= 2:
            raw_f0 = np.interp(grid, times, np.nan_to_num(f0_st, nan=0.0))
            voiced_f = np.interp(grid, times, np.isfinite(f0_st).astype(np.float64)) >= 0.5
            # Interpolate across unvoiced gaps using voiced frames inside utterance if available
            v_all = np.flatnonzero(np.isfinite(f0_st))
            if len(v_all) >= 2:
                interp_f0 = np.interp(grid, times[v_all], f0_st[v_all])
            elif len(v_all) == 1:
                interp_f0 = np.full(patch_frames, float(f0_st[v_all[0]]), dtype=np.float64)
            else:
                interp_f0 = raw_f0
            int_patch = (np.interp(grid, times, intensity) - int_mean) / int_std
        else:
            val = float(al.f0_st) if al.f0_st is not None else 0.0
            interp_f0 = np.full(patch_frames, val, dtype=np.float64)
            voiced_f = np.full(patch_frames, al.f0_st is not None, dtype=bool)
            int_patch = np.zeros(patch_frames, dtype=np.float64)

        resid_patch = interp_f0 - slope * (grid - t_ref0) - intercept
        if hmm_resids[i] is not None and not np.any(voiced_f):
            resid_patch = np.full(patch_frames, float(hmm_resids[i]), dtype=np.float64)

        df0_local = np.gradient(resid_patch)
        step_prev = float(hmm_deltas[i]) if hmm_deltas[i] is not None else 0.0
        # Encode inter-syllable transition step cleanly in channel 2
        delta_ch = df0_local + (step_prev / 4.0)

        patches[i, 0] = np.clip(interp_f0 / 6.0, -3.0, 3.0)
        patches[i, 1] = np.clip(resid_patch / 4.0, -3.0, 3.0)
        patches[i, 2] = np.clip(delta_ch / 2.0, -3.0, 3.0)
        patches[i, 3] = voiced_f.astype(np.float32)
        patches[i, 4] = np.clip(int_patch, -3.0, 3.0)

    return patches


def extract_spectral_prosodic_features(
    alignments: Sequence[TBUAlignment],
    f0_track: dict[str, Any],
    hmm_decoded: dict[str, Any],
) -> np.ndarray:
    """Extract deterministic 16-dim acoustic vowel features per TBU (CPU proxy for AfriHuBERT)."""
    n_tbu = len(alignments)
    feats = np.zeros((n_tbu, 16), dtype=np.float32)
    if n_tbu == 0:
        return feats

    resids = [float(r) if r is not None else 0.0 for r in (hmm_decoded.get("f0_resid_st") or [0.0] * n_tbu)]
    deltas = [float(d) if d is not None else 0.0 for d in (hmm_decoded.get("delta_f0_st") or [0.0] * n_tbu)]
    terraces = [float(t) if t is not None else 0.0 for t in (hmm_decoded.get("terrace_levels") or [0.0] * n_tbu)]
    slope = float(hmm_decoded.get("slope_st_per_s", 0.0))

    times = f0_track["times_s"]
    f0_st = f0_track["f0_st"]
    intensity = f0_track["intensity_db"]

    for i, al in enumerate(alignments):
        r_cur = resids[i]
        r_prev = resids[i - 1] if i > 0 else r_cur
        r_next = resids[i + 1] if i + 1 < n_tbu else r_cur
        d_prev = deltas[i]
        d_next = (r_next - r_cur) if i + 1 < n_tbu else 0.0
        pos_norm = i / float(max(1, n_tbu - 1)) if n_tbu > 1 else 0.0
        is_initial = 1.0 if i == 0 else 0.0
        is_final = 1.0 if i == n_tbu - 1 else 0.0
        dur = max(0.01, al.end_s - al.start_s)

        # Within-vowel F0 trajectory (early vs late nucleus)
        f0_slope_in = 0.0
        f0_iqr = 0.0
        rel_int = 0.0
        if len(times) > 0:
            mask = (times >= al.start_s) & (times <= al.end_s)
            vals = f0_st[mask]
            v = vals[np.isfinite(vals)]
            if len(v) >= 2:
                f0_slope_in = float(v[-1] - v[0])
                f0_iqr = float(np.percentile(v, 75) - np.percentile(v, 25))
            im = intensity[mask]
            if len(im) > 0:
                rel_int = float(np.mean(im)) / 50.0

        # Running H-ceiling estimate up to i-1 (crucial for distinguishing !H from L and H)
        if i > 0:
            prev_max = max(resids[:i])
            drop_from_prev_h = r_cur - prev_max
        else:
            drop_from_prev_h = 0.0

        feats[i] = np.array(
            [
                r_cur / 4.0,
                r_prev / 4.0,
                r_next / 4.0,
                d_prev / 4.0,
                d_next / 4.0,
                drop_from_prev_h / 4.0,
                (r_cur - r_prev) / 4.0,
                (al.f0_st / 6.0) if al.f0_st is not None else 0.0,
                f0_slope_in / 4.0,
                f0_iqr / 4.0,
                al.voiced_ratio,
                min(dur, 0.6) / 0.3,
                pos_norm,
                is_initial,
                is_final,
                (slope / 2.0) + 0.1 * terraces[i] + 0.05 * rel_int,
            ],
            dtype=np.float32,
        )
    return feats


def features_from_calibration_item(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize `(hubert_proxy_feat[16], tonecl_patch[5, 16])` from scalar calibration fields.

    Used when an Amos calibration item has `f0_st_norm` / `prev_syllable_tone` populated
    without an audio file on disk (e.g. fast offline calibration or synthetic unit tests).
    """
    f0_norm = float(item.get("f0_st_norm") or 0.0)
    prev_tone = item.get("prev_syllable_tone")
    syl_idx = int(item.get("syllable_index_in_phrase") or 0)
    is_init = 1.0 if syl_idx == 0 or prev_tone is None else 0.0

    if prev_tone == "H":
        prev_f0 = 2.0
    elif prev_tone == "!H":
        prev_f0 = 0.35
    elif prev_tone == "L":
        prev_f0 = -2.0
    else:
        prev_f0 = f0_norm

    d_prev = 0.0 if is_init > 0.5 else (f0_norm - prev_f0)
    drop_from_h = 0.0 if is_init > 0.5 else (f0_norm - max(prev_f0, 2.0 if prev_tone in ("H", "!H") else f0_norm))

    feat = np.array(
        [
            f0_norm / 4.0,
            prev_f0 / 4.0,
            f0_norm / 4.0,
            d_prev / 4.0,
            0.0,
            drop_from_h / 4.0,
            d_prev / 4.0,
            f0_norm / 6.0,
            0.0,
            0.0,
            1.0,
            0.5,
            min(syl_idx, 12) / 12.0,
            is_init,
            0.0,
            -0.25,
        ],
        dtype=np.float32,
    )

    patch = np.zeros((TONECL_PATCH_CHANNELS, TONECL_PATCH_FRAMES), dtype=np.float32)
    patch[0, :] = np.clip(f0_norm / 6.0, -3.0, 3.0)
    patch[1, :] = np.clip(f0_norm / 4.0, -3.0, 3.0)
    patch[2, :] = np.clip((d_prev / 4.0) / 2.0, -3.0, 3.0)
    patch[3, :] = 1.0
    patch[4, :] = np.sin(np.pi * np.linspace(0.0, 1.0, TONECL_PATCH_FRAMES)).astype(np.float32)
    return feat, patch


# ---------------------------------------------------------------------------
# Component (a): 3-State Akan Viterbi / HMM Tone Component
# ---------------------------------------------------------------------------
class ViterbiHMMComponent:
    """Wrapper around `twi_tone_bootstrap.decode_akan_tones_viterbi` yielding calibrated posteriors."""

    def __init__(self, config: AkanViterbiConfig | None = None):
        self.config = config or AkanViterbiConfig()

    def calibrate_from_observations(
        self,
        f0_values_by_tone: dict[str, list[float]],
        downstep_drops: Sequence[float] = (),
    ) -> dict[str, float]:
        """Update HMM emission means `(mu_h, mu_l, downstep_st)` within Akan-safe bounds."""
        mu_h = self.config.mu_h
        mu_l = self.config.mu_l
        ds = self.config.downstep_st

        if len(f0_values_by_tone.get("H", [])) >= 3:
            mu_h = float(np.clip(np.median(f0_values_by_tone["H"]), 0.8, 4.0))
        if len(f0_values_by_tone.get("L", [])) >= 3:
            mu_l = float(np.clip(np.median(f0_values_by_tone["L"]), -4.5, -0.8))
        if mu_h - mu_l < 2.0:
            mid = 0.5 * (mu_h + mu_l)
            mu_h, mu_l = mid + 1.25, mid - 1.25
        if len(downstep_drops) >= 3:
            ds = float(np.clip(np.median(downstep_drops), 1.0, 2.8))
        elif len(f0_values_by_tone.get("!H", [])) >= 3:
            med_dh = float(np.median(f0_values_by_tone["!H"]))
            ds = float(np.clip(mu_h - med_dh, 1.0, 2.8))

        self.config = AkanViterbiConfig(
            mu_h=mu_h,
            mu_l=mu_l,
            downstep_st=ds,
            l_terrace_factor=self.config.l_terrace_factor,
            min_hl_gap_st=self.config.min_hl_gap_st,
            sigma_f0=self.config.sigma_f0,
            sigma_df0=self.config.sigma_df0,
            sigma_intercept_prior=self.config.sigma_intercept_prior,
            max_downsteps=self.config.max_downsteps,
            slope_min=self.config.slope_min,
            slope_max=self.config.slope_max,
            init_probs=self.config.init_probs,
            trans_from_h=self.config.trans_from_h,
            trans_from_l=self.config.trans_from_l,
            trans_from_downstep_h=self.config.trans_from_downstep_h,
            refinement_iters=self.config.refinement_iters,
        )
        return {"mu_h": mu_h, "mu_l": mu_l, "downstep_st": ds}

    def predict(
        self,
        observations: Sequence[tuple[float, float | None]],
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Run Viterbi HMM decoding and compute per-TBU 3-class posterior probabilities `(N, 3)`."""
        decoded = decode_akan_tones_viterbi(observations, config=self.config)
        n_obs = len(observations)
        probs = np.full((n_obs, 3), 1.0 / 3.0, dtype=np.float64)
        if n_obs == 0:
            return decoded, probs

        means = _build_terrace_means(self.config)
        tones = decoded["tones"]
        terraces = decoded["terrace_levels"]
        resids = decoded["f0_resid_st"]
        deltas = decoded["delta_f0_st"]

        trans_rows = (
            self.config.trans_from_h,
            self.config.trans_from_l,
            self.config.trans_from_downstep_h,
        )

        prev_tone_id: int | None = None
        prev_d = 0
        for i in range(n_obs):
            ri = resids[i]
            di = deltas[i]
            if ri is None:
                # Unvoiced abstention: uniform over legal states (no !H if initial or after L)
                if prev_tone_id is None or prev_tone_id == 1:
                    probs[i] = np.array([0.5, 0.5, 0.0], dtype=np.float64)
                else:
                    probs[i] = np.array([0.45, 0.45, 0.10], dtype=np.float64)
                continue

            d_cur = int(terraces[i]) if terraces[i] is not None else prev_d
            # If Viterbi chose !H at i, its terrace was incremented from prev_d -> prev_d + 1
            d_base = max(0, d_cur - 1) if tones[i] == "!H" else d_cur
            logits = np.full(3, -1e9, dtype=np.float64)

            for c in range(3):
                if prev_tone_id is None:
                    tr_p = self.config.init_probs[c]
                    c_d = 0
                else:
                    tr_p = trans_rows[prev_tone_id][c]
                    c_d = min(self.config.max_downsteps, prev_d + 1) if c == 2 else prev_d
                if tr_p <= 0.0:
                    continue
                if c == 2 and (prev_tone_id is None or prev_tone_id == 1):
                    continue
                mu_c = float(means[c_d, c])
                ll = _log_prob_safe(tr_p) + _log_gauss(float(ri), mu_c, self.config.sigma_f0)
                if prev_tone_id is not None and di is not None:
                    mu_prev = float(means[prev_d, prev_tone_id])
                    exp_df0 = mu_c - mu_prev
                    ll += _log_gauss(float(di), exp_df0, self.config.sigma_df0)
                logits[c] = ll

            valid_c = logits > -1e8
            if np.any(valid_c):
                p_row = np.zeros(3, dtype=np.float64)
                sub = logits[valid_c]
                sub = sub - np.max(sub)
                ex = np.exp(sub)
                p_row[valid_c] = ex / np.sum(ex)
                probs[i] = p_row
            else:
                probs[i] = np.array([0.5, 0.5, 0.0], dtype=np.float64)

            if tones[i] in TONE_TO_IDX:
                prev_tone_id = TONE_TO_IDX[str(tones[i])]
                prev_d = d_cur
            else:
                prev_d = d_base

        return decoded, probs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ViterbiHMMComponent":
        cfg_kwargs = dict(data)
        for key in ("init_probs", "trans_from_h", "trans_from_l", "trans_from_downstep_h"):
            if key in cfg_kwargs and isinstance(cfg_kwargs[key], list):
                cfg_kwargs[key] = tuple(float(x) for x in cfg_kwargs[key])
        return cls(AkanViterbiConfig(**cfg_kwargs))


# ---------------------------------------------------------------------------
# Component (b): Continuous `AfriHuBERT` Mid-Layer Vowel Probe
# ---------------------------------------------------------------------------
def _fit_multinomial_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
    *,
    l2_reg: float = 1e-2,
    max_iter: int = 250,
    lr: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic L2-regularized 3-class multinomial logistic regression (pure NumPy)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, d = X.shape
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xn = (X - mean) / std

    w_sample = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w_sample = w_sample / max(float(np.sum(w_sample)), 1e-9)

    W = np.zeros((d, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    # Try scipy L-BFGS-B for rapid exact convergence; fall back to momentum GD if unavailable
    try:
        from scipy.optimize import minimize

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            Wm = params[: d * 3].reshape(d, 3)
            bv = params[d * 3 :]
            logits = Xn @ Wm + bv
            probs = _softmax_rows(logits)
            ce = -np.sum(w_sample * np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
            loss = float(ce + 0.5 * l2_reg * np.sum(Wm * Wm))
            diff = (probs - Y_oh) * w_sample[:, None]
            gW = Xn.T @ diff + l2_reg * Wm
            gb = np.sum(diff, axis=0)
            return loss, np.concatenate([gW.ravel(), gb])

        x0 = np.zeros(d * 3 + 3, dtype=np.float64)
        res = minimize(_loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
        W = res.x[: d * 3].reshape(d, 3)
        b = res.x[d * 3 :]
    except Exception:
        vW = np.zeros_like(W)
        vb = np.zeros_like(b)
        for _ in range(max_iter):
            probs = _softmax_rows(Xn @ W + b)
            diff = (probs - Y_oh) * w_sample[:, None]
            gW = Xn.T @ diff + l2_reg * W
            gb = np.sum(diff, axis=0)
            vW = 0.85 * vW - lr * gW
            vb = 0.85 * vb - lr * gb
            W += vW
            b += vb

    return W, b, mean, std


class AfriHuBERTVowelProbe:
    """Continuous AfriHuBERT mid-layer (layers 6-8) vowel-nucleus tone probe.

    When `use_backbone=True` and `torch`/`transformers` + `ajesujoba/AfriHuBERT` are available
    (Colab L4/A100), extracts averaged mid-layer frame embeddings pooled over each TBU's inner
    vowel nucleus and concatenates them with prosodic context features. On CPU/offline runs,
    automatically uses the deterministic 16-dim acoustic-prosodic vowel representation so the
    probe training, serialization, and ensemble fusion pipeline work end-to-end everywhere.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_AFRIHUBERT_MODEL,
        layers: Sequence[int] = DEFAULT_AFRIHUBERT_LAYERS,
        device: str = "auto",
        use_backbone: bool = False,
        l2_reg: float = 0.05,
    ):
        self.model_id = model_id
        self.layers = tuple(int(x) for x in layers)
        self.requested_device = device
        self.use_backbone = bool(use_backbone)
        self.l2_reg = float(l2_reg)

        self._model = None
        self._device = "cpu"
        self._dtype = None
        self.backbone_active = False

        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.is_fitted: bool = False
        self.input_dim: int = 0

    def _try_load_backbone(self) -> bool:
        if not self.use_backbone:
            return False
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModel

            if self.requested_device == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = str(self.requested_device)
            if self._device.startswith("cuda") and torch.cuda.is_available():
                self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                self._device = "cpu"
                self._dtype = torch.float32

            self._model = (
                AutoModel.from_pretrained(self.model_id)
                .to(device=self._device, dtype=self._dtype)
                .eval()
            )
            self.backbone_active = True
            return True
        except Exception:
            self.backbone_active = False
            return False

    def extract_tbu_embeddings(
        self,
        wav_16k: np.ndarray,
        alignments: Sequence[TBUAlignment],
        f0_track: dict[str, Any],
        hmm_decoded: dict[str, Any],
        *,
        sr: int = ALIGNER_SR,
    ) -> np.ndarray:
        """Return `(N_tbu, D)` continuous vowel-nucleus probe features."""
        pros = extract_spectral_prosodic_features(alignments, f0_track, hmm_decoded)
        if not alignments:
            return pros

        if not self._try_load_backbone():
            return pros

        import torch

        wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        std = float(np.std(wav))
        if std > 1e-6:
            wav = (wav - float(np.mean(wav))) / math.sqrt(float(np.var(wav)) + 1e-7)
        inp = torch.from_numpy(np.ascontiguousarray(wav)).unsqueeze(0).to(
            device=self._device, dtype=self._dtype
        )
        with torch.inference_mode():
            out = self._model(inp, output_hidden_states=True)
            hs = out.hidden_states
            valid_layers = [l for l in self.layers if 0 <= l < len(hs)]
            if not valid_layers:
                valid_layers = [len(hs) // 2]
            mid = torch.stack([hs[l][0].float() for l in valid_layers], dim=0).mean(dim=0)
            frame_embs = mid.cpu().numpy().astype(np.float32)

        t_frames, h_dim = frame_embs.shape
        dur = max(1e-6, float(len(wav)) / float(sr))
        pooled = np.zeros((len(alignments), h_dim), dtype=np.float32)
        for i, al in enumerate(alignments):
            # Inner 20%-80% vowel nucleus window to suppress onset/coda consonant bleed
            span = max(0.02, al.end_s - al.start_s)
            lo_s = al.start_s + 0.2 * span
            hi_s = al.end_s - 0.2 * span
            if hi_s <= lo_s:
                lo_s, hi_s = al.start_s, al.end_s
            f_lo = max(0, min(t_frames - 1, int(math.floor(lo_s / dur * t_frames))))
            f_hi = max(f_lo + 1, min(t_frames, int(math.ceil(hi_s / dur * t_frames))))
            pooled[i] = frame_embs[f_lo:f_hi].mean(axis=0)

        return np.concatenate([pooled, pros], axis=1).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> dict[str, Any]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if len(X_arr) == 0:
            return {"fitted": False, "n_samples": 0}
        self.W, self.b, self.feat_mean, self.feat_std = _fit_multinomial_logistic(
            X_arr, y_arr, sample_weights=sample_weights, l2_reg=self.l2_reg
        )
        self.input_dim = int(X_arr.shape[1])
        self.is_fitted = True
        preds = np.argmax(self.predict_proba(X_arr), axis=1)
        train_acc = float(np.mean(preds == y_arr))
        return {
            "fitted": True,
            "n_samples": int(len(y_arr)),
            "input_dim": self.input_dim,
            "train_acc": round(train_acc, 4),
            "backbone_active": self.backbone_active,
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        n = len(X_arr)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if not self.is_fitted or self.W is None or self.b is None or self.feat_mean is None or self.feat_std is None:
            return np.full((n, 3), 1.0 / 3.0, dtype=np.float64)
        if X_arr.shape[1] != self.input_dim:
            # Handle dimension mismatch gracefully by aligning trailing prosodic features
            if X_arr.shape[1] > self.input_dim:
                X_arr = X_arr[:, -self.input_dim :]
            else:
                pad = np.zeros((n, self.input_dim - X_arr.shape[1]), dtype=np.float64)
                X_arr = np.concatenate([pad, X_arr], axis=1)
        Xn = (X_arr - self.feat_mean) / self.feat_std
        return _softmax_rows(Xn @ self.W + self.b)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "layers": list(self.layers),
            "l2_reg": self.l2_reg,
            "is_fitted": self.is_fitted,
            "input_dim": self.input_dim,
            "backbone_active": self.backbone_active,
            "W": self.W.tolist() if self.W is not None else None,
            "b": self.b.tolist() if self.b is not None else None,
            "feat_mean": self.feat_mean.tolist() if self.feat_mean is not None else None,
            "feat_std": self.feat_std.tolist() if self.feat_std is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, use_backbone: bool = False) -> "AfriHuBERTVowelProbe":
        obj = cls(
            model_id=str(data.get("model_id", DEFAULT_AFRIHUBERT_MODEL)),
            layers=tuple(data.get("layers", DEFAULT_AFRIHUBERT_LAYERS)),
            use_backbone=use_backbone,
            l2_reg=float(data.get("l2_reg", 0.05)),
        )
        obj.is_fitted = bool(data.get("is_fitted", False))
        obj.input_dim = int(data.get("input_dim", 0))
        if obj.is_fitted and data.get("W") is not None:
            obj.W = np.asarray(data["W"], dtype=np.float64)
            obj.b = np.asarray(data["b"], dtype=np.float64)
            obj.feat_mean = np.asarray(data["feat_mean"], dtype=np.float64)
            obj.feat_std = np.asarray(data["feat_std"], dtype=np.float64)
        return obj


# ---------------------------------------------------------------------------
# Component (c): Lightweight `ToneCL`-Style Contrastive 1D CNN
# ---------------------------------------------------------------------------
class ToneCLContrastiveCNN:
    """Lightweight ToneCL-style supervised contrastive 1D CNN tone classifier.

    Architecture:
      - PyTorch backend (when `torch` is installed, e.g. Colab L4/A100):
        3-layer 1D ConvNet `(5 -> 32 -> 64 -> emb 32)` trained jointly with temperature-scaled
        Supervised Contrastive (SupCon) loss + cosine prototype cross-entropy on aligned
        `(5, 16)` local prosodic contour patches.
      - Pure-NumPy deterministic fallback (when `torch` is not installed, e.g. minimal CPU):
        Multi-scale 1D convolutional filter bank (`k=3, 5` temporal mean/slope/curvature +
        edge-contrast kernels) -> L2-normalized contrastive projection trained with SupCon
        class prototypes + regularized cosine-similarity softmax head.
    """

    def __init__(
        self,
        *,
        emb_dim: int = 32,
        temperature: float = 0.20,
        epochs: int = 60,
        lr: float = 3e-3,
        seed: int = 42,
        prefer_torch: bool = True,
    ):
        self.emb_dim = int(emb_dim)
        self.temperature = float(temperature)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.prefer_torch = bool(prefer_torch)

        self.backend: str = "unfitted"
        self.is_fitted: bool = False
        self._torch_net = None
        self._torch_device = "cpu"
        # Pure-NumPy parameters (also exported for portable JSON serialization)
        self._proj_W: np.ndarray | None = None
        self._head_W: np.ndarray | None = None
        self._head_b: np.ndarray | None = None
        self._prototypes: np.ndarray | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None

    @staticmethod
    def _numpy_conv_bank(patches: np.ndarray) -> np.ndarray:
        """Deterministic multi-scale 1D convolutional feature bank on `(N, 5, T)` patches."""
        arr = np.asarray(patches, dtype=np.float64)
        n, c, t = arr.shape
        # Fixed multi-scale temporal 1D convolution kernels (smooth, 1st deriv, 2nd deriv, left-right contrast)
        k_smooth = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        k_deriv = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        k_curv = np.array([0.5, -1.0, 0.5], dtype=np.float64)
        k_step = np.array([-0.25, -0.25, 0.0, 0.25, 0.25], dtype=np.float64)

        feats_list: list[np.ndarray] = []
        for ch in range(c):
            x = arr[:, ch, :]  # (N, T)
            # Pad reflect for clean temporal boundaries
            xp1 = np.pad(x, ((0, 0), (1, 1)), mode="edge")
            xp2 = np.pad(x, ((0, 0), (2, 2)), mode="edge")
            c1 = xp1[:, :-2] * k_smooth[0] + xp1[:, 1:-1] * k_smooth[1] + xp1[:, 2:] * k_smooth[2]
            c2 = xp1[:, :-2] * k_deriv[0] + xp1[:, 1:-1] * k_deriv[1] + xp1[:, 2:] * k_deriv[2]
            c3 = xp1[:, :-2] * k_curv[0] + xp1[:, 1:-1] * k_curv[1] + xp1[:, 2:] * k_curv[2]
            c4 = (
                xp2[:, :-4] * k_step[0]
                + xp2[:, 1:-3] * k_step[1]
                + xp2[:, 2:-2] * k_step[2]
                + xp2[:, 3:-1] * k_step[3]
                + xp2[:, 4:] * k_step[4]
            )
            # Global avg + max + center-window pool over conv responses
            mid_lo, mid_hi = t // 4, max(t // 4 + 1, 3 * t // 4)
            feats_list.extend(
                [
                    np.mean(c1, axis=1),
                    np.max(c1, axis=1),
                    np.min(c1, axis=1),
                    np.mean(c1[:, mid_lo:mid_hi], axis=1),
                    np.mean(c2, axis=1),
                    np.mean(np.abs(c2), axis=1),
                    np.mean(c3, axis=1),
                    np.mean(c4, axis=1),
                ]
            )
        return np.stack(feats_list, axis=1)  # (N, 5 * 8 = 40)

    def _fit_torch(
        self,
        patches: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None,
    ) -> dict[str, Any]:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch_device = device

        class _Net(nn.Module):
            def __init__(self, emb_dim: int):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(TONECL_PATCH_CHANNELS, 32, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv1d(32, 64, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv1d(64, 64, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                self.proj = nn.Linear(64, emb_dim)
                self.head = nn.Linear(emb_dim, 3)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                h = self.conv(x).squeeze(-1)
                z = F.normalize(self.proj(h), dim=-1)
                logits = self.head(z)
                return z, logits

        net = _Net(self.emb_dim).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-2)

        x_t = torch.from_numpy(np.asarray(patches, dtype=np.float32)).to(device)
        y_t = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
        w_t = (
            torch.ones(len(y), dtype=torch.float32, device=device)
            if sample_weights is None
            else torch.from_numpy(np.asarray(sample_weights, dtype=np.float32)).to(device)
        )
        w_t = w_t / torch.clamp(w_t.sum(), min=1e-8)

        n = len(y)
        batch_size = min(128, max(16, n))
        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                xb, yb, wb = x_t[idx], y_t[idx], w_t[idx]
                z, logits = net(xb)
                ce = (F.cross_entropy(logits, yb, reduction="none") * wb).sum() / torch.clamp(
                    wb.sum(), min=1e-8
                )
                # Supervised Contrastive (SupCon) loss on L2-normalized embeddings
                sim = (z @ z.T) / self.temperature
                eye = torch.eye(len(yb), dtype=torch.bool, device=device)
                sim = sim.masked_fill(eye, -1e9)
                pos_mask = (yb.unsqueeze(0) == yb.unsqueeze(1)) & (~eye)
                log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                pos_cnt = pos_mask.sum(dim=1)
                valid_anc = pos_cnt > 0
                if valid_anc.any():
                    supcon = -(
                        (log_prob * pos_mask.float()).sum(dim=1)[valid_anc] / pos_cnt[valid_anc].float()
                    ).mean()
                else:
                    supcon = torch.tensor(0.0, device=device)
                loss = ce + 0.35 * supcon
                opt.zero_grad()
                loss.backward()
                opt.step()

        net.eval()
        self._torch_net = net
        self.backend = "torch_1dcnn_supcon"
        self.is_fitted = True
        with torch.inference_mode():
            _, logits = net(x_t)
            preds = logits.argmax(dim=-1).cpu().numpy()
        return {
            "fitted": True,
            "backend": self.backend,
            "n_samples": int(n),
            "train_acc": round(float(np.mean(preds == y)), 4),
        }

    def _fit_numpy(
        self,
        patches: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None,
    ) -> dict[str, Any]:
        F = self._numpy_conv_bank(patches)
        y_arr = np.asarray(y, dtype=np.int64)
        mean = np.mean(F, axis=0)
        std = np.std(F, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        Fn = (F - mean) / std

        # Supervised contrastive LDA-like / discriminative projection + L2-normalized class prototypes
        W_lin, b_lin, _, _ = _fit_multinomial_logistic(
            Fn, y_arr, sample_weights=sample_weights, l2_reg=0.05
        )
        # Build discriminative embedding by concatenating normalized linear logits + SVD-reduced conv features
        rng = np.random.default_rng(self.seed)
        proj = rng.normal(0.0, 1.0 / math.sqrt(Fn.shape[1]), size=(Fn.shape[1], max(3, self.emb_dim - 3)))
        emb_raw = np.concatenate([Fn @ W_lin, Fn @ proj * 0.25], axis=1)
        norms = np.linalg.norm(emb_raw, axis=1, keepdims=True)
        Z = emb_raw / np.maximum(norms, 1e-8)

        protos = np.zeros((3, Z.shape[1]), dtype=np.float64)
        w_s = np.ones(len(y_arr), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        for c in range(3):
            mask = y_arr == c
            if np.any(mask):
                v = np.average(Z[mask], axis=0, weights=w_s[mask])
                protos[c] = v / max(float(np.linalg.norm(v)), 1e-8)

        self._feat_mean = mean
        self._feat_std = std
        self._proj_W = proj
        self._head_W = W_lin
        self._head_b = b_lin
        self._prototypes = protos
        self.backend = "numpy_convbank_supcon"
        self.is_fitted = True

        preds = np.argmax(self.predict_proba(patches), axis=1)
        return {
            "fitted": True,
            "backend": self.backend,
            "n_samples": int(len(y_arr)),
            "train_acc": round(float(np.mean(preds == y_arr)), 4),
        }

    def fit(
        self,
        patches: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> dict[str, Any]:
        patches_arr = np.asarray(patches, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        if len(patches_arr) == 0:
            return {"fitted": False, "n_samples": 0}
        if self.prefer_torch:
            try:
                import torch  # noqa: F401

                return self._fit_torch(patches_arr, y_arr, sample_weights)
            except ImportError:
                pass
        return self._fit_numpy(patches_arr, y_arr, sample_weights)

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        patches_arr = np.asarray(patches, dtype=np.float32)
        n = len(patches_arr)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if not self.is_fitted:
            return np.full((n, 3), 1.0 / 3.0, dtype=np.float64)

        if self._torch_net is not None:
            import torch

            x_t = torch.from_numpy(patches_arr).to(self._torch_device)
            with torch.inference_mode():
                _, logits = self._torch_net(x_t)
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)
            return probs

        assert self._feat_mean is not None and self._feat_std is not None
        assert self._head_W is not None and self._head_b is not None
        assert self._proj_W is not None and self._prototypes is not None
        F = self._numpy_conv_bank(patches_arr)
        Fn = (F - self._feat_mean) / self._feat_std
        lin_logits = Fn @ self._head_W + self._head_b
        emb_raw = np.concatenate([Fn @ self._head_W, Fn @ self._proj_W * 0.25], axis=1)
        Z = emb_raw / np.maximum(np.linalg.norm(emb_raw, axis=1, keepdims=True), 1e-8)
        proto_logits = (Z @ self._prototypes.T) / max(self.temperature, 0.05)
        # Blend discriminative linear head + contrastive prototype similarity
        return _softmax_rows(0.65 * lin_logits + 0.35 * proto_logits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "emb_dim": self.emb_dim,
            "temperature": self.temperature,
            "epochs": self.epochs,
            "lr": self.lr,
            "seed": self.seed,
            "backend": self.backend,
            "is_fitted": self.is_fitted,
            "feat_mean": self._feat_mean.tolist() if self._feat_mean is not None else None,
            "feat_std": self._feat_std.tolist() if self._feat_std is not None else None,
            "proj_W": self._proj_W.tolist() if self._proj_W is not None else None,
            "head_W": self._head_W.tolist() if self._head_W is not None else None,
            "head_b": self._head_b.tolist() if self._head_b is not None else None,
            "prototypes": self._prototypes.tolist() if self._prototypes is not None else None,
        }

    def save_torch_weights(self, path: Path | str) -> Path | None:
        if self._torch_net is None:
            return None
        import torch

        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        torch.save(self._torch_net.state_dict(), tmp)
        os.replace(tmp, dst)
        return dst

    @classmethod
    def from_dict(cls, data: dict[str, Any], torch_weights_path: Path | str | None = None) -> "ToneCLContrastiveCNN":
        obj = cls(
            emb_dim=int(data.get("emb_dim", 32)),
            temperature=float(data.get("temperature", 0.20)),
            epochs=int(data.get("epochs", 60)),
            lr=float(data.get("lr", 3e-3)),
            seed=int(data.get("seed", 42)),
        )
        obj.backend = str(data.get("backend", "unfitted"))
        obj.is_fitted = bool(data.get("is_fitted", False))
        if data.get("head_W") is not None:
            obj._feat_mean = np.asarray(data["feat_mean"], dtype=np.float64)
            obj._feat_std = np.asarray(data["feat_std"], dtype=np.float64)
            obj._proj_W = np.asarray(data["proj_W"], dtype=np.float64)
            obj._head_W = np.asarray(data["head_W"], dtype=np.float64)
            obj._head_b = np.asarray(data["head_b"], dtype=np.float64)
            obj._prototypes = np.asarray(data["prototypes"], dtype=np.float64)
        if torch_weights_path and Path(torch_weights_path).exists() and obj.backend == "torch_1dcnn_supcon":
            try:
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

                device = "cuda" if torch.cuda.is_available() else "cpu"
                obj._torch_device = device

                class _Net(nn.Module):
                    def __init__(self, emb_dim: int):
                        super().__init__()
                        self.conv = nn.Sequential(
                            nn.Conv1d(TONECL_PATCH_CHANNELS, 32, kernel_size=3, padding=1),
                            nn.GELU(),
                            nn.Conv1d(32, 64, kernel_size=3, padding=1),
                            nn.GELU(),
                            nn.Conv1d(64, 64, kernel_size=3, padding=1),
                            nn.GELU(),
                            nn.AdaptiveAvgPool1d(1),
                        )
                        self.proj = nn.Linear(64, emb_dim)
                        self.head = nn.Linear(emb_dim, 3)

                    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        h = self.conv(x).squeeze(-1)
                        z = F.normalize(self.proj(h), dim=-1)
                        return z, self.head(z)

                net = _Net(obj.emb_dim).to(device)
                net.load_state_dict(torch.load(torch_weights_path, map_location=device, weights_only=True))
                net.eval()
                obj._torch_net = net
            except Exception:
                pass
        return obj


# ---------------------------------------------------------------------------
# 3-Component Ensemble Tone Extractor & Akan Phonological Post-Decoder
# ---------------------------------------------------------------------------
def decode_phonologically_legal_tones(
    probs: np.ndarray,
    *,
    transition_bonus: float = 0.05,
) -> tuple[list[str], list[float]]:
    """Viterbi decode `(N, 3)` tone posteriors enforcing strict Akan phonological legality.

    Hard constraints:
      - `!H` (index 2) is strictly forbidden at utterance-initial position `t = 0`.
      - `!H` (index 2) is strictly forbidden immediately after `L` (index 1).
    Returns `(tones, confidences)` aligned 1-to-1 with `probs`.
    """
    P = np.asarray(probs, dtype=np.float64)
    n = len(P)
    if n == 0:
        return [], []

    eps = 1e-9
    logP = np.log(np.clip(P, eps, 1.0))

    # Allowed transitions (prev, curr) in {0: H, 1: L, 2: !H}
    allowed_trans = np.array(
        [
            [0.0, 0.0, -transition_bonus],       # from H -> H, L, !H
            [0.0, 0.0, -1e12],                   # from L -> H, L (never !H)
            [0.0, 0.0, -transition_bonus],       # from !H -> H, L, !H
        ],
        dtype=np.float64,
    )

    dp = np.full((n, 3), -1e12, dtype=np.float64)
    back = np.full((n, 3), -1, dtype=np.int32)

    # t = 0: strictly H or L (never !H)
    dp[0, 0] = logP[0, 0]
    dp[0, 1] = logP[0, 1]

    for i in range(1, n):
        for curr in range(3):
            best_val = -1e12
            best_prev = 0
            for prev in range(3):
                tr = allowed_trans[prev, curr]
                if tr < -1e10:
                    continue
                cand = dp[i - 1, prev] + tr + logP[i, curr]
                if cand > best_val:
                    best_val = cand
                    best_prev = prev
            dp[i, curr] = best_val
            back[i, curr] = best_prev

    path = [0] * n
    cur = int(np.argmax(dp[n - 1]))
    for i in range(n - 1, -1, -1):
        path[i] = cur
        cur = int(back[i, cur]) if i > 0 else -1

    tones = [IDX_TO_TONE[idx] for idx in path]
    # Per-TBU confidence from the RAW 3-class posterior of the chosen tone (BEFORE legal-mask
    # renormalization) so confidence genuinely separates clean vs ambiguous TBUs instead of
    # being tautologically >= 0.5 and compressed into 0.92+.
    confs: list[float] = []
    for i, c in enumerate(path):
        raw_prob = float(P[i, c])
        confs.append(round(float(np.clip(raw_prob, 0.0, 1.0)), 4))
    return tones, confs


class EnsembleToneExtractor:
    """3-component Akan tone extractor: (a) Viterbi/HMM, (b) AfriHuBERT probe, (c) ToneCL CNN."""

    def __init__(
        self,
        *,
        aligner: TBUForcedAligner | None = None,
        hmm: ViterbiHMMComponent | None = None,
        afrihubert: AfriHuBERTVowelProbe | None = None,
        tonecl: ToneCLContrastiveCNN | None = None,
        wiktionary: WiktionaryToneLexicon | None = None,
        weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
        enable_afrihubert: bool = True,
        enable_tonecl: bool = True,
    ):
        self.aligner = aligner or TBUForcedAligner(backend="fallback")
        self.hmm = hmm or ViterbiHMMComponent()
        self.afrihubert = afrihubert or AfriHuBERTVowelProbe(use_backbone=False)
        self.tonecl = tonecl or ToneCLContrastiveCNN(prefer_torch=True)
        self.wiktionary = wiktionary or WiktionaryToneLexicon([])
        self.weights = tuple(float(w) for w in weights)
        self.enable_afrihubert = bool(enable_afrihubert)
        self.enable_tonecl = bool(enable_tonecl)

    def _active_weights(self) -> tuple[float, float, float]:
        w_h, w_a, w_t = self.weights
        if not (self.enable_afrihubert and self.afrihubert.is_fitted):
            w_a = 0.0
        if not (self.enable_tonecl and self.tonecl.is_fitted):
            w_t = 0.0
        total = w_h + w_a + w_t
        if total <= 1e-9:
            return (1.0, 0.0, 0.0)
        return (w_h / total, w_a / total, w_t / total)

    def _collect_wiktionary_calibration_samples(
        self,
        utterances: Sequence[dict[str, Any]],
        *,
        max_samples: int = 2000,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[float], dict[str, list[float]]]:
        """Harvest acoustic TBU training samples where utterance words match Wiktionary lexicon."""
        X_hub: list[np.ndarray] = []
        X_patch: list[np.ndarray] = []
        y_lbl: list[int] = []
        weights: list[float] = []
        f0_by_tone: dict[str, list[float]] = defaultdict(list)

        if not self.wiktionary.word_tones or not utterances:
            return X_hub, X_patch, y_lbl, weights, f0_by_tone

        for utt in utterances:
            if len(y_lbl) >= max_samples:
                break
            text = normalize_text(str(utt.get("untoned_text") or utt.get("text") or ""))
            if not text:
                continue
            wav_src = utt.get("wav") if utt.get("wav") is not None else utt.get("audio_path")
            if wav_src is None:
                continue
            try:
                wav, sr, _ = load_audio_mono(wav_src, target_sr=ALIGNER_SR)
            except Exception:
                continue

            f0_track = extract_f0_track_v2(wav, sr=sr)
            alignments = self.aligner.align(wav, text, f0_track, sr=sr)
            if not alignments:
                continue
            obs = [(a.nucleus_time_s, a.f0_st) for a in alignments]
            hmm_dec, _ = self.hmm.predict(obs)
            hub_embs = self.afrihubert.extract_tbu_embeddings(wav, alignments, f0_track, hmm_dec, sr=sr)
            patches = extract_tonecl_patches(alignments, f0_track, hmm_dec)

            # Group TBU alignments by word_index and match against Wiktionary
            by_word: dict[int, list[int]] = defaultdict(list)
            for idx, al in enumerate(alignments):
                by_word[al.word_index].append(idx)

            for _, idxs in by_word.items():
                w_txt = alignments[idxs[0]].word_text
                gold_seq = self.wiktionary.lookup_word(w_txt)
                if gold_seq is None or len(gold_seq) != len(idxs):
                    continue
                for local_k, tbu_i in enumerate(idxs):
                    al = alignments[tbu_i]
                    if al.f0_st is None or al.voiced_ratio < 0.2:
                        continue
                    t_lbl = gold_seq[local_k]
                    # Enforce Akan phonological consistency: only remap utterance-INITIAL !H to H
                    # (interior !H from Wiktionary is kept as genuine downstep training signal)
                    if t_lbl == "!H" and tbu_i == 0:
                        t_lbl = "H"
                    X_hub.append(hub_embs[tbu_i])
                    X_patch.append(patches[tbu_i])
                    y_lbl.append(TONE_TO_IDX[t_lbl])
                    weights.append(1.0)
                    resid = hmm_dec["f0_resid_st"][tbu_i]
                    if resid is not None:
                        f0_by_tone[t_lbl].append(float(resid))
        return X_hub, X_patch, y_lbl, weights, f0_by_tone

    def _collect_amos_calibration_samples(
        self,
        amos_items: Sequence[dict[str, Any]],
        *,
        amos_weight: float = 3.0,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[float], dict[str, list[float]], list[float]]:
        """Extract calibration features from labeled Amos calibration JSON items."""
        X_hub: list[np.ndarray] = []
        X_patch: list[np.ndarray] = []
        y_lbl: list[int] = []
        weights: list[float] = []
        f0_by_tone: dict[str, list[float]] = defaultdict(list)
        downstep_drops: list[float] = []

        # Cache audio-level extraction if multiple syllables share the same audio_path
        audio_cache: dict[tuple[str, str], tuple[dict[str, Any], list[TBUAlignment], dict[str, Any], np.ndarray, np.ndarray]] = {}

        for item in amos_items:
            gold = item.get("amos_gold_tone") or item.get("gold_tone")
            if gold not in VALID_TONE_LABELS or item.get("abstain_reason"):
                continue

            conf_mult = {"high": 1.0, "medium": 0.75, "low": 0.5}.get(
                str(item.get("amos_confidence") or "high").lower(), 1.0
            )
            w_val = float(amos_weight) * conf_mult
            apath = item.get("audio_path")
            utext = normalize_text(str(item.get("utterance_text") or ""))

            used_audio = False
            if apath and Path(str(apath)).exists() and utext:
                cache_key = (str(apath), utext)
                if cache_key not in audio_cache:
                    wav, sr, _ = load_audio_mono(str(apath), target_sr=ALIGNER_SR)
                    f0_track = extract_f0_track_v2(wav, sr=sr)
                    alignments = self.aligner.align(wav, utext, f0_track, sr=sr)
                    obs = [(a.nucleus_time_s, a.f0_st) for a in alignments]
                    hmm_dec, _ = self.hmm.predict(obs)
                    hub_embs = self.afrihubert.extract_tbu_embeddings(wav, alignments, f0_track, hmm_dec, sr=sr)
                    patches = extract_tonecl_patches(alignments, f0_track, hmm_dec)
                    audio_cache[cache_key] = (f0_track, alignments, hmm_dec, hub_embs, patches)
                _, alignments, hmm_dec, hub_embs, patches = audio_cache[cache_key]

                tbu_idx = item.get("syllable_index_in_phrase")
                if tbu_idx is None and item.get("vowel_nucleus_time_s") is not None and alignments:
                    target_t = float(item["vowel_nucleus_time_s"])
                    tbu_idx = int(np.argmin([abs(a.nucleus_time_s - target_t) for a in alignments]))
                if tbu_idx is not None and 0 <= int(tbu_idx) < len(alignments):
                    idx = int(tbu_idx)
                    X_hub.append(hub_embs[idx])
                    X_patch.append(patches[idx])
                    y_lbl.append(TONE_TO_IDX[str(gold)])
                    weights.append(w_val)
                    resid = hmm_dec["f0_resid_st"][idx]
                    if resid is not None:
                        f0_by_tone[str(gold)].append(float(resid))
                    if gold == "!H" and hmm_dec["delta_f0_st"][idx] is not None:
                        drop = -float(hmm_dec["delta_f0_st"][idx])
                        if 0.3 <= drop <= 4.0:
                            downstep_drops.append(drop)
                    used_audio = True

            if not used_audio:
                feat, patch = features_from_calibration_item(item)
                X_hub.append(feat)
                X_patch.append(patch)
                y_lbl.append(TONE_TO_IDX[str(gold)])
                weights.append(w_val)
                if item.get("f0_st_norm") is not None:
                    f0_val = float(item["f0_st_norm"])
                    f0_by_tone[str(gold)].append(f0_val)
                    if gold == "!H":
                        drop = 2.0 - f0_val
                        if 0.3 <= drop <= 4.0:
                            downstep_drops.append(drop)

        return X_hub, X_patch, y_lbl, weights, f0_by_tone, downstep_drops

    def _bootstrap_downstep_pseudo_targets(
        self,
        utterances: Sequence[dict[str, Any]],
        *,
        max_samples: int = 500,
        min_drop_st: float = 0.8,
        max_drop_st: float = 3.5,
        mu_l_floor_ratio: float = 0.40,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[float], dict[str, list[float]]]:
        """Bootstrap phonologically valid ``!H`` pseudo-targets from calibration audio.

        After an ``H`` TBU, when the next TBU's speaker-normalized F0 drops by ``min_drop_st`` to
        ``max_drop_st`` semitones relative to the preceding ``H`` while staying clearly above the
        ``L`` floor, label it ``!H`` for probe calibration.
        """
        X_hub: list[np.ndarray] = []
        X_patch: list[np.ndarray] = []
        y_lbl: list[int] = []
        weights: list[float] = []
        f0_by_tone: dict[str, list[float]] = defaultdict(list)

        if not utterances:
            return X_hub, X_patch, y_lbl, weights, f0_by_tone

        mu_h = self.hmm.config.mu_h
        mu_l = self.hmm.config.mu_l
        mu_range = mu_h - mu_l if mu_h > mu_l else 1.0
        l_floor = mu_l + mu_l_floor_ratio * mu_range

        n_bootstrapped = 0
        for utt in utterances:
            if n_bootstrapped >= max_samples:
                break
            text = normalize_text(str(utt.get("untoned_text") or utt.get("text") or ""))
            if not text:
                continue
            wav_src = utt.get("wav") if utt.get("wav") is not None else utt.get("audio_path")
            if wav_src is None:
                continue
            try:
                wav, sr, _ = load_audio_mono(wav_src, target_sr=ALIGNER_SR)
            except Exception:
                continue

            f0_track = extract_f0_track_v2(wav, sr=sr)
            alignments = self.aligner.align(wav, text, f0_track, sr=sr)
            if len(alignments) < 2:
                continue
            obs = [(a.nucleus_time_s, a.f0_st) for a in alignments]
            hmm_dec, _ = self.hmm.predict(obs)
            hub_embs = self.afrihubert.extract_tbu_embeddings(wav, alignments, f0_track, hmm_dec, sr=sr)
            patches = extract_tonecl_patches(alignments, f0_track, hmm_dec)

            tones = hmm_dec.get("tones") or []
            f0_st_vals = hmm_dec.get("f0_st") or []

            for i in range(1, len(alignments)):
                if n_bootstrapped >= max_samples:
                    break
                # Previous TBU must be H (not L, not !H for clean downstep)
                if i - 1 < len(tones) and tones[i - 1] != "H":
                    continue
                prev_f0 = f0_st_vals[i - 1] if i - 1 < len(f0_st_vals) else None
                curr_f0 = f0_st_vals[i] if i < len(f0_st_vals) else None
                if prev_f0 is None or curr_f0 is None:
                    continue
                prev_f0 = float(prev_f0)
                curr_f0 = float(curr_f0)
                drop = prev_f0 - curr_f0
                if not (min_drop_st <= drop <= max_drop_st):
                    continue
                # Must stay clearly above the L floor
                if curr_f0 < l_floor:
                    continue
                # Must be below the preceding H
                if curr_f0 > prev_f0 - min_drop_st:
                    continue
                X_hub.append(hub_embs[i])
                X_patch.append(patches[i])
                y_lbl.append(TONE_TO_IDX["!H"])
                weights.append(0.8)  # pseudo-target weight (lower than gold)
                f0_by_tone["!H"].append(curr_f0)
                n_bootstrapped += 1

        return X_hub, X_patch, y_lbl, weights, f0_by_tone

    def calibrate(
        self,
        *,
        wiktionary_utterances: Sequence[dict[str, Any]] = (),
        amos_items: Sequence[dict[str, Any]] = (),
        amos_weight: float = 3.0,
    ) -> dict[str, Any]:
        """Calibrate HMM, AfriHuBERT vowel probe, and ToneCL CNN on Wiktionary + Amos data."""
        w_hub, w_patch, w_y, w_wt, w_f0 = self._collect_wiktionary_calibration_samples(wiktionary_utterances)
        a_hub, a_patch, a_y, a_wt, a_f0, ds_drops = self._collect_amos_calibration_samples(
            amos_items, amos_weight=amos_weight
        )

        # Bootstrap !H pseudo-targets from calibration audio when Amos gold is absent or sparse
        has_amos_dh = any(y == TONE_TO_IDX["!H"] for y in a_y)
        bs_hub: list[np.ndarray] = []
        bs_patch: list[np.ndarray] = []
        bs_y: list[int] = []
        bs_wt: list[float] = []
        bs_f0: dict[str, list[float]] = defaultdict(list)
        if not has_amos_dh:
            bs_hub, bs_patch, bs_y, bs_wt, bs_f0 = self._bootstrap_downstep_pseudo_targets(
                wiktionary_utterances
            )

        # Merge F0 distributions for HMM parameter calibration
        merged_f0: dict[str, list[float]] = defaultdict(list)
        for src_d in (w_f0, a_f0, bs_f0):
            for k, vals in src_d.items():
                merged_f0[k].extend(vals)
        hmm_cal = self.hmm.calibrate_from_observations(merged_f0, downstep_drops=ds_drops)

        all_hub = w_hub + a_hub + bs_hub
        all_patch = w_patch + a_patch + bs_patch
        all_y = w_y + a_y + bs_y
        all_wt = w_wt + a_wt + bs_wt

        # Align feature dims cleanly if mixed backbone/scalar Amos items occurred
        if all_hub:
            dims = {len(x) for x in all_hub}
            if len(dims) > 1:
                min_d = min(dims)
                all_hub = [x[-min_d:] for x in all_hub]

        # Compute class-balanced sample weights (inverse class frequency capped at 5.0x)
        # so !H (index 2) gets real training signal and W[:, 2] is non-degenerate.
        class_counts = Counter(all_y)
        n_total = len(all_y)
        balanced_wt = list(all_wt)
        if n_total > 0 and len(class_counts) >= 2:
            inv_freq = {}
            for c in range(3):
                cnt = class_counts.get(c, 0)
                if cnt > 0:
                    inv_freq[c] = min(n_total / (3.0 * cnt), 5.0)
                else:
                    inv_freq[c] = 1.0
            balanced_wt = [
                float(all_wt[i]) * inv_freq.get(all_y[i], 1.0)
                for i in range(n_total)
            ]

        hub_stats: dict[str, Any] = {"fitted": False, "n_samples": 0}
        tonecl_stats: dict[str, Any] = {"fitted": False, "n_samples": 0}
        w_col2_l2: float | None = None

        if len(all_y) >= 3 and len(set(all_y)) >= 2:
            X_hub_arr = np.stack(all_hub, axis=0)
            X_patch_arr = np.stack(all_patch, axis=0)
            y_arr = np.asarray(all_y, dtype=np.int64)
            wt_arr = np.asarray(balanced_wt, dtype=np.float64)

            if self.enable_afrihubert:
                hub_stats = self.afrihubert.fit(X_hub_arr, y_arr, sample_weights=wt_arr)
                if self.afrihubert.W is not None:
                    w_col2_l2 = round(float(np.linalg.norm(self.afrihubert.W[:, 2])), 6)

            if self.enable_tonecl:
                tonecl_stats = self.tonecl.fit(X_patch_arr, y_arr, sample_weights=wt_arr)

        dh_count = int(class_counts.get(TONE_TO_IDX["!H"], 0))
        dh_rate = round(dh_count / max(1, n_total), 4) if n_total > 0 else 0.0

        cal_summary = {
            "wiktionary_lexicon_words": len(self.wiktionary.word_tones),
            "wiktionary_samples": len(w_y),
            "amos_samples": len(a_y),
            "bootstrapped_dh_samples": len(bs_y),
            "total_calibration_samples": len(all_y),
            "class_counts": {IDX_TO_TONE[c]: int(class_counts.get(c, 0)) for c in range(3)},
            "downstep_h_count": dh_count,
            "downstep_h_rate": dh_rate,
            "afrihubert_W_col2_l2_norm": w_col2_l2,
            "active_weights": self._active_weights(),
            "hmm": hmm_cal,
            "afrihubert": hub_stats,
            "tonecl": tonecl_stats,
        }

        # Clear warning if !H count is 0
        if dh_count == 0:
            cal_summary["warning"] = (
                "WARNING: !H (downstep) calibration count is 0. "
                "The AfriHuBERT probe W[:, 2] may be degenerate. "
                "Provide --amos-calibration-json with !H labels or more Wiktionary audio."
            )
            print(f"[calibrate] WARNING: !H count is 0 — W[:,2] may be degenerate", flush=True)

        print(
            f"[calibrate] !H count={dh_count} rate={dh_rate:.4f} "
            f"W[:,2] L2={w_col2_l2}",
            flush=True,
        )

        return cal_summary

    def extract_utterance(
        self,
        *,
        utterance_id: str,
        speaker_id: str,
        source: str,
        audio_path: str,
        untoned_text: str,
        split: str = "train",
        tone_style: str = "unicode",
        language_id: str = DEFAULT_LANGUAGE_ID,
        wav_override: np.ndarray | None = None,
        sr_override: int = ALIGNER_SR,
        speaker_ref_hz: float | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Run full alignment + F0 + 3-component ensemble extraction for one utterance."""
        if tone_style not in ("unicode", "ascii"):
            raise ValueError(f"Unsupported tone_style: {tone_style!r} (expected 'unicode' or 'ascii')")
        clean_text = normalize_text(untoned_text)
        if wav_override is not None:
            wav, sr, dur_s = load_audio_mono(wav_override, target_sr=sr_override)
            if sr != ALIGNER_SR:
                wav, sr, dur_s = load_audio_mono({"array": wav, "sampling_rate": sr}, target_sr=ALIGNER_SR)
        else:
            wav, sr, dur_s = load_audio_mono(audio_path, target_sr=ALIGNER_SR)

        f0_track = extract_f0_track_v2(wav, sr=sr, speaker_ref_hz=speaker_ref_hz)
        alignments = self.aligner.align(wav, clean_text, f0_track, sr=sr)

        if not alignments:
            record = {
                "id": str(utterance_id),
                "speaker_id": str(speaker_id),
                "source": str(source),
                "audio_path": str(audio_path),
                "untoned_text": clean_text,
                "toned_unicode": clean_text,
                "toned_ascii": clean_text,
                "tbu_tones": [],
                "tbu_confidences": [],
                "mean_confidence": 0.0,
                "speaker_ref_hz": round(float(f0_track.get("ref_hz") or 0.0), 2) if f0_track.get("ref_hz") else None,
                "split": str(split),
                "toned_text": clean_text,
                "speaker": str(speaker_id),
                "duration": round(float(dur_s), 4),
                "language_id": str(language_id),
                "tone_sequence": [],
                "tone_style": str(tone_style),
            }
            return (record, {"alignments": [], "f0_track": f0_track}) if return_diagnostics else record

        obs = [(a.nucleus_time_s, a.f0_st) for a in alignments]
        hmm_dec, p_hmm = self.hmm.predict(obs)

        w_h, w_a, w_t = self._active_weights()
        log_ens = w_h * np.log(np.clip(p_hmm, 1e-9, 1.0))

        p_hub = np.full((len(alignments), 3), 1.0 / 3.0, dtype=np.float64)
        if w_a > 0.0:
            hub_embs = self.afrihubert.extract_tbu_embeddings(wav, alignments, f0_track, hmm_dec, sr=sr)
            p_hub = self.afrihubert.predict_proba(hub_embs)
            log_ens = log_ens + w_a * np.log(np.clip(p_hub, 1e-9, 1.0))

        p_tcl = np.full((len(alignments), 3), 1.0 / 3.0, dtype=np.float64)
        if w_t > 0.0:
            patches = extract_tonecl_patches(alignments, f0_track, hmm_dec)
            p_tcl = self.tonecl.predict_proba(patches)
            log_ens = log_ens + w_t * np.log(np.clip(p_tcl, 1e-9, 1.0))

        p_ens = _softmax_rows(log_ens)
        tbu_tones, tbu_confs = decode_phonologically_legal_tones(p_ens)
        # Down-weight confidence on unvoiced TBUs so downstream Step 2.2/2.3 can filter cleanly
        for i, al in enumerate(alignments):
            if al.f0_st is None:
                tbu_confs[i] = round(tbu_confs[i] * 0.5, 4)

        toned_unicode = apply_surface_tones(clean_text, tbu_tones, style="unicode", strict=True)
        toned_ascii = apply_surface_tones(clean_text, tbu_tones, style="ascii", strict=True)
        toned_primary = toned_unicode if tone_style == "unicode" else toned_ascii
        mean_conf = round(float(np.mean(tbu_confs)), 4) if tbu_confs else 0.0

        record = {
            "id": str(utterance_id),
            "speaker_id": str(speaker_id),
            "source": str(source),
            "audio_path": str(audio_path),
            "untoned_text": clean_text,
            "toned_unicode": toned_unicode,
            "toned_ascii": toned_ascii,
            "tbu_tones": tbu_tones,
            "tbu_confidences": tbu_confs,
            "mean_confidence": mean_conf,
            "split": str(split),
            "toned_text": toned_primary,
            "speaker": str(speaker_id),
            "duration": round(float(dur_s), 4),
            "language_id": str(language_id),
            "tone_sequence": list(tbu_tones),
            "tone_style": str(tone_style),
            "speaker_ref_hz": round(float(f0_track.get("ref_hz") or 0.0), 2) if f0_track.get("ref_hz") else None,
        }

        if return_diagnostics:
            diag = {
                "alignments": [asdict(a) for a in alignments],
                "hmm_decoded": hmm_dec,
                "p_hmm": p_hmm,
                "p_afrihubert": p_hub,
                "p_tonecl": p_tcl,
                "p_ensemble": p_ens,
                "active_weights": (w_h, w_a, w_t),
                "f0_ref_hz": f0_track.get("ref_hz"),
                "f0_t0_shift": f0_track.get("t0_frame_shift"),
            }
            return record, diag
        return record

    def save_calibration(self, out_dir: Path | str) -> Path:
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        torch_pt = self.tonecl.save_torch_weights(dst / "tonecl_weights.pt")
        bundle = {
            "schema_version": "1.1",
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "weights": list(self.weights),
            "enable_afrihubert": self.enable_afrihubert,
            "enable_tonecl": self.enable_tonecl,
            "hmm": self.hmm.to_dict(),
            "afrihubert": self.afrihubert.to_dict(),
            "tonecl": self.tonecl.to_dict(),
            "tonecl_torch_weights": torch_pt.name if torch_pt else None,
            "afrihubert_W_col2_l2_norm": (
                round(float(np.linalg.norm(self.afrihubert.W[:, 2])), 6)
                if self.afrihubert.W is not None else None
            ),
        }
        return write_json_atomic(dst / "calibration_bundle.json", bundle)

    @classmethod
    def load_calibration(
        cls,
        bundle_dir_or_json: Path | str,
        *,
        aligner: TBUForcedAligner | None = None,
        wiktionary: WiktionaryToneLexicon | None = None,
        use_afrihubert_backbone: bool = False,
    ) -> "EnsembleToneExtractor":
        p = Path(bundle_dir_or_json)
        bundle_json = p / "calibration_bundle.json" if p.is_dir() else p
        data = json.loads(bundle_json.read_text(encoding="utf-8"))
        tw_name = data.get("tonecl_torch_weights")
        tw_path = (bundle_json.parent / tw_name) if tw_name else None
        return cls(
            aligner=aligner,
            hmm=ViterbiHMMComponent.from_dict(data["hmm"]),
            afrihubert=AfriHuBERTVowelProbe.from_dict(
                data["afrihubert"], use_backbone=use_afrihubert_backbone
            ),
            tonecl=ToneCLContrastiveCNN.from_dict(data["tonecl"], torch_weights_path=tw_path),
            wiktionary=wiktionary,
            weights=tuple(float(x) for x in data.get("weights", (0.45, 0.30, 0.25))),
            enable_afrihubert=bool(data.get("enable_afrihubert", True)),
            enable_tonecl=bool(data.get("enable_tonecl", True)),
        )


# ---------------------------------------------------------------------------
# Kill-Gate 2.1 Evaluator (--eval-calibration, target >= 85% syllable accuracy)
# ---------------------------------------------------------------------------
def _compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float] | None = None,
) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {
            "n_syllables": 0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "per_class": {},
            "confusion_matrix": {t: {t2: 0 for t2 in TONE_STATES} for t in TONE_STATES},
        }
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    acc = float(correct) / float(n)

    cm = {t: {t2: 0 for t2 in TONE_STATES} for t in TONE_STATES}
    for yt, yp in zip(y_true, y_pred):
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    per_class: dict[str, dict[str, Any]] = {}
    recalls: list[float] = []
    for cls_name in TONE_STATES:
        tp = cm[cls_name][cls_name]
        support = sum(cm[cls_name].values())
        pred_cnt = sum(cm[r][cls_name] for r in TONE_STATES)
        prec = float(tp) / float(pred_cnt) if pred_cnt > 0 else 0.0
        rec = float(tp) / float(support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            recalls.append(rec)
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(support),
        }

    out: dict[str, Any] = {
        "n_syllables": int(n),
        "n_correct": int(correct),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }
    if confidences is not None and len(confidences) == n:
        confs = np.asarray(confidences, dtype=np.float64)
        corr_mask = np.array([yt == yp for yt, yp in zip(y_true, y_pred)], dtype=bool)
        hi_mask = confs >= 0.75
        out["confidence_stats"] = {
            "mean_confidence": round(float(np.mean(confs)), 4),
            "mean_conf_correct": round(float(np.mean(confs[corr_mask])), 4) if np.any(corr_mask) else None,
            "mean_conf_incorrect": round(float(np.mean(confs[~corr_mask])), 4) if np.any(~corr_mask) else None,
            "high_conf_coverage_ge_075": round(float(np.mean(hi_mask)), 4),
            "high_conf_accuracy_ge_075": round(float(np.mean(corr_mask[hi_mask])), 4) if np.any(hi_mask) else None,
        }
    return out


def evaluate_calibration_kill_gate(
    extractor: EnsembleToneExtractor,
    eval_items: Sequence[dict[str, Any]],
    *,
    target_accuracy: float = KILL_GATE_2_1_TARGET,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate Kill-Gate 2.1 syllable tone accuracy against held-out labeled syllables.

    Supports both audio-backed items (`audio_path` + `utterance_text` + `syllable_index_in_phrase`)
    and scalar/feature-backed items (`f0_st_norm` + `prev_syllable_tone`).
    """
    labeled = [
        it
        for it in eval_items
        if (it.get("amos_gold_tone") or it.get("gold_tone")) in VALID_TONE_LABELS
        and not it.get("abstain_reason")
    ]

    y_true: list[str] = []
    pred_ens: list[str] = []
    pred_hmm: list[str] = []
    pred_hub: list[str] = []
    pred_tcl: list[str] = []
    confs_ens: list[float] = []
    illegal_downsteps = 0

    audio_cache: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    w_h, w_a, w_t = extractor._active_weights()

    for item in labeled:
        gold = str(item.get("amos_gold_tone") or item.get("gold_tone"))
        apath = item.get("audio_path")
        utext = normalize_text(str(item.get("utterance_text") or ""))
        prev_tone = item.get("prev_syllable_tone")
        syl_idx = item.get("syllable_index_in_phrase")

        evaluated_via_audio = False
        if apath and Path(str(apath)).exists() and utext:
            ck = (str(apath), utext)
            if ck not in audio_cache:
                rec, diag = extractor.extract_utterance(
                    utterance_id=str(item.get("utterance_id") or item.get("slot_id") or "eval"),
                    speaker_id=str(item.get("speaker_id") or "eval_spk"),
                    source=str(item.get("source_corpus") or "calibration"),
                    audio_path=str(apath),
                    untoned_text=utext,
                    split="val",
                    return_diagnostics=True,
                )
                audio_cache[ck] = (rec, diag)
            rec, diag = audio_cache[ck]
            aligns = diag.get("alignments", [])
            idx = int(syl_idx) if syl_idx is not None else None
            if idx is None and item.get("vowel_nucleus_time_s") is not None and aligns:
                target_t = float(item["vowel_nucleus_time_s"])
                idx = int(np.argmin([abs(a["nucleus_time_s"] - target_t) for a in aligns]))
            if idx is not None and 0 <= idx < len(rec["tbu_tones"]):
                p_e = str(rec["tbu_tones"][idx])
                c_e = float(rec["tbu_confidences"][idx])
                p_h = IDX_TO_TONE[int(np.argmax(diag["p_hmm"][idx]))]
                p_a = IDX_TO_TONE[int(np.argmax(diag["p_afrihubert"][idx]))]
                p_c = IDX_TO_TONE[int(np.argmax(diag["p_tonecl"][idx]))]
                if p_e == "!H" and (idx == 0 or rec["tbu_tones"][idx - 1] == "L"):
                    illegal_downsteps += 1
                y_true.append(gold)
                pred_ens.append(p_e)
                pred_hmm.append(p_h)
                pred_hub.append(p_a)
                pred_tcl.append(p_c)
                confs_ens.append(c_e)
                evaluated_via_audio = True

        if not evaluated_via_audio:
            feat, patch = features_from_calibration_item(item)
            f0_val = float(item.get("f0_st_norm") or 0.0)
            # Construct a 1- or 2-syllable local context for HMM so !H legality works cleanly
            if prev_tone in ("H", "!H"):
                prev_f0 = extractor.hmm.config.mu_h if prev_tone == "H" else (
                    extractor.hmm.config.mu_h - extractor.hmm.config.downstep_st
                )
                _, ph_seq = extractor.hmm.predict([(0.0, prev_f0), (0.25, f0_val)])
                p_h_vec = ph_seq[1]
            elif prev_tone == "L":
                _, ph_seq = extractor.hmm.predict([(0.0, extractor.hmm.config.mu_l), (0.25, f0_val)])
                p_h_vec = ph_seq[1]
            else:
                _, ph_seq = extractor.hmm.predict([(0.0, f0_val)])
                p_h_vec = ph_seq[0]

            p_a_vec = extractor.afrihubert.predict_proba(feat[None, :])[0] if w_a > 0 else np.full(3, 1.0 / 3.0)
            p_c_vec = extractor.tonecl.predict_proba(patch[None, :, :])[0] if w_t > 0 else np.full(3, 1.0 / 3.0)

            log_e = (
                w_h * np.log(np.clip(p_h_vec, 1e-9, 1.0))
                + w_a * np.log(np.clip(p_a_vec, 1e-9, 1.0))
                + w_t * np.log(np.clip(p_c_vec, 1e-9, 1.0))
            )
            p_e_vec = _softmax_rows(log_e[None, :])[0]
            # Enforce Akan phonological legality for !H
            if prev_tone not in ("H", "!H"):
                p_e_vec[2] = 0.0
                denom = float(np.sum(p_e_vec))
                if denom > 1e-12:
                    p_e_vec /= denom
            best_c = int(np.argmax(p_e_vec))
            p_e = IDX_TO_TONE[best_c]
            if p_e == "!H" and prev_tone not in ("H", "!H"):
                illegal_downsteps += 1

            y_true.append(gold)
            pred_ens.append(p_e)
            pred_hmm.append(IDX_TO_TONE[int(np.argmax(p_h_vec))])
            pred_hub.append(IDX_TO_TONE[int(np.argmax(p_a_vec))])
            pred_tcl.append(IDX_TO_TONE[int(np.argmax(p_c_vec))])
            confs_ens.append(round(float(p_e_vec[best_c]), 4))

    ens_metrics = _compute_classification_metrics(y_true, pred_ens, confs_ens)
    hmm_metrics = _compute_classification_metrics(y_true, pred_hmm)
    hub_metrics = _compute_classification_metrics(y_true, pred_hub)
    tcl_metrics = _compute_classification_metrics(y_true, pred_tcl)

    passed = bool(
        ens_metrics["n_syllables"] > 0
        and ens_metrics["accuracy"] >= float(target_accuracy)
        and illegal_downsteps == 0
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kill_gate_name": "Kill-Gate 2.1 (Acoustic Pseudo-Tone Syllable Accuracy)",
        "target_accuracy": float(target_accuracy),
        "kill_gate_passed": passed,
        "status": "PASS" if passed else "FAIL",
        "illegal_downstep_count": int(illegal_downsteps),
        "active_weights": {"hmm": w_h, "afrihubert": w_a, "tonecl": w_t},
        "ensemble": ens_metrics,
        "components": {
            "hmm_only": hmm_metrics,
            "afrihubert_only": hub_metrics,
            "tonecl_only": tcl_metrics,
        },
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        write_json_atomic(od / "kill_gate_2_1_report.json", report)
        md_lines = [
            "# Stage 3 Wave 2 — Kill-Gate 2.1 Calibration Report",
            "",
            f"- **Status:** `{report['status']}` (target `>= {target_accuracy * 100:.1f}%`)",
            f"- **Ensemble Syllable Accuracy:** `{ens_metrics['accuracy'] * 100:.2f}%` "
            f"({ens_metrics.get('n_correct', 0)}/{ens_metrics['n_syllables']})",
            f"- **Balanced Accuracy (H / L / !H):** `{ens_metrics['balanced_accuracy'] * 100:.2f}%`",
            f"- **Illegal `!H` transitions:** `{illegal_downsteps}`",
            "",
            "## Component Comparison",
            "| Component | Accuracy | Balanced Acc |",
            "|---|---:|---:|",
            f"| Ensemble | {ens_metrics['accuracy']*100:.2f}% | {ens_metrics['balanced_accuracy']*100:.2f}% |",
            f"| Viterbi HMM (a) | {hmm_metrics['accuracy']*100:.2f}% | {hmm_metrics['balanced_accuracy']*100:.2f}% |",
            f"| AfriHuBERT Probe (b) | {hub_metrics['accuracy']*100:.2f}% | {hub_metrics['balanced_accuracy']*100:.2f}% |",
            f"| ToneCL CNN (c) | {tcl_metrics['accuracy']*100:.2f}% | {tcl_metrics['balanced_accuracy']*100:.2f}% |",
            "",
            "## Per-Tone Breakdown (Ensemble)",
            "| Tone | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for t in TONE_STATES:
            pc = ens_metrics["per_class"].get(t, {})
            md_lines.append(
                f"| `{t}` | {pc.get('precision', 0.0)*100:.1f}% | {pc.get('recall', 0.0)*100:.1f}% | "
                f"{pc.get('f1', 0.0)*100:.1f}% | {pc.get('support', 0)} |"
            )
        tmp_md = od / "kill_gate_2_1_report.md.tmp"
        tmp_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        os.replace(tmp_md, od / "kill_gate_2_1_report.md")

    return report


# ---------------------------------------------------------------------------
# Clean Data Ingestion (`waxal_twi`, `BibleTTS` Asante, top-speaker `new-twi-tts`)
# ---------------------------------------------------------------------------
@dataclass
class UtteranceCandidate:
    id: str
    speaker_id: str
    source: str
    audio_path: str
    untoned_text: str
    duration_s: float
    orig_id: str = ""
    dialect: str | None = None
    quality_score: float | None = None


def _bibletts_strip(text: str) -> str:
    return " ".join(re.sub(r"[^A-Za-z0-9 ]", " ", unicodedata.normalize("NFC", text)).split())


def read_bible_vpl(path: Path | str) -> dict[tuple[str, int, int], str]:
    verses: dict[tuple[str, int, int], str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^(\S+) (\d+):(\d+) (.*)$", line.rstrip("\n"))
            if m:
                verses[(m[1], int(m[2]), int(m[3]))] = m[4]
    return verses


def restore_bible_text(stem: str, bt_text: str, verses: dict[tuple[str, int, int], str]) -> tuple[str, str | None]:
    import difflib

    m = BIBLE_STEM.match(stem)
    if not m:
        return "bad_name", None
    verse = verses.get((USFM_TO_VPL.get(m[1], m[1]), int(m[2]), int(m[3])))
    if verse is None:
        return "no_verse", None
    bt, want = _bibletts_strip(bt_text).split(), _bibletts_strip(verse).split()
    if bt == want:
        return "exact", verse
    kinds: set[str] = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=want, b=bt, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert" and all(USFM_MARKER.match(w) for w in bt[j1:j2]):
            kinds.add("markup")
        elif op == "replace" and (i2 - i1 == j2 - j1) and all(
            len(a) > 1 and a[1:] == b for a, b in zip(want[i1:i2], bt[j1:j2])
        ):
            kinds.add("initial")
        elif op == "delete" and all(len(a) == 1 for a in want[i1:i2]):
            kinds.add("initial")
        else:
            return "mismatch", None
    return ("initial" if "initial" in kinds else "markup"), verse


def _new_filter_stats() -> dict[str, Any]:
    return {
        "rows_seen": 0,
        "dropped_empty_or_non_latin": 0,
        "dropped_source_filter": 0,
        "dropped_leakage": 0,
        "dropped_fante": 0,
        "dropped_duration": 0,
        "dropped_speaker_budget": 0,
        "dropped_decode_error": 0,
        "kept": 0,
        "kept_hours": 0.0,
        "chunked_long_rows": 0,
        "leakage_by_source": Counter(),
        "fante_marker_counts": Counter(),
    }


def _finalize_filter_stats(st: dict[str, Any]) -> dict[str, Any]:
    out = dict(st)
    out["kept_hours"] = round(float(st["kept_hours"]), 4)
    out["leakage_by_source"] = dict(st["leakage_by_source"])
    out["fante_marker_counts"] = dict(st["fante_marker_counts"].most_common(20))
    return out


def _passes_text_and_dialect_gates(
    text: str,
    excl: ExclusionIndex | None,
    stats: dict[str, Any],
    *,
    dialect: str | None = None,
    source: str | None = None,
    speaker_id: str | None = None,
    drop_fante: bool = True,
) -> bool:
    if not text or not is_latin_text(text) or not find_akan_tbu_positions(text):
        stats["dropped_empty_or_non_latin"] += 1
        return False
    if excl is not None:
        hit = excl.check(text)
        if hit is not None:
            stats["dropped_leakage"] += 1
            for sname in hit["sources"]:
                stats["leakage_by_source"][sname] += 1
            return False
    if drop_fante and is_fante_utterance(text, dialect=dialect, source=source, speaker_id=speaker_id):
        stats["dropped_fante"] += 1
        for m in set(fante_markers_in(text)):
            stats["fante_marker_counts"][m] += 1
        return False
    return True


def select_top_speaker_candidates(
    candidates: Sequence[UtteranceCandidate],
    *,
    top_speakers: int = 20,
    max_hours: float = 60.0,
    min_speaker_hours: float = 0.0,
    min_speaker_seconds: float = 0.0,
    speaker_whitelist: Sequence[str] | None = None,
) -> tuple[list[UtteranceCandidate], dict[str, Any]]:
    """Select top-speaker subset up to `max_hours` for `new-twi-tts-aligned-ipa` (~60 h).

    Enforces a per-speaker minimum duration floor (``min_speaker_seconds``) to skip sliver
    speakers with too little total audio (e.g. ``spk_0009`` with only 3.96 s).
    """
    by_spk: dict[str, list[UtteranceCandidate]] = defaultdict(list)
    for c in candidates:
        by_spk[c.speaker_id].append(c)

    spk_hours = {spk: sum(x.duration_s for x in items) / 3600.0 for spk, items in by_spk.items()}
    spk_seconds = {spk: sum(x.duration_s for x in items) for spk, items in by_spk.items()}
    if speaker_whitelist:
        allowed = [s for s in speaker_whitelist if s in by_spk]
    else:
        # Filter out sliver speakers below the minimum seconds floor
        min_sec_floor = float(min_speaker_seconds)
        ranked = sorted(
            spk_hours.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        allowed = [
            spk for spk, hrs in ranked
            if hrs >= min_speaker_hours and spk_seconds.get(spk, 0.0) >= min_sec_floor
        ][: max(1, int(top_speakers))]

    selected: list[UtteranceCandidate] = []
    max_sec = float(max_hours) * 3600.0 if max_hours > 0 else float("inf")
    acc_sec = 0.0
    per_spk_kept: dict[str, float] = defaultdict(float)

    for spk in allowed:
        if acc_sec >= max_sec:
            break
        # Deterministic ordering within speaker (highest quality first if available, else id)
        items = sorted(
            by_spk[spk],
            key=lambda x: (-(x.quality_score if x.quality_score is not None else 0.0), x.id),
        )
        for item in items:
            if acc_sec + item.duration_s > max_sec and selected:
                break
            selected.append(item)
            acc_sec += item.duration_s
            per_spk_kept[spk] += item.duration_s / 3600.0

    summary = {
        "total_candidate_speakers": len(by_spk),
        "selected_speaker_count": len(per_spk_kept),
        "selected_speakers": sorted(per_spk_kept.keys()),
        "selected_hours": round(acc_sec / 3600.0, 4),
        "per_speaker_hours": {k: round(v, 4) for k, v in sorted(per_spk_kept.items())},
    }
    return selected, summary


def _read_audio_native_mono(audio_path: Path | str) -> tuple[np.ndarray, int]:
    """Read an audio file into mono float32 at native sample rate via soundfile (with wave fallback)."""
    p = Path(audio_path)
    try:
        import soundfile as sf

        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        wav = data.mean(axis=1).astype(np.float32)
        if len(wav) == 0 or sr <= 0:
            raise ValueError(f"Empty or invalid audio: {p}")
        return np.ascontiguousarray(wav, dtype=np.float32), int(sr)
    except Exception:
        if p.suffix.lower() != ".wav":
            raise
        import wave

        with wave.open(str(p), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        if n_frames == 0 or sr <= 0:
            raise ValueError(f"Empty or invalid WAV audio: {p}")
        if sampwidth == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sampwidth} in {p}")
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


def _write_wav_atomic(dst: Path, wav: np.ndarray, sr: int) -> None:
    """Atomically write mono float32 audio as a PCM_16 WAV file."""
    import soundfile as sf

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.wav")
    sf.write(str(tmp), np.asarray(wav, dtype=np.float32), int(sr), subtype="PCM_16")
    os.replace(tmp, dst)


def ingest_manifest_jsonl(
    manifest_path: Path | str,
    *,
    source_name: str,
    excl: ExclusionIndex | None,
    min_sec: float = 1.0,
    max_sec: float = 20.0,
    drop_fante: bool = True,
    require_qc_pass: bool = False,
    limit: int = 0,
    audio_cache_dir: Path | str | None = None,
) -> tuple[list[UtteranceCandidate], dict[str, Any]]:
    """Ingest a clean local JSONL manifest (e.g. `waxal_twi_clean.py` output or synthetic tests).

    When a row's duration exceeds ``max_sec`` and ``audio_path`` is readable, attempts to chunk
    the utterance on sentence/clause boundaries into ``<= max_sec`` WAV segments saved under
    ``audio_cache_dir``, applying ``ExclusionIndex`` and Fante checks to every chunk. Falls back
    to dropping the row if audio cannot be read or cannot be cleanly chunked.
    """
    import soundfile as sf

    stats = _new_filter_stats()
    out: list[UtteranceCandidate] = []
    p = Path(manifest_path)

    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        stats["rows_seen"] += 1

        if require_qc_pass and row.get("qc_pass") is False:
            stats["dropped_source_filter"] += 1
            continue

        uid = str(row.get("id") or f"{source_name}_{idx:07d}")
        if source_name == "waxal_twi" and (
            uid in EXCLUDED_WAXAL_TWI_IDS or str(row.get("orig_id") or "") in EXCLUDED_WAXAL_TWI_IDS
        ):
            stats["dropped_source_filter"] += 1
            continue

        raw_txt = str(row.get("untoned_text") or row.get("text") or row.get("transcription") or "")
        text = clean_waxal_text_safe(raw_txt) if source_name == "waxal_twi" else normalize_text(raw_txt)
        spk = str(row.get("speaker_id") or row.get("speaker") or f"{source_name}_spk0")
        dialect = row.get("dialect")

        if excl is not None and raw_txt != text:
            raw_hit = excl.check(raw_txt)
            if raw_hit is not None:
                stats["dropped_leakage"] += 1
                for sname in raw_hit["sources"]:
                    stats["leakage_by_source"][sname] += 1
                continue

        if not _passes_text_and_dialect_gates(
            text, excl, stats, dialect=dialect, source=source_name, speaker_id=spk, drop_fante=drop_fante
        ):
            continue

        apath = str(row.get("audio_path") or row.get("audio") or "")
        if not apath or not Path(apath).exists():
            stats["dropped_decode_error"] += 1
            continue

        dur = row.get("duration_s")
        if dur is None:
            dur = row.get("duration")
        if dur is None:
            try:
                dur = float(sf.info(apath).duration)
            except Exception:
                try:
                    wav_probe, sr_probe = _read_audio_native_mono(apath)
                    dur = float(len(wav_probe)) / float(sr_probe)
                except Exception:
                    stats["dropped_decode_error"] += 1
                    continue
        dur_f = float(dur)
        if dur_f < min_sec:
            stats["dropped_duration"] += 1
            continue

        orig_id_val = str(row.get("orig_id") or uid)
        quality_val = float(row["quality_score"]) if row.get("quality_score") is not None else None

        if dur_f > max_sec:
            try:
                wav, sr = _read_audio_native_mono(apath)
            except Exception:
                stats["dropped_decode_error"] += 1
                continue

            actual_dur = float(len(wav)) / float(sr)
            if actual_dur < min_sec:
                stats["dropped_duration"] += 1
                continue

            if actual_dur > max_sec:
                chunks = chunk_long_waxal_row(
                    text,
                    wav,
                    sr,
                    max_duration_s=max_sec,
                    min_duration_s=min_sec,
                )
                valid_chunks = [
                    (sub_text, sub_wav, sub_dur)
                    for sub_text, sub_wav, sub_dur in chunks
                    if min_sec <= sub_dur <= max_sec
                ]
                if not valid_chunks:
                    stats["dropped_duration"] += 1
                    continue

                cache_dir = (
                    Path(audio_cache_dir)
                    if audio_cache_dir is not None
                    else p.resolve().parent / f"{source_name}_chunks"
                )
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", uid)
                kept_from_row = 0
                for ci, (sub_text, sub_wav, sub_dur) in enumerate(valid_chunks):
                    sub_text_clean = (
                        clean_waxal_text_safe(sub_text)
                        if source_name == "waxal_twi"
                        else normalize_text(sub_text)
                    )
                    if not _passes_text_and_dialect_gates(
                        sub_text_clean,
                        excl,
                        stats,
                        dialect=dialect,
                        source=source_name,
                        speaker_id=spk,
                        drop_fante=drop_fante,
                    ):
                        continue
                    chunk_id = f"{safe_id}_c{ci}"
                    dst = cache_dir / f"{chunk_id}.wav"
                    need_write = True
                    if dst.exists():
                        try:
                            if abs(float(sf.info(str(dst)).duration) - float(sub_dur)) <= 0.05:
                                need_write = False
                        except Exception:
                            need_write = True
                    if need_write:
                        _write_wav_atomic(dst, sub_wav, sr)
                    out.append(
                        UtteranceCandidate(
                            id=chunk_id,
                            speaker_id=spk,
                            source=source_name,
                            audio_path=str(dst.resolve()),
                            untoned_text=sub_text_clean,
                            duration_s=float(sub_dur),
                            orig_id=orig_id_val,
                            dialect=str(dialect) if dialect else None,
                            quality_score=quality_val,
                        )
                    )
                    stats["kept"] += 1
                    stats["kept_hours"] += float(sub_dur) / 3600.0
                    kept_from_row += 1
                    if limit > 0 and len(out) >= limit:
                        break
                if kept_from_row > 0:
                    stats["chunked_long_rows"] += 1
                if limit > 0 and len(out) >= limit:
                    break
                continue
            dur_f = actual_dur

        out.append(
            UtteranceCandidate(
                id=uid,
                speaker_id=spk,
                source=source_name,
                audio_path=str(Path(apath).resolve()),
                untoned_text=text,
                duration_s=dur_f,
                orig_id=orig_id_val,
                dialect=str(dialect) if dialect else None,
                quality_score=quality_val,
            )
        )
        stats["kept"] += 1
        stats["kept_hours"] += dur_f / 3600.0
        if limit > 0 and len(out) >= limit:
            break

    return out, _finalize_filter_stats(stats)


def ingest_bibletts_folder(
    root_dir: Path | str,
    *,
    excl: ExclusionIndex | None,
    vpl_path: Path | str | None = None,
    min_sec: float = 1.0,
    max_sec: float = 20.0,
    drop_digits: bool = True,
    drop_fante: bool = True,
    limit: int = 0,
) -> tuple[list[UtteranceCandidate], dict[str, Any]]:
    """Ingest OpenSLR 129 BibleTTS Asante Twi folder (`*.flac`/`*.wav` + `.txt`), with optional VPL restore."""
    import soundfile as sf

    stats = _new_filter_stats()
    out: list[UtteranceCandidate] = []
    root = Path(root_dir)
    verses = read_bible_vpl(vpl_path) if vpl_path and Path(vpl_path).exists() else None

    audio_files = sorted(p for ext in ("*.flac", "*.wav") for p in root.rglob(ext))
    for audio_p in audio_files:
        txt_p = audio_p.with_suffix(".txt")
        if not txt_p.exists():
            continue
        stats["rows_seen"] += 1
        raw_txt = " ".join(txt_p.read_text(encoding="utf-8").split())
        if verses is not None:
            _, restored = restore_bible_text(audio_p.stem, raw_txt, verses)
            if restored is None:
                stats["dropped_source_filter"] += 1
                continue
            text = normalize_text(restored)
        else:
            text = normalize_text(raw_txt)

        if drop_digits and re.search(r"\d", text):
            stats["dropped_source_filter"] += 1
            continue

        spk = "bibletts_asante_narrator"
        if not _passes_text_and_dialect_gates(
            text, excl, stats, dialect="Asante", source="bibletts_asante", speaker_id=spk, drop_fante=drop_fante
        ):
            continue

        try:
            dur_f = float(sf.info(str(audio_p)).duration)
        except Exception:
            stats["dropped_decode_error"] += 1
            continue
        if not (min_sec <= dur_f <= max_sec):
            stats["dropped_duration"] += 1
            continue

        uid = f"bibletts_{audio_p.stem}"
        out.append(
            UtteranceCandidate(
                id=uid,
                speaker_id=spk,
                source="bibletts_asante",
                audio_path=str(audio_p.resolve()),
                untoned_text=text,
                duration_s=dur_f,
                orig_id=uid,
                dialect="Asante",
            )
        )
        stats["kept"] += 1
        stats["kept_hours"] += dur_f / 3600.0
        if limit > 0 and len(out) >= limit:
            break

    return out, _finalize_filter_stats(stats)


def chunk_long_waxal_row(
    text: str,
    wav: np.ndarray,
    sr: int,
    *,
    max_duration_s: float = 18.0,
    min_duration_s: float = 1.0,
    _split_level: int = 0,
) -> list[tuple[str, np.ndarray, float]]:
    """Split a long ``waxal_twi`` row on sentence/clause boundaries into <= ``max_duration_s`` segments.

    Returns a list of ``(sub_text, sub_wav, duration_s)`` tuples. Uses proportional audio
    splitting based on character position, trying sentence boundaries (``.``, ``?``, ``!``)
    first and clause boundaries (``,``, ``;``, ``:``) second. Consecutive short segments are
    greedily grouped up to ``max_duration_s``. Returns ``[]`` if an utterance exceeding
    ``max_duration_s`` cannot be cleanly split on sentence or clause boundaries.
    """
    if sr <= 0 or len(wav) == 0:
        return []
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    dur_total = float(len(wav)) / float(sr)
    if dur_total <= max_duration_s:
        return [(cleaned, wav, dur_total)] if dur_total >= min_duration_s else []

    # Level 0: sentence boundaries (.!?); Level 1: clause boundaries (,;:)
    segments: list[str] = []
    next_level = _split_level + 1
    if _split_level == 0:
        segments = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if len(segments) < 2:
            _split_level = 1
            next_level = 2
    if _split_level == 1:
        segments = [s.strip() for s in re.split(r"(?<=[,;:])\s+", cleaned) if s.strip()]
        next_level = 2

    if len(segments) < 2:
        return []

    # Proportional sample bounds by character count (gapless coverage of wav)
    char_counts = [len(s) for s in segments]
    total_chars = sum(char_counts)
    if total_chars <= 0:
        return []
    cum_chars = [0]
    for c in char_counts:
        cum_chars.append(cum_chars[-1] + c)
    bounds = [int(round((cc / total_chars) * len(wav))) for cc in cum_chars]
    bounds[0] = 0
    bounds[-1] = len(wav)

    # Greedily group consecutive segments up to max_duration_s
    groups: list[tuple[str, np.ndarray, float]] = []
    g_start_idx = 0
    while g_start_idx < len(segments):
        g_end_idx = g_start_idx + 1
        while g_end_idx < len(segments):
            cand_dur = float(bounds[g_end_idx + 1] - bounds[g_start_idx]) / float(sr)
            if cand_dur <= max_duration_s:
                g_end_idx += 1
            else:
                break
        s_start = bounds[g_start_idx]
        s_end = bounds[g_end_idx]
        if s_end > s_start:
            g_text = " ".join(segments[g_start_idx:g_end_idx]).strip()
            g_wav = wav[s_start:s_end]
            g_dur = float(len(g_wav)) / float(sr)
            groups.append((g_text, g_wav, g_dur))
        g_start_idx = g_end_idx

    final: list[tuple[str, np.ndarray, float]] = []
    for sub_text, sub_wav, sub_dur in groups:
        if sub_dur > max_duration_s:
            if next_level <= 1:
                final.extend(
                    chunk_long_waxal_row(
                        sub_text,
                        sub_wav,
                        sr,
                        max_duration_s=max_duration_s,
                        min_duration_s=min_duration_s,
                        _split_level=next_level,
                    )
                )
        elif sub_dur >= min_duration_s and sub_text:
            final.append((sub_text, sub_wav, sub_dur))
    return final


def ingest_waxal_twi_parquets(
    parquet_files: Sequence[Path | str] | None,
    wav_cache_dir: Path | str,
    *,
    excl: ExclusionIndex | None,
    min_sec: float = 1.0,
    max_sec: float = 20.0,
    drop_fante: bool = True,
    limit: int = 0,
) -> tuple[list[UtteranceCandidate], dict[str, Any]]:
    """Ingest `google/WaxalNLP` `twi_tts` parquets, excluding `twi_898`/`twi_50` and held-out leaks."""
    import pyarrow.parquet as pq
    import soundfile as sf

    if not parquet_files:
        from huggingface_hub import hf_hub_download

        parquet_files = [
            hf_hub_download(WAXAL_REPO, f, repo_type="dataset") for f in WAXAL_TWI_PARQUET_FILES
        ]

    cache_dir = Path(wav_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats = _new_filter_stats()
    out: list[UtteranceCandidate] = []

    for shard_idx, fpath in enumerate(parquet_files):
        pf = pq.ParquetFile(str(fpath))
        schema_cols = set(pf.schema_arrow.names)
        text_col = next((c for c in ("text", "transcription", "sentence") if c in schema_cols), None)
        if text_col is None or "audio" not in schema_cols:
            raise ValueError(f"{fpath}: expected text & audio columns, found {pf.schema_arrow.names}")
        cols = [c for c in ("id", "speaker_id", text_col, "audio") if c in schema_cols]
        row_idx = 0
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg, columns=cols).to_pydict()
            for k in range(len(batch[text_col])):
                cur_row = row_idx
                row_idx += 1
                stats["rows_seen"] += 1
                clip_id = str(batch["id"][k]) if "id" in batch and batch["id"][k] is not None else f"twi_s{shard_idx}_{cur_row:05d}"
                if clip_id in EXCLUDED_WAXAL_TWI_IDS:
                    stats["dropped_source_filter"] += 1
                    continue

                raw_text = str(batch[text_col][k] or "")
                text = clean_waxal_text_safe(raw_text)
                spk_raw = batch["speaker_id"][k] if "speaker_id" in batch and batch["speaker_id"][k] is not None else "0"
                spk = f"waxal_twi_spk_{spk_raw}"

                # Check BOTH raw and cleaned text against zero-leakage ExclusionIndex
                if excl is not None and excl.check(raw_text) is not None:
                    hit = excl.check(raw_text)
                    stats["dropped_leakage"] += 1
                    if hit:
                        for sname in hit["sources"]:
                            stats["leakage_by_source"][sname] += 1
                    continue

                if not _passes_text_and_dialect_gates(
                    text, excl, stats, dialect="Asante", source="waxal_twi", speaker_id=spk, drop_fante=drop_fante
                ):
                    continue

                audio = batch["audio"][k]
                try:
                    wav, sr, dur_f = load_audio_mono(audio, target_sr=ALIGNER_SR)
                except Exception:
                    stats["dropped_decode_error"] += 1
                    continue

                # For waxal_twi rows longer than max_sec, chunk on sentence/clause boundaries
                # instead of dropping them (recovers ~38% of clean studio WAXAL speech).
                if dur_f > max_sec:
                    chunks = chunk_long_waxal_row(text, wav, sr, max_duration_s=max_sec, min_duration_s=min_sec)
                    valid_chunks = [
                        (sub_text, sub_wav, sub_dur)
                        for sub_text, sub_wav, sub_dur in chunks
                        if min_sec <= sub_dur <= max_sec
                    ]
                    if not valid_chunks:
                        stats["dropped_duration"] += 1
                        continue
                    kept_from_row = 0
                    for ci, (sub_text, sub_wav, sub_dur) in enumerate(valid_chunks):
                        sub_text_clean = clean_waxal_text_safe(sub_text)
                        if not _passes_text_and_dialect_gates(
                            sub_text_clean, excl, stats, dialect="Asante", source="waxal_twi", speaker_id=spk, drop_fante=drop_fante
                        ):
                            continue
                        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", clip_id)
                        chunk_id = f"waxal_twi_{safe_id}_c{ci}"
                        dst = cache_dir / f"{chunk_id}.flac"
                        if not dst.exists():
                            tmp = dst.with_name(dst.name + ".tmp.flac")
                            sf.write(str(tmp), sub_wav, sr)
                            os.replace(tmp, dst)
                        out.append(
                            UtteranceCandidate(
                                id=chunk_id,
                                speaker_id=spk,
                                source="waxal_twi",
                                audio_path=str(dst.resolve()),
                                untoned_text=sub_text_clean,
                                duration_s=sub_dur,
                                orig_id=clip_id,
                                dialect="Asante",
                            )
                        )
                        stats["kept"] += 1
                        stats["kept_hours"] += sub_dur / 3600.0
                        kept_from_row += 1
                        if limit > 0 and len(out) >= limit:
                            if kept_from_row > 0:
                                stats["chunked_long_rows"] += 1
                            return out, _finalize_filter_stats(stats)
                    if kept_from_row > 0:
                        stats["chunked_long_rows"] += 1
                    continue

                if not (min_sec <= dur_f <= max_sec):
                    stats["dropped_duration"] += 1
                    continue

                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", clip_id)
                dst = cache_dir / f"waxal_twi_{safe_id}.flac"
                if not dst.exists():
                    tmp = dst.with_name(dst.name + ".tmp.flac")
                    sf.write(str(tmp), wav, sr)
                    os.replace(tmp, dst)

                out.append(
                    UtteranceCandidate(
                        id=f"waxal_twi_{safe_id}",
                        speaker_id=spk,
                        source="waxal_twi",
                        audio_path=str(dst.resolve()),
                        untoned_text=text,
                        duration_s=dur_f,
                        orig_id=clip_id,
                        dialect="Asante",
                    )
                )
                stats["kept"] += 1
                stats["kept_hours"] += dur_f / 3600.0
                if limit > 0 and len(out) >= limit:
                    return out, _finalize_filter_stats(stats)

    return out, _finalize_filter_stats(stats)


def ingest_new_twi_tts_top_speakers(
    wav_cache_dir: Path | str,
    *,
    excl: ExclusionIndex | None,
    manifest_path: Path | str | None = None,
    top_speakers: int = 20,
    max_hours: float = 60.0,
    min_speaker_hours: float = 0.5,
    min_speaker_seconds: float = 0.0,
    min_sec: float = 1.0,
    max_sec: float = 20.0,
    drop_fante: bool = True,
    speaker_whitelist: Sequence[str] | None = None,
    limit: int = 0,
) -> tuple[list[UtteranceCandidate], dict[str, Any]]:
    """Ingest top-speaker subset (~60 h) of `ghanaopenai/new-twi-tts-aligned-ipa`."""
    if manifest_path is not None:
        cands, base_stats = ingest_manifest_jsonl(
            manifest_path,
            source_name="new_twi_tts",
            excl=excl,
            min_sec=min_sec,
            max_sec=max_sec,
            drop_fante=drop_fante,
            require_qc_pass=True,
            limit=0,
            audio_cache_dir=wav_cache_dir,
        )
        selected, spk_sum = select_top_speaker_candidates(
            cands,
            top_speakers=top_speakers,
            max_hours=max_hours,
            min_speaker_hours=min_speaker_hours,
            min_speaker_seconds=min_speaker_seconds,
            speaker_whitelist=speaker_whitelist,
        )
        if limit > 0:
            selected = selected[:limit]
        base_stats["dropped_speaker_budget"] = len(cands) - len(selected)
        base_stats["kept"] = len(selected)
        base_stats["kept_hours"] = round(sum(x.duration_s for x in selected) / 3600.0, 4)
        base_stats["top_speaker_selection"] = spk_sum
        return selected, base_stats

    import soundfile as sf
    from datasets import Audio, load_dataset

    cache_dir = Path(wav_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats = _new_filter_stats()
    cands_all: list[UtteranceCandidate] = []
    max_sec_budget = float(max_hours) * 3600.0 if max_hours > 0 else float("inf")
    allowed_set = set(speaker_whitelist) if speaker_whitelist else None

    for split in ("train", "test"):
        ds = load_dataset(NEW_TWI_TTS_REPO, split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        for i, row in enumerate(ds):
            stats["rows_seen"] += 1
            if row.get("qc_pass") is False:
                stats["dropped_source_filter"] += 1
                continue
            spk_raw = (
                row.get("speaker_id")
                or row.get("pseudo_speaker_id")
                or row.get("speaker")
                or "unknown"
            )
            spk = f"new_twi_spk_{spk_raw}"
            if allowed_set is not None and spk not in allowed_set and str(spk_raw) not in allowed_set:
                stats["dropped_speaker_budget"] += 1
                continue

            text = normalize_text(str(row.get("text") or row.get("transcription") or ""))
            if not _passes_text_and_dialect_gates(
                text,
                excl,
                stats,
                dialect=row.get("dialect"),
                source="new_twi_tts",
                speaker_id=spk,
                drop_fante=drop_fante,
            ):
                continue

            try:
                wav, sr, dur_f = load_audio_mono(row["audio"], target_sr=ALIGNER_SR)
            except Exception:
                stats["dropped_decode_error"] += 1
                continue
            if not (min_sec <= dur_f <= max_sec):
                stats["dropped_duration"] += 1
                continue

            uid = f"new_twi_{split}_{i:07d}"
            dst = cache_dir / f"{uid}.flac"
            if not dst.exists():
                tmp = dst.with_name(dst.name + ".tmp.flac")
                sf.write(str(tmp), wav, sr)
                os.replace(tmp, dst)

            cands_all.append(
                UtteranceCandidate(
                    id=uid,
                    speaker_id=spk,
                    source="new_twi_tts",
                    audio_path=str(dst.resolve()),
                    untoned_text=text,
                    duration_s=dur_f,
                    orig_id=uid,
                    quality_score=float(row["dnsmos_ovr"]) if row.get("dnsmos_ovr") is not None else None,
                )
            )
            if limit > 0 and len(cands_all) >= limit * 3:
                break
            if allowed_set is not None and sum(x.duration_s for x in cands_all) >= max_sec_budget:
                break

    selected, spk_sum = select_top_speaker_candidates(
        cands_all,
        top_speakers=top_speakers,
        max_hours=max_hours,
        min_speaker_hours=min_speaker_hours,
        min_speaker_seconds=min_speaker_seconds,
        speaker_whitelist=speaker_whitelist,
    )
    if limit > 0:
        selected = selected[:limit]

    stats["dropped_speaker_budget"] += len(cands_all) - len(selected)
    stats["kept"] = len(selected)
    stats["kept_hours"] = sum(x.duration_s for x in selected) / 3600.0
    final_stats = _finalize_filter_stats(stats)
    final_stats["top_speaker_selection"] = spk_sum
    return selected, final_stats


def assign_splits(
    candidates: Sequence[UtteranceCandidate],
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, str]:
    """Deterministic `orig_id`-grouped, speaker-stratified `train`/`val` split assignment."""
    by_spk_orig: dict[str, list[str]] = defaultdict(list)
    seen_orig_by_spk: dict[str, set[str]] = defaultdict(set)
    for c in candidates:
        oid = c.orig_id or c.id
        if oid not in seen_orig_by_spk[c.speaker_id]:
            seen_orig_by_spk[c.speaker_id].add(oid)
            by_spk_orig[c.speaker_id].append(oid)

    orig_to_split: dict[tuple[str, str], str] = {}
    for spk, oids in by_spk_orig.items():
        if val_ratio <= 0.0 or len(oids) < 2:
            for oid in oids:
                orig_to_split[(spk, oid)] = "train"
            continue
        ranked = sorted(
            oids,
            key=lambda oid: hashlib.sha256(f"{seed}:{spk}:{oid}".encode("utf-8")).hexdigest(),
        )
        n_val = max(1, int(round(len(ranked) * float(val_ratio))))
        n_val = min(n_val, len(ranked) - 1)
        val_set = set(ranked[:n_val])
        for oid in oids:
            orig_to_split[(spk, oid)] = "val" if oid in val_set else "train"

    return {c.id: orig_to_split[(c.speaker_id, c.orig_id or c.id)] for c in candidates}


# ---------------------------------------------------------------------------
# Resume-Safe Extraction Driver + Periodic Atomic Drive Backup
# ---------------------------------------------------------------------------
def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def compute_speaker_f0_refs(
    candidates: Sequence[UtteranceCandidate],
    *,
    out_dir: Path | str,
    max_utterances_per_speaker: int = 50,
    min_voiced_frames: int = 3,
) -> dict[str, float]:
    """Precompute per-speaker median voiced F0 (Hz) across a sample of utterances.

    Caches results in ``speaker_f0_refs.json`` inside ``out_dir`` for resumability.
    Falls back to per-utterance median (``None``) when a speaker has too few voiced frames.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "speaker_f0_refs.json"

    # Load cached refs
    cached: dict[str, float] = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    # Group candidates by speaker
    by_spk: dict[str, list[UtteranceCandidate]] = defaultdict(list)
    for c in candidates:
        by_spk[c.speaker_id].append(c)

    refs: dict[str, float] = {}
    changed = False
    for spk, items in by_spk.items():
        if spk in cached:
            refs[spk] = float(cached[spk])
            continue
        # Sample up to N utterances for this speaker
        sampled = items[:max_utterances_per_speaker]
        all_f0: list[float] = []
        for cand in sampled:
            try:
                wav, sr, _ = load_audio_mono(cand.audio_path, target_sr=ALIGNER_SR)
            except Exception:
                continue
            track = extract_f0_track_v2(wav, sr=sr)
            f0_hz = track["f0_hz"]
            voiced = f0_hz[np.isfinite(f0_hz) & (f0_hz > 0)]
            all_f0.extend(voiced.tolist())
        if len(all_f0) >= min_voiced_frames:
            refs[spk] = float(np.median(all_f0))
            changed = True
        else:
            refs[spk] = 0.0  # sentinel: fallback to per-utterance median
            changed = True

    # Also carry forward any cached speakers not in current candidates
    for spk, val in cached.items():
        if spk not in refs:
            refs[spk] = float(val)

    if changed:
        write_json_atomic(cache_path, refs)
    return refs


def _sync_drive_backup(local_out: Path, drive_backup_dir: Path | None) -> None:
    if drive_backup_dir is None:
        return
    drive_backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "tone_corpus.jsonl",
        "train.jsonl",
        "val.jsonl",
        "extract_state.json",
        "prep_stats.json",
        "kill_gate_2_1_report.json",
        "kill_gate_2_1_report.md",
    ):
        src = local_out / fname
        if src.is_file():
            _copy_file_atomic(src, drive_backup_dir / fname)
    cal_dir = local_out / "calibration_bundle"
    if cal_dir.is_dir():
        dst_cal = drive_backup_dir / "calibration_bundle"
        dst_cal.mkdir(parents=True, exist_ok=True)
        for f in cal_dir.iterdir():
            if f.is_file():
                _copy_file_atomic(f, dst_cal / f.name)


def run_extraction_pipeline(
    candidates: Sequence[UtteranceCandidate],
    extractor: EnsembleToneExtractor,
    out_dir: Path | str,
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
    min_confidence: float = 0.0,
    tone_style: str = "unicode",
    language_id: str = DEFAULT_LANGUAGE_ID,
    resume: bool = True,
    drive_backup_dir: Path | str | None = None,
    backup_every_min: float = 30.0,
    cu_cap: float = 0.0,
    cu_rate: float = 2.73,
    prior_cu: float = 0.0,
    cu_reserve: float = 1.0,
    excl: ExclusionIndex | None = None,
    drop_fante: bool = True,
    speaker_f0_refs: dict[str, float] | None = None,
    compute_speaker_refs: bool = True,
) -> dict[str, Any]:
    """Resume-safe extraction of candidates to standardized JSONL (`tone_corpus.jsonl`, `train.jsonl`, `val.jsonl`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(drive_backup_dir) if drive_backup_dir else None

    corpus_jsonl = out / "tone_corpus.jsonl"
    train_jsonl = out / "train.jsonl"
    val_jsonl = out / "val.jsonl"

    seen_ids: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if resume and corpus_jsonl.exists():
        for line in corpus_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("id"):
                    seen_ids.add(str(rec["id"]))
                    existing_records.append(rec)
            except json.JSONDecodeError:
                continue

    split_map = assign_splits(candidates, val_ratio=val_ratio, seed=seed)

    # Precompute per-speaker F0 reference Hz for speaker-normalized semitone extraction
    if speaker_f0_refs is None and compute_speaker_refs:
        speaker_f0_refs = compute_speaker_f0_refs(candidates, out_dir=out_dir)
    if speaker_f0_refs is None:
        speaker_f0_refs = {}

    t0 = time.time()
    last_backup_t = t0
    new_written = 0
    skipped_resume = 0
    dropped_low_conf = 0
    dropped_post_gate = 0
    stopped_by_cu_cap = False

    mode = "a" if (resume and corpus_jsonl.exists()) else "w"
    with (
        open(corpus_jsonl, mode, encoding="utf-8") as f_all,
        open(train_jsonl, mode, encoding="utf-8") as f_tr,
        open(val_jsonl, mode, encoding="utf-8") as f_va,
    ):
        for cand in candidates:
            if cand.id in seen_ids:
                skipped_resume += 1
                continue

            # Hard CU cap check before processing next utterance
            if cu_cap > 0:
                elapsed_cu = prior_cu + ((time.time() - t0) / 3600.0) * cu_rate
                if elapsed_cu >= (cu_cap - cu_reserve):
                    stopped_by_cu_cap = True
                    break

            # Defense-in-depth leakage & Fante check right before extraction
            if excl is not None and excl.check(cand.untoned_text) is not None:
                dropped_post_gate += 1
                continue
            if drop_fante and is_fante_utterance(
                cand.untoned_text, dialect=cand.dialect, source=cand.source, speaker_id=cand.speaker_id
            ):
                dropped_post_gate += 1
                continue

            rec = extractor.extract_utterance(
                utterance_id=cand.id,
                speaker_id=cand.speaker_id,
                source=cand.source,
                audio_path=cand.audio_path,
                untoned_text=cand.untoned_text,
                split=split_map.get(cand.id, "train"),
                tone_style=tone_style,
                language_id=language_id,
                speaker_ref_hz=speaker_f0_refs.get(cand.speaker_id) or None,
            )

            # Enforce exact round-trip invariant
            assert strip_surface_tones(rec["toned_unicode"], style="unicode") == rec["untoned_text"]
            assert strip_surface_tones(rec["toned_ascii"], style="ascii") == rec["untoned_text"]

            if float(rec["mean_confidence"]) < float(min_confidence):
                dropped_low_conf += 1
                continue

            # Emit standardized JSONL schema + Step 2.3 compatibility aliases
            strict_rec = {k: rec[k] for k in (*STANDARD_JSONL_FIELDS, *STEP23_COMPAT_FIELDS)}
            line_str = json.dumps(strict_rec, ensure_ascii=False) + "\n"
            f_all.write(line_str)
            if strict_rec["split"] == "val":
                f_va.write(line_str)
            else:
                f_tr.write(line_str)

            seen_ids.add(cand.id)
            existing_records.append(strict_rec)
            new_written += 1

            if new_written % 50 == 0:
                f_all.flush()
                f_tr.flush()
                f_va.flush()

            if drive_dir is not None and backup_every_min > 0:
                if (time.time() - last_backup_t) >= backup_every_min * 60.0:
                    f_all.flush()
                    f_tr.flush()
                    f_va.flush()
                    _sync_drive_backup(out, drive_dir)
                    last_backup_t = time.time()

    tone_counts = Counter(t for r in existing_records for t in r.get("tbu_tones", []) if t)
    source_counts = Counter(r["source"] for r in existing_records)
    split_counts = Counter(r["split"] for r in existing_records)
    confs = [float(r["mean_confidence"]) for r in existing_records if r.get("tbu_tones")]

    state = {
        "schema_version": "1.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": len(existing_records),
        "new_written": int(new_written),
        "skipped_resume": int(skipped_resume),
        "dropped_low_conf": int(dropped_low_conf),
        "dropped_post_gate": int(dropped_post_gate),
        "stopped_by_cu_cap": bool(stopped_by_cu_cap),
        "source_counts": dict(sorted(source_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "tone_counts": dict(sorted(tone_counts.items())),
        "mean_utterance_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        "speaker_f0_refs": {k: round(v, 2) for k, v in sorted(speaker_f0_refs.items())} if speaker_f0_refs else {},
        "output_jsonl": str(corpus_jsonl),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
    }
    write_json_atomic(out / "extract_state.json", state)
    if drive_dir is not None:
        _sync_drive_backup(out, drive_dir)
    return state


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 3 Wave 2 Step 2.1: Acoustic Pseudo-Tone Extractor & Calibration Pipeline."
    )
    # Actions
    p.add_argument("--calibrate", action="store_true", help="Calibrate 3-component ensemble on Wiktionary + Amos JSON.")
    p.add_argument("--extract", action="store_true", help="Run clean ingestion & pseudo-tone extraction to JSONL.")
    p.add_argument(
        "--eval-calibration",
        action="store_true",
        help="Run Kill-Gate 2.1 syllable tone accuracy evaluation vs held-out labeled syllables (target >= 85%%).",
    )
    p.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit non-zero if Kill-Gate 2.1 fails during --eval-calibration.",
    )
    p.add_argument("--target-accuracy", type=float, default=KILL_GATE_2_1_TARGET)

    # Paths & calibration inputs
    p.add_argument("--out", type=Path, required=True, help="Output directory for JSONLs, calibration bundle, reports.")
    p.add_argument("--drive-backup-dir", type=Path, default=None, help="Optional Google Drive backup mirror directory.")
    p.add_argument("--backup-every-min", type=float, default=30.0, help="Drive backup interval in minutes (default: 30).")
    p.add_argument("--calibration-bundle", type=Path, default=None, help="Existing calibration_bundle dir/JSON to load.")
    p.add_argument("--wiktionary-json", type=Path, default=DEFAULT_WIKTIONARY_JSON)
    p.add_argument("--amos-calibration-json", type=Path, default=None, help="Optional Amos 60-syllable labeled JSON.")
    p.add_argument("--eval-calibration-json", type=Path, default=None, help="Held-out labeled syllables JSON for Kill-Gate 2.1.")
    p.add_argument("--amos-weight", type=float, default=3.0)

    # Sources
    p.add_argument(
        "--sources",
        nargs="+",
        default=["waxal_twi"],
        choices=["waxal_twi", "bibletts", "new_twi_tts", "manifest"],
        help="Input corpora to ingest.",
    )
    p.add_argument("--waxal-twi-manifest", type=Path, default=None)
    p.add_argument("--waxal-twi-parquets", nargs="*", default=None)
    p.add_argument("--bibletts-dir", type=Path, default=None)
    p.add_argument("--bibletts-vpl", type=Path, default=None)
    p.add_argument("--new-twi-manifest", type=Path, default=None)
    p.add_argument("--manifest-jsonl", type=Path, default=None)
    p.add_argument("--top-speakers", type=int, default=20)
    p.add_argument("--max-new-twi-hours", type=float, default=60.0)
    p.add_argument("--min-speaker-hours", type=float, default=0.5)
    p.add_argument("--min-speaker-seconds", type=float, default=300.0,
                   help="Per-speaker minimum total audio seconds (skip sliver speakers, default 300s).")
    p.add_argument("--speaker-whitelist", type=Path, default=None)
    p.add_argument("--min-sec", type=float, default=1.0)
    p.add_argument("--max-sec", type=float, default=20.0)
    p.add_argument("--limit", type=int, default=0)

    # Zero-leakage ExclusionIndex
    p.add_argument("--eval-30-json", type=Path, default=DEFAULT_EVAL_30_PATH)
    p.add_argument("--minimal-pairs-json", type=Path, default=DEFAULT_MINIMAL_PAIRS_PATH)
    p.add_argument("--eval-220-tsv", type=Path, default=DEFAULT_EVAL_220_PATH)
    p.add_argument("--waxal-aka-test", type=Path, default=None)
    p.add_argument("--load-waxal-test", action="store_true")
    p.add_argument("--exclude-file", action="append", default=[])
    p.add_argument("--no-drop-fante", action="store_true")

    # Model / ensemble controls
    p.add_argument("--aligner-backend", choices=("auto", "mms", "wav2vec2", "fallback"), default="auto")
    p.add_argument("--aligner-model", default=DEFAULT_ALIGNER_MODEL)
    p.add_argument("--device", default="auto")
    p.add_argument("--afrihubert-model", default=DEFAULT_AFRIHUBERT_MODEL)
    p.add_argument("--use-afrihubert-backbone", action="store_true")
    p.add_argument("--disable-afrihubert", action="store_true")
    p.add_argument("--disable-tonecl", action="store_true")
    p.add_argument("--min-confidence", type=float, default=0.0)
    p.add_argument("--tone-style", choices=("unicode", "ascii"), default="unicode")
    p.add_argument("--language-id", default=DEFAULT_LANGUAGE_ID)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true")

    # CU budget guard
    p.add_argument("--cu-cap", type=float, default=0.0)
    p.add_argument("--cu-rate", type=float, default=2.73)
    p.add_argument("--prior-cu", type=float, default=0.0)
    p.add_argument("--cu-reserve", type=float, default=1.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (args.calibrate or args.extract or args.eval_calibration):
        parser.print_help()
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    wikt = WiktionaryToneLexicon.from_json(args.wiktionary_json)
    aligner = TBUForcedAligner(
        backend=args.aligner_backend,
        model_id=args.aligner_model,
        device=args.device,
    )

    if args.calibration_bundle is not None and Path(args.calibration_bundle).exists():
        extractor = EnsembleToneExtractor.load_calibration(
            args.calibration_bundle,
            aligner=aligner,
            wiktionary=wikt,
            use_afrihubert_backbone=bool(args.use_afrihubert_backbone),
        )
    else:
        extractor = EnsembleToneExtractor(
            aligner=aligner,
            afrihubert=AfriHuBERTVowelProbe(
                model_id=args.afrihubert_model,
                device=args.device,
                use_backbone=bool(args.use_afrihubert_backbone),
            ),
            tonecl=ToneCLContrastiveCNN(seed=args.seed),
            wiktionary=wikt,
            enable_afrihubert=not bool(args.disable_afrihubert),
            enable_tonecl=not bool(args.disable_tonecl),
        )

    excl = build_wave2_exclusions(
        eval_30_path=args.eval_30_json,
        minimal_pairs_path=args.minimal_pairs_json,
        eval_220_path=args.eval_220_tsv,
        waxal_test_file=args.waxal_aka_test,
        extra_files=args.exclude_file,
        load_waxal_test=bool(args.load_waxal_test),
        require_explicit_paths=False,
    )
    drop_fante = not bool(args.no_drop_fante)

    candidates: list[UtteranceCandidate] = []
    prep_stats: dict[str, Any] = {
        "exclusion_sources": excl.source_counts,
        "sources": {},
    }

    if args.extract or (args.calibrate and not args.amos_calibration_json):
        wav_cache = args.out / "audio_cache"
        spk_wl: list[str] | None = None
        if args.speaker_whitelist and args.speaker_whitelist.exists():
            wl_data = json.loads(args.speaker_whitelist.read_text(encoding="utf-8"))
            spk_wl = [str(x) for x in (wl_data if isinstance(wl_data, list) else wl_data.get("speakers", []))]

        for src in args.sources:
            if src == "waxal_twi":
                if args.waxal_twi_manifest and args.waxal_twi_manifest.exists():
                    c, st = ingest_manifest_jsonl(
                        args.waxal_twi_manifest,
                        source_name="waxal_twi",
                        excl=excl,
                        min_sec=args.min_sec,
                        max_sec=args.max_sec,
                        drop_fante=drop_fante,
                        limit=args.limit,
                        audio_cache_dir=wav_cache / "waxal_twi",
                    )
                else:
                    c, st = ingest_waxal_twi_parquets(
                        args.waxal_twi_parquets,
                        wav_cache / "waxal_twi",
                        excl=excl,
                        min_sec=args.min_sec,
                        max_sec=args.max_sec,
                        drop_fante=drop_fante,
                        limit=args.limit,
                    )
                candidates.extend(c)
                prep_stats["sources"]["waxal_twi"] = st
            elif src == "bibletts":
                if not args.bibletts_dir or not args.bibletts_dir.exists():
                    raise FileNotFoundError(f"--bibletts-dir required for source 'bibletts': {args.bibletts_dir}")
                c, st = ingest_bibletts_folder(
                    args.bibletts_dir,
                    excl=excl,
                    vpl_path=args.bibletts_vpl,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    drop_fante=drop_fante,
                    limit=args.limit,
                )
                candidates.extend(c)
                prep_stats["sources"]["bibletts_asante"] = st
            elif src == "new_twi_tts":
                c, st = ingest_new_twi_tts_top_speakers(
                    wav_cache / "new_twi_tts",
                    excl=excl,
                    manifest_path=args.new_twi_manifest,
                    top_speakers=args.top_speakers,
                    max_hours=args.max_new_twi_hours,
                    min_speaker_hours=args.min_speaker_hours,
                    min_speaker_seconds=args.min_speaker_seconds,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    drop_fante=drop_fante,
                    speaker_whitelist=spk_wl,
                    limit=args.limit,
                )
                candidates.extend(c)
                prep_stats["sources"]["new_twi_tts"] = st
            elif src == "manifest":
                if not args.manifest_jsonl or not args.manifest_jsonl.exists():
                    raise FileNotFoundError(f"--manifest-jsonl required for source 'manifest': {args.manifest_jsonl}")
                c, st = ingest_manifest_jsonl(
                    args.manifest_jsonl,
                    source_name="manifest",
                    excl=excl,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    drop_fante=drop_fante,
                    limit=args.limit,
                    audio_cache_dir=wav_cache / "manifest",
                )
                candidates.extend(c)
                prep_stats["sources"]["manifest"] = st

        write_json_atomic(args.out / "prep_stats.json", prep_stats)

    if args.calibrate:
        amos_items = load_amos_calibration_items(args.amos_calibration_json)
        wikt_utts = [
            {"untoned_text": c.untoned_text, "audio_path": c.audio_path}
            for c in candidates[:500]
        ]
        cal_summary = extractor.calibrate(
            wiktionary_utterances=wikt_utts,
            amos_items=amos_items,
            amos_weight=args.amos_weight,
        )
        bundle_path = extractor.save_calibration(args.out / "calibration_bundle")
        cal_summary["bundle_path"] = str(bundle_path)
        write_json_atomic(args.out / "calibration_summary.json", cal_summary)
        print(f"[calibrate] {json.dumps(cal_summary, ensure_ascii=False)}", flush=True)

    exit_code = 0
    if args.eval_calibration:
        eval_path = args.eval_calibration_json or args.amos_calibration_json
        eval_items = load_amos_calibration_items(eval_path)
        report = evaluate_calibration_kill_gate(
            extractor,
            eval_items,
            target_accuracy=args.target_accuracy,
            out_dir=args.out,
        )
        print(
            f"[kill-gate 2.1] {report['status']} | accuracy={report['ensemble']['accuracy']*100:.2f}% "
            f"(target>={report['target_accuracy']*100:.1f}%, n={report['ensemble']['n_syllables']}, "
            f"illegal_downsteps={report['illegal_downstep_count']})",
            flush=True,
        )
        if args.strict_gate and not report["kill_gate_passed"]:
            exit_code = 2

    if args.extract:
        state = run_extraction_pipeline(
            candidates,
            extractor,
            args.out,
            val_ratio=args.val_ratio,
            seed=args.seed,
            min_confidence=args.min_confidence,
            tone_style=args.tone_style,
            language_id=args.language_id,
            resume=not bool(args.no_resume),
            drive_backup_dir=args.drive_backup_dir,
            backup_every_min=args.backup_every_min,
            cu_cap=args.cu_cap,
            cu_rate=args.cu_rate,
            prior_cu=args.prior_cu,
            cu_reserve=args.cu_reserve,
            excl=excl,
            drop_fante=drop_fante,
        )
        print(
            f"[extract] total={state['total_records']} (new={state['new_written']}, "
            f"skipped_resume={state['skipped_resume']}, mean_conf={state['mean_utterance_confidence']}) "
            f"-> {state['output_jsonl']}",
            flush=True,
        )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
