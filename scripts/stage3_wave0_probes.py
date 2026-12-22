#!/usr/bin/env python3
"""Stage 3 Wave 0 Colab L4 Probe Suite (Wave 0A 6-Model SOTA Probes + Wave 0B VoxCPM Sweep).

Unified, resume-safe, fail-isolated L4 probe runner (~3-4 CU total at 2.73 CU/h; hard cap 5.0 CU)
covering BOTH:

  1. **Wave 0B — VoxCPM Inference & 14-Ref Optimization Sweep (~1 CU L4):**
     Single-load `optimize=True` in-place LoRA hot-swapping (`stage3_bakeoff.py synth-worker-batch`)
     across Round 3 `step_0000750` LoRA (`model_best/`) AND zero-shot `ghananlpcommunity/ghana-tts-72k`:
       - Stage 1: 14 curated refs (9 WAXAL speakers 1-4 + 3 human-verified Kumawood Asante prompts +
         1 TechOlise speaker17 anchor + 1 native_asante control), all active-RMS normalized to -20 dBFS,
         screened on `SCREEN_10_KS` (10 pure-Asante clips; zero Fante clips).
       - Stage 2: Hyperparameter & prompt-format ablations on Top-2 Stage 1 refs:
         `cfg_value in [1.4, 2.0, 2.4, 3.0]`, `inference_timesteps in [10, 20, 26]`,
         `use_lang_tag in [True, False]`, prompt loudness `raw` vs `-16.0 dBFS` vs `-24.0 dBFS`,
         `bible` ref with trailing `"."` vs without, and prompt-free (`ref_name="none"`) control
         on both `r3_s750` and zero-shot `ghana-tts-72k`.
       - Stage 3: Auto-promote Top-2 Wave 0B winners to the locked 30 WAXAL sentences + Griot ASR +
         `stage3_eval_gate.py` + optional `stage3_eval_v2.py` + ear-test WAV export.

  2. **Wave 0A — 6 Untested Ghanaian SOTA Zero-Shot Probes (~2-3 CU L4):**
     Every Hugging Face snapshot download enforces `ignore_patterns=["*optimizer*", "*scheduler*",
     "*random_states*"]` to avoid 18+ GB optimizer downloads. Screens on `SCREEN_10_KS` by default
     (with automatic promotion of top scorers to locked 30) OR full locked 30 (`--full-30`):
       - `voxcpm2_ghana`:         `ghananlpcommunity/VoxCPM2-Ghana` (2B VoxCPM2, 48 kHz, `ghana-g2p` IPA)
       - `omnivoice_ghana`:       `ghananlpcommunity/omnivoice-ghana` (`checkpoint-45000`, `twi-asante`)
       - `audiodit_twi_prompted`: `ghanaopenai/twi-multispeaker-audiodit` (1.42B AudioDiT, -23 dBFS ref)
       - `hypa_orpheus_ext`:      `hypaai/Hypa-Orpheus-3b-TTS-VC-ext` (Apache-2.0 3B + SNAC 24 kHz, m2 VC)
       - `ghana_voice_asante`:    `ghanaopenai/ghana-voice_asante_twi` (244M Qwen3 + NeuCodec PyTorch)
       - `ghana_fast_voice_base`: `ghanaopenai/ghana-fast-voice-base` (123M ZipVoice, graceful k2 fallback)

Ear-test WAV export covers clean Asante clips `[100, 102, 106, 172, 182, 189]` plus legacy
`[137, 153, 172, 211]` (9 unique clips on full-30 runs; available subset on screen-10 runs).
"""
from __future__ import annotations

import argparse
import gc
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage3_bakeoff as B  # noqa: E402

# ---------------------------------------------------------------------------
# Locked Wave 0 constants & contracts
# ---------------------------------------------------------------------------
DEFAULT_SENTENCES = B.DEFAULT_SENTENCES
DEFAULT_BASELINE_CSV = B.DEFAULT_BASELINE_CSV
DEFAULT_CU_PER_HOUR = 2.73  # Colab L4 measured rate
DEFAULT_CU_CAP = 5.0        # Hard cap (expected ~3-4 CU)
DEFAULT_DRIVE_SUBDIR = "ghana_sts/tts_stage3/wave0_probes"

# 10-clip pure-Asante screening set (strictly excludes all 6 Fante clips)
FANTE_KS: tuple[int, ...] = (11, 27, 96, 137, 138, 159)
SCREEN_10_KS: tuple[int, ...] = (41, 45, 58, 61, 86, 100, 125, 172, 189, 194)

# Ear-test clips: 6 clean Asante + 4 legacy (172 overlaps -> 9 unique clips)
EAR_TEST_CLEAN_ASANTE_KS: tuple[int, ...] = (100, 102, 106, 172, 182, 189)
EAR_TEST_LEGACY_KS: tuple[int, ...] = (137, 153, 172, 211)
EAR_TEST_WAVE0_KS: tuple[int, ...] = tuple(sorted(set(EAR_TEST_CLEAN_ASANTE_KS) | set(EAR_TEST_LEGACY_KS)))

# Mandatory HF download exclusions (never pull 18+ GB optimizer/scheduler/RNG states)
HF_IGNORE_PATTERNS: tuple[str, ...] = (
    "*optimizer*",
    "*scheduler*",
    "*random_states*",
)

# Wave 0A Hugging Face model IDs & defaults
VOXCPM2_GHANA_REPO = "ghananlpcommunity/VoxCPM2-Ghana"
OMNIVOICE_GHANA_REPO = "ghananlpcommunity/omnivoice-ghana"
OMNIVOICE_GHANA_SUBFOLDER = "checkpoint-45000"
OMNIVOICE_GHANA_LANG = "twi-asante"
AUDIODIT_TWI_REPO = "ghanaopenai/twi-multispeaker-audiodit"
HYPA_ORPHEUS_EXT_REPO = "hypaai/Hypa-Orpheus-3b-TTS-VC-ext"
GHANA_VOICE_ASANTE_REPO = "ghanaopenai/ghana-voice_asante_twi"
GHANA_FAST_VOICE_BASE_REPO = "ghanaopenai/ghana-fast-voice-base"

WAVE0A_ADAPTER_NAMES: tuple[str, ...] = (
    "voxcpm2_ghana",
    "omnivoice_ghana",
    "audiodit_twi_prompted",
    "hypa_orpheus_ext",
    "ghana_voice_asante",
    "ghana_fast_voice_base",
)

# Wave 0B reference sources & exact target IDs (14 total Stage-1 refs)
WAXAL_WAVE0B_REF_SPECS: tuple[dict[str, str], ...] = (
    {"ref_id": "waxal_s4_twi_898", "waxal_id": "twi_898", "speaker": "spk4", "role": "waxal_s4_anchor"},
    {"ref_id": "waxal_s4_twi_1028", "waxal_id": "twi_1028", "speaker": "spk4", "role": "waxal_s4_alt1"},
    {"ref_id": "waxal_s4_twi_968", "waxal_id": "twi_968", "speaker": "spk4", "role": "waxal_s4_alt2"},
    {"ref_id": "waxal_s2_twi_308", "waxal_id": "twi_308", "speaker": "spk2", "role": "waxal_s2_alt1"},
    {"ref_id": "waxal_s2_twi_436", "waxal_id": "twi_436", "speaker": "spk2", "role": "waxal_s2_alt2"},
    {"ref_id": "waxal_s1_twi_128", "waxal_id": "twi_128", "speaker": "spk1", "role": "waxal_s1_alt1"},
    {"ref_id": "waxal_s1_twi_190", "waxal_id": "twi_190", "speaker": "spk1", "role": "waxal_s1_alt2"},
    {"ref_id": "waxal_s3_twi_728", "waxal_id": "twi_728", "speaker": "spk3", "role": "waxal_s3_alt1"},
    {"ref_id": "waxal_s3_twi_776", "waxal_id": "twi_776", "speaker": "spk3", "role": "waxal_s3_alt2"},
)
GHANA_AUDIO_PROMPTS_REPO = "ghanaopenai/ghana-audio-prompts"
GHANA_AUDIO_PROMPTS_PARQUET = "data/train-00000-of-00001.parquet"
KUMAWOOD_TARGET_IDS: tuple[str, ...] = ("0043", "0007", "0016")

SPEAKER17_REPO = "techolise/akan-twi-speaker17-tts-v2"
SPEAKER17_WAV_CANDIDATES: tuple[str, ...] = (
    "speaker_17_dataset/speaker17_golden_anchor.wav",
    "speaker17_golden_anchor.wav",
)
SPEAKER17_ANCHOR_TEXT = "Atoyerɛnkyɛm asi wɔ bea a wɔgu fangoo ɛgu ɛhyɛn mu."

WAVE0B_STAGE1_TARGET_DBFS = -20.0
AUDIODIT_REF_TARGET_DBFS = -23.0
STAGE2_CFG_VALUES: tuple[float, ...] = (1.4, 2.0, 2.4, 3.0)
STAGE2_STEPS_VALUES: tuple[int, ...] = (10, 20, 26)
STAGE2_LOUDNESS_LEVELS: tuple[str | float, ...] = ("raw", -16.0, -24.0)

# Hypa-Orpheus-3b-TTS-VC(-ext) control tokens (verified from hypaai/Hypa-Orpheus-3b-TTS-VC/handler.py)
ORPHEUS_TOKENISER_LEN = 128256
ORPHEUS_START_OF_TEXT = 128000
ORPHEUS_END_OF_TEXT = 128009
ORPHEUS_START_OF_SPEECH = ORPHEUS_TOKENISER_LEN + 1   # 128257
ORPHEUS_END_OF_SPEECH = ORPHEUS_TOKENISER_LEN + 2     # 128258
ORPHEUS_START_OF_HUMAN = ORPHEUS_TOKENISER_LEN + 3    # 128259
ORPHEUS_END_OF_HUMAN = ORPHEUS_TOKENISER_LEN + 4      # 128260
ORPHEUS_START_OF_AI = ORPHEUS_TOKENISER_LEN + 5       # 128261
ORPHEUS_END_OF_AI = ORPHEUS_TOKENISER_LEN + 6         # 128262
ORPHEUS_AUDIO_OFFSET = 128266
ORPHEUS_SNAC_SR = 24000


# ---------------------------------------------------------------------------
# Pure helpers: HF ignore_patterns, sentence slicing, punctuation, prompts
# ---------------------------------------------------------------------------
def build_hf_ignore_patterns(extra_patterns: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Always include `*optimizer*`, `*scheduler*`, and `*random_states*` plus optional extras."""
    out: list[str] = []
    for pat in (*HF_IGNORE_PATTERNS, *extra_patterns):
        p = str(pat).strip()
        if p and p not in out:
            out.append(p)
    return out


def download_hf_snapshot(
    repo_id: str,
    *,
    local_dir: str | Path | None = None,
    allow_patterns: list[str] | tuple[str, ...] | None = None,
    extra_ignore_patterns: list[str] | tuple[str, ...] = (),
    repo_type: str = "model",
    snapshot_download_fn: Callable[..., str] | None = None,
) -> Path:
    """Download a HF repo snapshot while unconditionally enforcing `HF_IGNORE_PATTERNS`."""
    local_cand = Path(repo_id)
    if local_cand.is_dir():
        return local_cand

    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download as _snapshot_download

        snapshot_download_fn = _snapshot_download

    ignore = build_hf_ignore_patterns(extra_ignore_patterns)
    kw: dict[str, Any] = {
        "ignore_patterns": ignore,
    }
    if repo_type != "model":
        kw["repo_type"] = repo_type
    if local_dir is not None:
        kw["local_dir"] = str(local_dir)
    if allow_patterns is not None:
        kw["allow_patterns"] = list(allow_patterns)
    return Path(snapshot_download_fn(str(repo_id), **kw))


def filter_sentences_by_ks(
    sentences: list[dict[str, Any]],
    ks: tuple[int, ...] | list[int] = SCREEN_10_KS,
) -> list[dict[str, Any]]:
    """Return subset of eval sentences matching `ks` (preserving requested `ks` order)."""
    by_k = {int(s["k"]): dict(s) for s in sentences}
    missing = [int(k) for k in ks if int(k) not in by_k]
    if missing:
        raise ValueError(f"Requested clip k values not found in sentences: {missing}")
    return [by_k[int(k)] for k in ks]


def ensure_trailing_punctuation(text: str, default_punct: str = ".") -> str:
    """Clean whitespace and guarantee terminal sentence punctuation (`.`, `?`, `!`, `…`)."""
    cleaned = B._clean_text(text)
    if not cleaned:
        return ""
    if cleaned[-1] in ".?!…":
        return cleaned
    cleaned = cleaned.rstrip(",;: ")
    return f"{cleaned}{default_punct}" if cleaned else ""


def format_bible_ref_text(raw_text: str, *, with_period: bool) -> str:
    """Format the locked `bible` reference transcript with or without trailing period."""
    cleaned = B._clean_text(raw_text)
    if not cleaned:
        raise ValueError("bible ref text is empty")
    no_period = cleaned.rstrip(". ").strip()
    if with_period:
        return f"{no_period}."
    return no_period


def format_voxcpm_wave0b_prompt(
    target_text: str,
    *,
    lang_tag: str = B.VOXCPM_LANG_TAG,
    use_lang_tag: bool = True,
    ref_name: str = "none",
    ref_wav: str | None = None,
    ref_text: str | None = None,
) -> tuple[str, str | None, str | None]:
    """Wrapper over `stage3_bakeoff._format_voxcpm_prompt_and_target` for Wave 0B ablations."""
    return B._format_voxcpm_prompt_and_target(
        target_text=target_text,
        lang_tag=lang_tag,
        use_lang_tag=use_lang_tag,
        ref_name=ref_name,
        ref_wav=ref_wav,
        ref_text=ref_text,
    )


# ---------------------------------------------------------------------------
# Active-RMS loudness normalization (-16 / -20 / -23 / -24 dBFS, peak-safe)
# ---------------------------------------------------------------------------
def _resample_float32(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if int(orig_sr) == int(target_sr) or len(y) == 0:
        return np.ascontiguousarray(y, dtype=np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(int(orig_sr), int(target_sr))
    out = resample_poly(y, int(target_sr) // g, int(orig_sr) // g)
    return np.ascontiguousarray(out, dtype=np.float32)


def measure_active_rms_dbfs(
    wav: np.ndarray,
    sr: int = 16000,
    active_threshold_dbfs: float = -50.0,
) -> float:
    """Measure active speech RMS in dBFS over 10 ms frames >= `active_threshold_dbfs`."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.reshape(-1)
    if len(y) == 0:
        return float("-inf")

    frame_len = min(max(1, int(round(float(sr) * 0.01))), len(y))
    n_frames = len(y) // frame_len
    if n_frames > 0:
        frames = y[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms)
        active = frame_db >= float(active_threshold_dbfs)
        if np.any(active):
            active_rms = float(np.sqrt(np.mean(frames[active] ** 2)))
        else:
            active_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    else:
        active_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))

    if active_rms <= 1e-12:
        return float("-inf")
    return float(20.0 * math.log10(active_rms))


def normalize_active_rms(
    wav: np.ndarray,
    sr: int = 16000,
    *,
    target_rms_dbfs: float = -20.0,
    peak_limit_dbfs: float = -1.0,
    active_threshold_dbfs: float = -50.0,
) -> np.ndarray:
    """Normalize active speech RMS (10 ms frames >= -50 dBFS) to `target_rms_dbfs`
    with a distortion-free peak limiter at `peak_limit_dbfs`."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.reshape(-1)
    if len(y) == 0:
        return y.copy()

    cur_db = measure_active_rms_dbfs(y, sr=sr, active_threshold_dbfs=active_threshold_dbfs)
    if not math.isfinite(cur_db):
        return np.ascontiguousarray(y, dtype=np.float32)

    gain = 10.0 ** ((float(target_rms_dbfs) - cur_db) / 20.0)
    peak_limit = 10.0 ** (float(peak_limit_dbfs) / 20.0)

    y_out = y.astype(np.float64) * gain
    peak = float(np.max(np.abs(y_out)))
    if peak > peak_limit and peak > 0.0:
        y_out = y_out * (peak_limit / peak)
    y_out = np.clip(y_out, -peak_limit, peak_limit)
    return np.ascontiguousarray(y_out, dtype=np.float32)


def write_loudness_matched_wav(
    src_wav: Path,
    dst_wav: Path,
    *,
    target_rms_dbfs: float | None = -20.0,
    target_sr: int | None = None,
    peak_limit_dbfs: float = -1.0,
    max_duration_secs: float | None = None,
) -> dict[str, Any]:
    """Read `src_wav`, optionally resample/trim/normalize active RMS, and write atomically."""
    wav, sr = sf.read(str(src_wav), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    sr_i = int(sr)
    if target_sr is not None and int(target_sr) != sr_i:
        wav = _resample_float32(wav, sr_i, int(target_sr))
        sr_i = int(target_sr)
    if max_duration_secs is not None and float(max_duration_secs) > 0:
        max_samples = int(round(float(max_duration_secs) * sr_i))
        if len(wav) > max_samples:
            wav = wav[:max_samples]

    raw_db = measure_active_rms_dbfs(wav, sr=sr_i)
    if target_rms_dbfs is not None:
        wav = normalize_active_rms(
            wav,
            sr=sr_i,
            target_rms_dbfs=float(target_rms_dbfs),
            peak_limit_dbfs=peak_limit_dbfs,
        )
    out_db = measure_active_rms_dbfs(wav, sr=sr_i)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    B.write_wav_atomic(Path(dst_wav), wav, sr_i)
    return {
        "wav": str(dst_wav),
        "sample_rate": sr_i,
        "duration_secs": round(len(wav) / float(sr_i), 3) if sr_i > 0 else 0.0,
        "raw_active_rms_dbfs": round(raw_db, 2) if math.isfinite(raw_db) else None,
        "out_active_rms_dbfs": round(out_db, 2) if math.isfinite(out_db) else None,
        "target_rms_dbfs": float(target_rms_dbfs) if target_rms_dbfs is not None else None,
        "peak": round(peak, 4),
    }


def _decode_parquet_audio(audio: Any) -> tuple[np.ndarray, int]:
    """Decode a HF parquet audio cell (`dict(bytes=...)`, `dict(path=...)`, or raw bytes)."""
    if isinstance(audio, dict):
        if audio.get("bytes"):
            wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
        elif audio.get("path"):
            wav, sr = sf.read(str(audio["path"]), dtype="float32", always_2d=False)
        else:
            raise ValueError(f"Audio dict has neither bytes nor path: {list(audio.keys())}")
    else:
        wav, sr = sf.read(io.BytesIO(bytes(audio)), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


# ---------------------------------------------------------------------------
# Wave 0B 14-Reference Manifest Builder
# ---------------------------------------------------------------------------
def _is_fante_row(row: dict[str, Any]) -> bool:
    """Return True if any language/dialect/source/id metadata indicates Fante."""
    for key in ("language", "lang", "dialect", "source_file", "id", "label"):
        val = str(row.get(key) or "").lower()
        if "fante" in val or re.search(r"(^|[_\-\s/])fat($|[_\-\s/\.])", val):
            return True
    return False


def _is_asante_kumawood_row(row: dict[str, Any]) -> bool:
    """Return True if row is an Asante Twi Kumawood prompt (and NOT Fante)."""
    if _is_fante_row(row):
        return False
    lang = str(row.get("language") or row.get("lang") or "").lower()
    src = str(row.get("source") or row.get("source_file") or "").lower()
    is_asante = ("asante" in lang) or (lang in ("twi", "tw", "twi-asante"))
    is_kuma = ("kumawood" in src) or ("kumawood" in str(row.get("id") or "").lower())
    return is_asante and is_kuma


def _row_matches_target_id(row: dict[str, Any], row_idx: int, target_id: str) -> bool:
    tid = str(target_id).strip()
    tid_int = int(tid) if tid.isdigit() else None
    audio = row.get("audio")
    audio_path = str(audio.get("path") or "") if isinstance(audio, dict) else ""
    fields = [
        str(row.get("id") or ""),
        str(row.get("clip_id") or ""),
        str(row.get("prompt_id") or ""),
        str(row.get("source_file") or ""),
        audio_path,
    ]
    for f in fields:
        if not f:
            continue
        if f == tid or f.endswith(f"_{tid}") or f.endswith(f"/{tid}.wav") or f.endswith(f"_{tid}.wav"):
            return True
        if re.search(rf"(^|[^0-9]){re.escape(tid)}([^0-9]|$)", f):
            return True
    if tid_int is not None and row_idx == tid_int:
        return True
    return False


def select_kumawood_human_asante_rows(
    rows: list[dict[str, Any]],
    *,
    target_ids: tuple[str, ...] = KUMAWOOD_TARGET_IDS,
    limit: int = 3,
) -> list[tuple[str, dict[str, Any]]]:
    """Select verified human-transcribed Asante Kumawood rows from `ghana-audio-prompts`.

    Strictly requires `transcription_source == "human"` (case-insensitive) and excludes all
    Fante rows. Matches `target_ids` (`0043`, `0007`, `0016`) first, falling back to the
    first remaining verified human Asante Kumawood rows (or human non-Fante Asante Twi rows)
    when dataset schema indices differ.
    """
    verified_kuma: list[tuple[int, dict[str, Any]]] = []
    verified_asante_any: list[tuple[int, dict[str, Any]]] = []

    for idx, row in enumerate(rows):
        if _is_fante_row(row):
            continue
        tsrc = str(row.get("transcription_source") or "").strip().lower()
        if tsrc != "human":
            continue
        txt = B._clean_text(str(row.get("transcription") or row.get("text") or ""))
        if not txt:
            continue
        if _is_asante_kumawood_row(row):
            verified_kuma.append((idx, row))
        else:
            lang = str(row.get("language") or row.get("lang") or "").lower()
            if "asante" in lang or lang in ("twi", "tw", "twi-asante"):
                verified_asante_any.append((idx, row))

    pool = verified_kuma if verified_kuma else verified_asante_any
    selected: list[tuple[str, dict[str, Any]]] = []
    used_indices: set[int] = set()

    for tid in target_ids:
        if len(selected) >= limit:
            break
        for idx, row in pool:
            if idx in used_indices:
                continue
            if _row_matches_target_id(row, idx, tid):
                selected.append((f"kumawood_{tid}", row))
                used_indices.add(idx)
                break

    # Fallback to first verified human Asante Kumawood rows if some target IDs didn't match
    fallback_seq = 1
    for idx, row in pool:
        if len(selected) >= limit:
            break
        if idx in used_indices:
            continue
        raw_id = str(row.get("id") or f"{idx:04d}")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", raw_id).strip("_") or f"fb{fallback_seq}"
        selected.append((f"kumawood_{slug}", row))
        used_indices.add(idx)
        fallback_seq += 1

    return selected


def _clean_waxal_ref_text(raw_text: str) -> str:
    try:
        import waxal_twi_clean as WTC

        cleaned = WTC.clean_waxal_text(raw_text, keep_newlines=False)
    except Exception:
        cleaned = B._clean_text(raw_text)
    return ensure_trailing_punctuation(cleaned)


def _download_ghana_audio_prompts_parquet() -> Path:
    """Download `ghanaopenai/ghana-audio-prompts` parquet via HF Hub (no full dataset cache needed)."""
    from huggingface_hub import HfApi, hf_hub_download

    try:
        return Path(
            hf_hub_download(
                GHANA_AUDIO_PROMPTS_REPO,
                GHANA_AUDIO_PROMPTS_PARQUET,
                repo_type="dataset",
            )
        )
    except Exception:
        api = HfApi()
        files = api.list_repo_files(GHANA_AUDIO_PROMPTS_REPO, repo_type="dataset")
        pqs = [f for f in files if f.endswith(".parquet")]
        if not pqs:
            raise FileNotFoundError(f"No parquet files found in dataset {GHANA_AUDIO_PROMPTS_REPO}")
        return Path(hf_hub_download(GHANA_AUDIO_PROMPTS_REPO, pqs[0], repo_type="dataset"))


def _download_speaker17_anchor_wav(out_dir: Path) -> Path:
    """Download only `speaker17_golden_anchor.wav` from `techolise/akan-twi-speaker17-tts-v2`."""
    from huggingface_hub import hf_hub_download

    last_err: Exception | None = None
    for remote_path in SPEAKER17_WAV_CANDIDATES:
        try:
            dl = Path(hf_hub_download(SPEAKER17_REPO, remote_path, repo_type="model"))
            return B.copy_file_atomic(dl, out_dir / "speaker17_golden_anchor.raw.wav")
        except Exception as exc:
            last_err = exc
    raise FileNotFoundError(
        f"Could not download speaker17_golden_anchor.wav from {SPEAKER17_REPO}: {last_err!r}"
    )


def build_wave0b_ref_manifest(
    out_dir: Path,
    *,
    target_rms_dbfs: float = WAVE0B_STAGE1_TARGET_DBFS,
    waxal_twi_parquet: Path | None = None,
    prompts_parquet: Path | None = None,
    speaker17_wav: Path | None = None,
    native_asante_wav: Path | None = None,
    native_asante_txt: Path | None = None,
    bible_wav: Path | None = None,
    bible_txt: Path | None = None,
    waxal_s4_wav: Path | None = None,
    waxal_s4_txt: Path | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Fetch, validate, loudness-match (`-20 dBFS`), and cache all 14 Wave 0B Stage-1 refs
    (+ optional `bible` extra ref for Stage 2 trailing-period ablation).

    Writes `ref_manifest.json` atomically inside `out_dir`. Every ref caches both its
    `raw_wav` (for Stage 2 loudness ablations) and `norm_wav` (`target_rms_dbfs`).
    """
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    norm_dir = out_dir / f"norm_{abs(int(round(target_rms_dbfs)))}dbfs"
    txt_dir = out_dir / "txt"
    for d in (out_dir, raw_dir, norm_dir, txt_dir):
        d.mkdir(parents=True, exist_ok=True)

    refs: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _register_ref(
        *,
        ref_id: str,
        group: str,
        source: str,
        speaker: str,
        raw_wav_path: Path,
        text: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_path = norm_dir / f"{ref_id}.wav"
        norm_info = write_loudness_matched_wav(
            raw_wav_path,
            norm_path,
            target_rms_dbfs=target_rms_dbfs,
        )
        txt_path = B.write_text_atomic(txt_dir / f"{ref_id}.txt", text + "\n")
        entry = {
            "ref_id": ref_id,
            "group": group,
            "source": source,
            "speaker": speaker,
            "text": text,
            "txt_path": str(txt_path),
            "raw_wav": str(raw_wav_path),
            "norm_wav": str(norm_path),
            "target_rms_dbfs": float(target_rms_dbfs),
            "sample_rate": norm_info["sample_rate"],
            "duration_secs": norm_info["duration_secs"],
            "raw_active_rms_dbfs": norm_info["raw_active_rms_dbfs"],
            "out_active_rms_dbfs": norm_info["out_active_rms_dbfs"],
            **(meta or {}),
        }
        return entry

    # 1. Nine google/WaxalNLP twi_tts test clips across all 4 studio speakers
    waxal_pq = waxal_twi_parquet
    if waxal_pq is None and allow_network:
        try:
            from huggingface_hub import hf_hub_download

            waxal_pq = Path(
                hf_hub_download(B.WAXAL_REPO, B.WAXAL_TWI_TTS_PARQUET, repo_type="dataset")
            )
        except Exception as exc:
            warnings.append(f"waxal_twi_parquet download failed: {exc!r}")

    waxal_by_id: dict[str, dict[str, Any]] = {}
    if waxal_pq is not None and Path(waxal_pq).exists():
        tab = pq.read_table(str(waxal_pq))
        cols = tab.column_names
        text_col = next((c for c in ("text", "transcription", "sentence") if c in cols), None)
        id_col = "id" if "id" in cols else None
        for row in tab.to_pylist():
            rid = str(row.get(id_col) or "") if id_col else ""
            if rid:
                waxal_by_id[rid] = {
                    "row": row,
                    "text": str(row.get(text_col) or "") if text_col else "",
                }

    for spec in WAXAL_WAVE0B_REF_SPECS:
        wid = spec["waxal_id"]
        rid = spec["ref_id"]
        if wid in waxal_by_id:
            row_info = waxal_by_id[wid]
            wav, sr = _decode_parquet_audio(row_info["row"]["audio"])
            raw_p = B.write_wav_atomic(raw_dir / f"{rid}.wav", wav, sr)
            txt = _clean_waxal_ref_text(row_info["text"])
            refs.append(
                _register_ref(
                    ref_id=rid,
                    group="waxal_studio",
                    source=f"{B.WAXAL_REPO}:{B.WAXAL_TWI_TTS_PARQUET}#{wid}",
                    speaker=str(row_info["row"].get("speaker_id") or spec["speaker"]),
                    raw_wav_path=raw_p,
                    text=txt,
                    meta={"waxal_id": wid, "role": spec["role"]},
                )
            )
        elif wid == "twi_898" and waxal_s4_wav and waxal_s4_txt and Path(waxal_s4_wav).exists():
            raw_p = B.copy_file_atomic(Path(waxal_s4_wav), raw_dir / f"{rid}.wav")
            txt = ensure_trailing_punctuation(Path(waxal_s4_txt).read_text(encoding="utf-8"))
            refs.append(
                _register_ref(
                    ref_id=rid,
                    group="waxal_studio",
                    source=f"staged_waxal_s4:{waxal_s4_wav}",
                    speaker="spk4",
                    raw_wav_path=raw_p,
                    text=txt,
                    meta={"waxal_id": wid, "role": spec["role"]},
                )
            )
        else:
            warnings.append(f"Missing WAXAL twi_tts ref {wid} ({rid})")

    # 2. Three human-verified Kumawood Asante prompts from ghanaopenai/ghana-audio-prompts
    kuma_pq = prompts_parquet
    if kuma_pq is None and allow_network:
        try:
            kuma_pq = _download_ghana_audio_prompts_parquet()
        except Exception as exc:
            warnings.append(f"ghana-audio-prompts download failed: {exc!r}")

    if kuma_pq is not None and Path(kuma_pq).exists():
        ptab = pq.read_table(str(kuma_pq))
        prows = ptab.to_pylist()
        picked = select_kumawood_human_asante_rows(prows, target_ids=KUMAWOOD_TARGET_IDS, limit=3)
        for ref_id, row in picked:
            try:
                wav, sr = _decode_parquet_audio(row["audio"])
                raw_p = B.write_wav_atomic(raw_dir / f"{ref_id}.wav", wav, sr)
                raw_txt = str(row.get("transcription") or row.get("text") or "")
                txt = ensure_trailing_punctuation(raw_txt)
                refs.append(
                    _register_ref(
                        ref_id=ref_id,
                        group="kumawood_human_asante",
                        source=f"{GHANA_AUDIO_PROMPTS_REPO}:{row.get('source_file') or ref_id}",
                        speaker=str(row.get("label") or "kumawood_asante"),
                        raw_wav_path=raw_p,
                        text=txt,
                        meta={
                            "transcription_source": str(row.get("transcription_source") or ""),
                            "language": str(row.get("language") or ""),
                            "prompt_source_dataset": str(row.get("source") or ""),
                        },
                    )
                )
            except Exception as exc:
                warnings.append(f"Failed decoding Kumawood ref {ref_id}: {exc!r}")
        if len(picked) < 3:
            warnings.append(f"Only {len(picked)} verified human Asante Kumawood prompts found (expected 3)")
    else:
        warnings.append("ghana-audio-prompts parquet unavailable; skipping 3 Kumawood refs")

    # 3. External anchor: techolise/akan-twi-speaker17-tts-v2
    spk17_src = Path(speaker17_wav) if speaker17_wav else None
    if (spk17_src is None or not spk17_src.exists()) and allow_network:
        try:
            spk17_src = _download_speaker17_anchor_wav(raw_dir)
        except Exception as exc:
            warnings.append(f"speaker17 anchor download failed: {exc!r}")
            spk17_src = None
    if spk17_src is not None and spk17_src.exists():
        raw_p = B.copy_file_atomic(spk17_src, raw_dir / "speaker17_anchor.wav")
        refs.append(
            _register_ref(
                ref_id="speaker17_anchor",
                group="external_anchor",
                source=f"{SPEAKER17_REPO}:speaker17_golden_anchor.wav",
                speaker="speaker17",
                raw_wav_path=raw_p,
                text=ensure_trailing_punctuation(SPEAKER17_ANCHOR_TEXT),
            )
        )
    else:
        warnings.append("speaker17_golden_anchor.wav unavailable")

    # 4. Baseline control: native_asante (normalized to -20 dBFS for Stage 1; raw retained for Stage 2)
    nat_wav = Path(native_asante_wav) if native_asante_wav else None
    nat_txt = Path(native_asante_txt) if native_asante_txt else None
    if (nat_wav is None or not nat_wav.exists() or nat_txt is None or not nat_txt.exists()) and allow_network:
        try:
            nat_info = B.fetch_voxcpm_native_asante_prompt(raw_dir / "_native_fetch")
            nat_wav = Path(nat_info["wav"])
            nat_txt = Path(nat_info["txt"])
        except Exception as exc:
            warnings.append(f"native_asante fetch failed: {exc!r}")
            nat_wav, nat_txt = None, None
    if nat_wav is not None and nat_wav.exists() and nat_txt is not None and nat_txt.exists():
        raw_p = B.copy_file_atomic(nat_wav, raw_dir / "native_asante.wav")
        txt = ensure_trailing_punctuation(nat_txt.read_text(encoding="utf-8"))
        refs.append(
            _register_ref(
                ref_id="native_asante",
                group="baseline_control",
                source=f"{B.VOXCPM_SPACE_ID}:prompts/real/twi-asante_0.wav",
                speaker="ghana_speech_2094",
                raw_wav_path=raw_p,
                text=txt,
            )
        )
    else:
        warnings.append("native_asante ref unavailable")

    # 5. Extra ref: locked bible ref (for Stage 2 trailing-period ablation)
    extra_refs: dict[str, dict[str, Any]] = {}
    if bible_wav and bible_txt and Path(bible_wav).exists() and Path(bible_txt).exists():
        b_raw_p = B.copy_file_atomic(Path(bible_wav), raw_dir / "bible.wav")
        b_raw_text = B._clean_text(Path(bible_txt).read_text(encoding="utf-8"))
        b_entry = _register_ref(
            ref_id="bible",
            group="extra_ablation",
            source=f"locked_bible:{bible_wav}",
            speaker="bible_ref",
            raw_wav_path=b_raw_p,
            text=b_raw_text,
            meta={
                "raw_text": b_raw_text,
                "text_no_period": format_bible_ref_text(b_raw_text, with_period=False),
                "text_with_period": format_bible_ref_text(b_raw_text, with_period=True),
            },
        )
        extra_refs["bible"] = b_entry

    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir),
        "stage1_target_rms_dbfs": float(target_rms_dbfs),
        "n_refs": len(refs),
        "expected_n_refs": 14,
        "refs": refs,
        "extra_refs": extra_refs,
        "warnings": warnings,
    }
    B.write_json_atomic(out_dir / "ref_manifest.json", manifest)
    return manifest


def get_or_create_loudness_variant(
    ref_entry: dict[str, Any],
    loudness: str | float,
    cache_dir: Path,
) -> tuple[str, str]:
    """Return `(wav_path, loudness_tag)` for a ref at `'raw'` or target dBFS (e.g. `-16.0`, `-24.0`)."""
    if isinstance(loudness, str) and loudness.strip().lower() == "raw":
        return str(ref_entry["raw_wav"]), "raw"
    db = float(loudness)
    if ref_entry.get("target_rms_dbfs") is not None and abs(float(ref_entry["target_rms_dbfs"]) - db) < 1e-6:
        return str(ref_entry["norm_wav"]), f"n{abs(int(round(db)))}db"
    tag = f"n{abs(int(round(db)))}db"
    out_wav = Path(cache_dir) / f"{ref_entry['ref_id']}_{tag}.wav"
    if not out_wav.exists():
        write_loudness_matched_wav(Path(ref_entry["raw_wav"]), out_wav, target_rms_dbfs=db)
    return str(out_wav), tag


# ---------------------------------------------------------------------------
# Wave 0A Text / Codec / Prompt Pure Helpers
# ---------------------------------------------------------------------------
def phonemize_twi_ghana_g2p(
    text: str,
    *,
    lang: str = "Asante Twi",
    g2p_instance: Any = None,
) -> str:
    """Convert Asante Twi orthography to space-separated IPA via `ghana-g2p`."""
    cleaned = B._clean_text(text)
    if not cleaned:
        return ""
    if g2p_instance is None:
        from ghana_g2p import GhanaG2P

        g2p_instance = GhanaG2P(lang)
    if hasattr(g2p_instance, "ipa"):
        return str(g2p_instance.ipa(cleaned, sep=" ")).strip()
    if hasattr(g2p_instance, "convert"):
        try:
            return str(g2p_instance.convert(cleaned, sep=" ")).strip()
        except TypeError:
            return str(g2p_instance.convert(cleaned)).strip()
    raise RuntimeError("GhanaG2P instance exposes neither `.ipa()` nor `.convert()`")


def register_omnivoice_language(
    lang_code: str = OMNIVOICE_GHANA_LANG,
    lang_map_mod: Any = None,
) -> bool:
    """Dynamically register `twi-asante` in `omnivoice.utils.lang_map.LANG_IDS`."""
    if lang_map_mod is None:
        from omnivoice.utils import lang_map as lang_map_mod

    lang_ids = getattr(lang_map_mod, "LANG_IDS", None)
    if lang_ids is None:
        return False
    if isinstance(lang_ids, set):
        lang_ids.add(lang_code)
        return True
    if isinstance(lang_ids, dict):
        lang_ids.setdefault(lang_code, lang_code)
        return True
    if isinstance(lang_ids, list):
        if lang_code not in lang_ids:
            lang_ids.append(lang_code)
        return True
    return False


def convert_twi_africa_g2p_ipa(text: str, *, pipeline_instance: Any = None) -> str:
    """Word-separated IPA via `africa-g2p` (`AfricaPipeline(lang='twi', output='ipa').run(text, sep='')`)."""
    cleaned = B._clean_text(text)
    if not cleaned:
        return ""
    if pipeline_instance is None:
        from africa_g2p import AfricaPipeline

        pipeline_instance = AfricaPipeline(lang="twi", output="ipa")
    return str(pipeline_instance.run(cleaned, sep="")).strip()


def convert_twi_africa_g2p_universal(
    text: str,
    *,
    strict_simple_ascii: bool = False,
    converter_fn: Callable[[str], str] | None = None,
) -> str:
    """Convert Twi text to `africa-g2p` universal spelling (`ɛ->e`, `ɔ->o`)."""
    cleaned = B._clean_text(text)
    if not cleaned:
        return ""
    if converter_fn is not None:
        out = str(converter_fn(cleaned)).strip()
    else:
        out = ""
        try:
            from africa_g2p import convert_lang

            out = str(convert_lang(cleaned, "twi", "universal")).strip()
        except Exception:
            try:
                from africa_g2p import GraphemeConverter

                out = str(GraphemeConverter("twi", "universal").convert(cleaned)).strip()
            except Exception:
                from africa_g2p import AfricaPipeline

                out = str(AfricaPipeline(lang="twi", output="universal").run(cleaned)).strip()

    if strict_simple_ascii:
        out = out.lower()
        out = out.replace("ɛ", "e").replace("ɔ", "o")
        out = re.sub(r"[^a-z\s]", " ", out)
        out = " ".join(out.split())
    return out


def split_and_merge_sentences_for_ghana_voice(
    text: str,
    *,
    min_chars: int = 40,
    max_chars: int = 180,
) -> list[str]:
    """Split long text on sentence boundaries and merge short (<40 char) sentences with
    neighbors (matches `ghanaopenai/ghana-voice_asante_twi` documented stability rule)."""
    cleaned = B._clean_text(text)
    if not cleaned:
        return []
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if not raw_sents:
        return [cleaned]

    chunks: list[str] = []
    cur = raw_sents[0]
    for s in raw_sents[1:]:
        if len(cur) < min_chars or (len(cur) + 1 + len(s) <= max_chars):
            cur = f"{cur} {s}"
        else:
            chunks.append(cur)
            cur = s
    if chunks and len(cur) < min_chars:
        chunks[-1] = f"{chunks[-1]} {cur}"
    else:
        chunks.append(cur)
    return chunks


# --- Hypa-Orpheus 3B SNAC & continue-speaking VC helpers ---
def interleave_snac_codes(c0: list[int], c1: list[int], c2: list[int]) -> list[int]:
    """Interleave 3 SNAC codebooks into Orpheus 7-token frames with vocab offset `128266`."""
    n = min(len(c0), len(c1) // 2, len(c2) // 4)
    out: list[int] = []
    for i in range(n):
        out.extend(
            [
                int(c0[i]) + ORPHEUS_AUDIO_OFFSET,
                int(c1[2 * i]) + ORPHEUS_AUDIO_OFFSET + 4096,
                int(c2[4 * i]) + ORPHEUS_AUDIO_OFFSET + 2 * 4096,
                int(c2[4 * i + 1]) + ORPHEUS_AUDIO_OFFSET + 3 * 4096,
                int(c1[2 * i + 1]) + ORPHEUS_AUDIO_OFFSET + 4 * 4096,
                int(c2[4 * i + 2]) + ORPHEUS_AUDIO_OFFSET + 5 * 4096,
                int(c2[4 * i + 3]) + ORPHEUS_AUDIO_OFFSET + 6 * 4096,
            ]
        )
    return out


def dedup_snac_frames(codes: list[int]) -> list[int]:
    """Deduplicate consecutive 7-token SNAC frames by coarse token (Hypa Step-III contract)."""
    if not codes:
        return []
    trimmed = list(codes)[: (len(codes) // 7) * 7]
    if len(trimmed) < 7:
        return trimmed
    result = trimmed[:7]
    for i in range(7, len(trimmed), 7):
        if trimmed[i] != result[-7]:
            result.extend(trimmed[i : i + 7])
    return result


def deinterleave_snac_codes(gen_ids: list[int]) -> tuple[list[int], list[int], list[int], int]:
    """Extract `(l1, l2, l3, resyncs)` codebook lists from generated Orpheus token IDs."""
    frames: list[list[int]] = []
    i, n, resyncs = 0, len(gen_ids), 0
    while i <= n - 7:
        vals: list[int] = []
        ok = True
        for k in range(7):
            lo = ORPHEUS_AUDIO_OFFSET + k * 4096
            t = int(gen_ids[i + k])
            if not (lo <= t < lo + 4096):
                ok = False
                break
            vals.append(t - lo)
        if ok:
            frames.append(vals)
            i += 7
        else:
            i += 1
            resyncs += 1
    l1 = [f[0] for f in frames]
    l2: list[int] = []
    l3: list[int] = []
    for f in frames:
        l2.append(f[1])
        l3.append(f[2])
        l3.append(f[3])
        l2.append(f[4])
        l3.append(f[5])
        l3.append(f[6])
    return l1, l2, l3, resyncs


def build_hypa_orpheus_vc_prompt_ids(
    ref_text_ids: list[int],
    target_text_ids: list[int],
    ref_snac_codes: list[int],
    *,
    method: str = "m2",
) -> list[int]:
    """Build exact Hypa-Orpheus VC prompt token IDs (`m2` continue-speaking default)."""
    deduped = dedup_snac_frames(ref_snac_codes)
    if method == "m1":
        return (
            [ORPHEUS_START_OF_HUMAN, ORPHEUS_START_OF_TEXT]
            + list(ref_text_ids)
            + [ORPHEUS_END_OF_TEXT, ORPHEUS_END_OF_HUMAN]
            + [ORPHEUS_START_OF_AI, ORPHEUS_START_OF_SPEECH]
            + deduped
            + [ORPHEUS_END_OF_SPEECH, ORPHEUS_END_OF_AI]
            + [ORPHEUS_START_OF_HUMAN, ORPHEUS_START_OF_TEXT]
            + list(target_text_ids)
            + [ORPHEUS_END_OF_TEXT, ORPHEUS_END_OF_HUMAN]
            + [ORPHEUS_START_OF_AI, ORPHEUS_START_OF_SPEECH]
        )
    # m2 continue-speaking: both texts in one human turn, ref SNAC codes open the AI turn
    return (
        [ORPHEUS_START_OF_HUMAN, ORPHEUS_START_OF_TEXT]
        + list(ref_text_ids)
        + list(target_text_ids)
        + [ORPHEUS_END_OF_TEXT, ORPHEUS_END_OF_HUMAN]
        + [ORPHEUS_START_OF_AI, ORPHEUS_START_OF_SPEECH]
        + deduped
    )


def build_zipvoice_test_list_tsv(
    sentences: list[dict[str, Any]],
    *,
    prompt_wav: Path,
    prompt_text_univ: str,
    text_converter_fn: Callable[[str], str],
    out_tsv: Path,
) -> Path:
    """Write ZipVoice `--test-list` TSV (`{wav_name}\\t{prompt_text}\\t{prompt_wav}\\t{text}`)."""
    lines: list[str] = []
    clean_p = " ".join(prompt_text_univ.split())
    for sent in sentences:
        k = int(sent["k"])
        univ = " ".join(text_converter_fn(str(sent["text"])).split())
        if not univ:
            univ = "a"
        lines.append(f"{k:03d}\t{clean_p}\t{Path(prompt_wav).resolve()}\t{univ}")
    return B.write_text_atomic(Path(out_tsv), "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Wave 0A 6 Model Synthesis Adapters (isolated worker-ready)
# ---------------------------------------------------------------------------
def synthesize_voxcpm2_ghana(
    cond: B.ConditionSpec,
    sentences: list[dict[str, Any]],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Adapter 1: `ghananlpcommunity/VoxCPM2-Ghana` (2B VoxCPM2, 48 kHz, ghana-g2p IPA)."""
    B._patch_torchaudio_soundfile()
    os.environ["TORCHDYNAMO_DISABLE"] = "1"

    from ghana_g2p import GhanaG2P
    from voxcpm import VoxCPM

    params = dict(cond.params)
    lang = str(params.get("g2p_lang", "Asante Twi"))
    cfg_value = float(params.get("cfg_value", 2.0))
    steps = int(params.get("inference_timesteps", 10))
    ref_target_dbfs = params.get("ref_target_dbfs", WAVE0B_STAGE1_TARGET_DBFS)

    ref_wav_to_use: str | None = None
    if cond.ref_wav:
        if not Path(cond.ref_wav).exists():
            raise FileNotFoundError(f"voxcpm2_ghana reference WAV missing: {cond.ref_wav!r}")
        if ref_target_dbfs is not None:
            norm_ref = Path(out_wav_dir).parent / "ref_voxcpm2_norm.wav"
            write_loudness_matched_wav(Path(cond.ref_wav), norm_ref, target_rms_dbfs=float(ref_target_dbfs))
            ref_wav_to_use = str(norm_ref)
        else:
            ref_wav_to_use = str(cond.ref_wav)

    t_load = time.perf_counter()
    model_dir = download_hf_snapshot(
        cond.model_id,
        extra_ignore_patterns=("samples/*",),
    )
    g2p = GhanaG2P(lang)
    init_kw: dict[str, Any] = {
        "voxcpm_model_path": str(model_dir),
        "optimize": False,
        "device": device,
    }
    if B._callable_accepts_param(VoxCPM.__init__, "enable_denoiser"):
        init_kw["enable_denoiser"] = False
    model = VoxCPM(**init_kw)
    sr = int(getattr(getattr(model, "tts_model", model), "sample_rate", 48000) or 48000)
    accepts_seed = B._voxcpm_accepts_seed(model)
    gen_target = getattr(model, "_generate", None) or getattr(model, "generate", None)
    accepts_ref_wav = B._callable_accepts_param(gen_target, "reference_wav_path")
    load_secs = time.perf_counter() - t_load
    print(
        f"[voxcpm2_ghana] loaded {cond.model_id} in {load_secs:.1f}s | sr={sr} "
        f"ref_wav={ref_wav_to_use} accepts_reference_wav_path={accepts_ref_wav}",
        flush=True,
    )

    def _synth_one(sent: dict[str, Any], _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        ipa_text = phonemize_twi_ghana_g2p(str(sent["text"]), lang=lang, g2p_instance=g2p)
        if not ipa_text:
            raise ValueError(f"ghana-g2p produced empty IPA for k={sent['k']}")
        kw: dict[str, Any] = {
            "text": ipa_text,
            "cfg_value": cfg_value,
            "inference_timesteps": steps,
            "normalize": False,  # CRITICAL: must be False for IPA input
        }
        if ref_wav_to_use is not None:
            if accepts_ref_wav:
                kw["reference_wav_path"] = ref_wav_to_use
            else:
                kw["prompt_wav_path"] = ref_wav_to_use
                if cond.ref_text:
                    kw["prompt_text"] = phonemize_twi_ghana_g2p(cond.ref_text, lang=lang, g2p_instance=g2p)
        if accepts_seed:
            kw["seed"] = int(base_seed)
        else:
            B._seed_torch(int(base_seed))
        wav = model.generate(**kw)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), sr

    try:
        return B.run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "voxcpm2_ghana",
                "model_id": cond.model_id,
                "g2p_lang": lang,
                "ref_name": cond.ref_name,
                "ref_wav": ref_wav_to_use,
                "cfg_value": cfg_value,
                "inference_timesteps": steps,
                "normalize": False,
            },
        )
    finally:
        del model
        B._free_cuda()


def synthesize_omnivoice_ghana(
    cond: B.ConditionSpec,
    sentences: list[dict[str, Any]],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Adapter 2: `ghananlpcommunity/omnivoice-ghana` (`checkpoint-45000`, `twi-asante`)."""
    import torch

    B._patch_torchaudio_soundfile()

    params = dict(cond.params)
    subfolder = str(params.get("subfolder", OMNIVOICE_GHANA_SUBFOLDER))
    lang_code = str(params.get("language", OMNIVOICE_GHANA_LANG))
    num_step = int(params.get("steps", 32))
    guidance = float(params.get("guidance", 2.0))
    denoise = bool(params.get("denoise", True))

    if not cond.ref_wav or not Path(cond.ref_wav).exists():
        raise FileNotFoundError(f"omnivoice_ghana reference WAV missing: {cond.ref_wav!r}")
    if not cond.ref_text:
        raise ValueError("omnivoice_ghana requires ref_text (waxal_s4 transcript)")

    # Dynamically register `twi-asante` in omnivoice.utils.lang_map.LANG_IDS before loading/inference
    registered = register_omnivoice_language(lang_code)
    from omnivoice import OmniVoice

    try:
        from omnivoice import OmniVoiceGenerationConfig
    except ImportError:
        OmniVoiceGenerationConfig = None

    t_load = time.perf_counter()
    snap_dir = download_hf_snapshot(
        cond.model_id,
        allow_patterns=[f"{subfolder}/*"] if subfolder else None,
        extra_ignore_patterns=("*train_config*",),
    )
    ckpt_dir = (snap_dir / subfolder) if (subfolder and (snap_dir / subfolder).is_dir()) else snap_dir
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device_map = "cuda:0" if str(device) == "cuda" else str(device)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    load_kw: dict[str, Any] = {"device_map": device_map, "dtype": dtype}
    if B._callable_accepts_param(OmniVoice.from_pretrained, "load_asr"):
        load_kw["load_asr"] = False
    model = OmniVoice.from_pretrained(str(ckpt_dir), **load_kw)
    sr = int(getattr(model, "sampling_rate", 24000) or 24000)
    vc_kw: dict[str, Any] = {"ref_audio": str(cond.ref_wav), "ref_text": str(cond.ref_text)}
    if B._callable_accepts_param(model.create_voice_clone_prompt, "preprocess_prompt"):
        vc_kw["preprocess_prompt"] = True
    voice_clone_prompt = model.create_voice_clone_prompt(**vc_kw)
    load_secs = time.perf_counter() - t_load
    print(
        f"[omnivoice_ghana] loaded {cond.model_id}/{subfolder} in {load_secs:.1f}s | "
        f"sr={sr} lang={lang_code!r} registered={registered} steps={num_step} guidance={guidance}",
        flush=True,
    )

    use_gen_cfg = (
        OmniVoiceGenerationConfig is not None
        and B._callable_accepts_param(model.generate, "generation_config")
    )

    def _synth_one(sent: dict[str, Any], _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        B._seed_torch(int(base_seed))
        kw: dict[str, Any] = {
            "text": B._clean_text(str(sent["text"])),
            "language": lang_code,
            "voice_clone_prompt": voice_clone_prompt,
        }
        if use_gen_cfg:
            kw["generation_config"] = OmniVoiceGenerationConfig(
                num_step=num_step,
                guidance_scale=guidance,
                denoise=denoise,
            )
        else:
            kw["num_step"] = num_step
            kw["guidance_scale"] = guidance
            kw["denoise"] = denoise
        audios = model.generate(**kw)
        wav = audios[0]
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), sr

    try:
        return B.run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "omnivoice_ghana",
                "model_id": cond.model_id,
                "subfolder": subfolder,
                "language": lang_code,
                "lang_registered": registered,
                "steps": num_step,
                "guidance": guidance,
                "ref_name": cond.ref_name,
                "ref_wav": cond.ref_wav,
            },
        )
    finally:
        del model
        B._free_cuda()


def synthesize_audiodit_twi_prompted(
    cond: B.ConditionSpec,
    sentences: list[dict[str, Any]],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Adapter 3: `ghanaopenai/twi-multispeaker-audiodit` (1.42B LongCat-AudioDiT-1B, -23 dBFS ref)."""
    import torch

    B._patch_torchaudio_soundfile()

    params = dict(cond.params)
    ref_target_dbfs = float(params.get("ref_target_dbfs", AUDIODIT_REF_TARGET_DBFS))
    steps = int(params.get("steps", 16))
    cfg_strength = float(params.get("cfg_strength", 4.0))
    guidance_method = str(params.get("guidance_method", "apg"))
    language = str(params.get("language", "Asante_Twi_twi"))

    if not cond.ref_wav or not Path(cond.ref_wav).exists():
        raise FileNotFoundError(f"audiodit_twi_prompted reference WAV missing: {cond.ref_wav!r}")
    if not cond.ref_text:
        raise ValueError("audiodit_twi_prompted requires ref_text (waxal_s4 transcript)")

    # Normalize waxal_s4 ref to -23 dBFS at 24 kHz (capped <= 7.0 s matching GhanaTTS)
    norm_ref_path = Path(out_wav_dir).parent / "ref_audiodit_n23db_24k.wav"
    norm_info = write_loudness_matched_wav(
        Path(cond.ref_wav),
        norm_ref_path,
        target_rms_dbfs=ref_target_dbfs,
        target_sr=24000,
        max_duration_secs=7.0,
    )
    ref_np, ref_sr = sf.read(str(norm_ref_path), dtype="float32", always_2d=False)
    ref_tensor = torch.from_numpy(np.asarray(ref_np, dtype=np.float32).reshape(1, 1, -1))

    t_load = time.perf_counter()
    model_dir = download_hf_snapshot(
        cond.model_id,
        extra_ignore_patterns=("lora/*",),
    )

    from ghana_audiodit import GhanaTTS
    import ghana_audiodit.tts as ga_tts

    # Defensive patch: upstream ghana_audiodit/tts.py references `normalize_loudness` and `os`
    # inside custom_prompt_audio branch without importing them at module top-level.
    if not hasattr(ga_tts, "os"):
        ga_tts.os = os  # type: ignore[attr-defined]
    if not hasattr(ga_tts, "normalize_loudness"):
        ga_tts.normalize_loudness = lambda y: normalize_active_rms(  # type: ignore[attr-defined]
            np.asarray(y, dtype=np.float32),
            sr=24000,
            target_rms_dbfs=ref_target_dbfs,
        )

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dtype_str = "bfloat16" if use_cuda else "float32"
    tts = GhanaTTS.from_pretrained(str(model_dir), device=device, dtype=dtype_str)
    sr = int(getattr(tts, "sample_rate", 24000) or 24000)
    load_secs = time.perf_counter() - t_load
    print(
        f"[audiodit_twi_prompted] loaded {cond.model_id} in {load_secs:.1f}s | "
        f"sr={sr} dtype={dtype_str} ref_db={norm_info['out_active_rms_dbfs']} steps={steps} cfg={cfg_strength}",
        flush=True,
    )

    # Pre-convert prompt text to africa-g2p universal if GhanaTTS doesn't handle it internally
    ref_text_clean = B._clean_text(str(cond.ref_text))

    def _synth_one(sent: dict[str, Any], _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        B._seed_torch(int(base_seed))
        res = tts.synthesize(
            B._clean_text(str(sent["text"])),
            language=language,
            custom_prompt_audio=ref_tensor,
            custom_prompt_text=ref_text_clean,
            seed=int(base_seed),
            steps=steps,
            cfg_strength=cfg_strength,
            guidance_method=guidance_method,
        )
        return np.asarray(res.audio, dtype=np.float32).reshape(-1), int(res.sample_rate)

    try:
        return B.run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "audiodit_twi_prompted",
                "model_id": cond.model_id,
                "language": language,
                "steps": steps,
                "cfg_strength": cfg_strength,
                "guidance_method": guidance_method,
                "ref_name": cond.ref_name,
                "ref_wav": str(norm_ref_path),
                "ref_target_dbfs": ref_target_dbfs,
                "ref_actual_dbfs": norm_info["out_active_rms_dbfs"],
            },
        )
    finally:
        del tts
        B._free_cuda()


def synthesize_hypa_orpheus_ext(
    cond: B.ConditionSpec,
    sentences: list[dict[str, Any]],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Adapter 4: `hypaai/Hypa-Orpheus-3b-TTS-VC-ext` (Apache-2.0, 3B Llama-3.2 + SNAC 24 kHz).

    Uses continue-speaking (`m2`) VC prompt format matching `hypaai/Hypa-Orpheus-3b-TTS-VC/handler.py`.
    Supports both bf16 (default on L4 24GB) and 4-bit (`load_in_4bit=True` or OOM fallback).
    """
    import torch
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    params = dict(cond.params)
    vc_method = str(params.get("method", "m2"))
    temperature = float(params.get("temperature", 0.6))
    top_p = float(params.get("top_p", 0.95))
    repetition_penalty = float(params.get("repetition_penalty", 1.1))
    max_new_tokens = int(params.get("max_new_tokens", 1800))
    load_in_4bit_req = bool(params.get("load_in_4bit", False))

    if not cond.ref_wav or not Path(cond.ref_wav).exists():
        raise FileNotFoundError(f"hypa_orpheus_ext reference WAV missing: {cond.ref_wav!r}")
    if not cond.ref_text:
        raise ValueError("hypa_orpheus_ext requires ref_text for continue-speaking VC prompt")

    t_load = time.perf_counter()
    model_dir = download_hf_snapshot(cond.model_id)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(dev).eval()

    def _load_lm(use_4bit: bool):
        if use_4bit and use_cuda:
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            return AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                quantization_config=qcfg,
                device_map="auto",
            ).eval()
        dtype = torch.bfloat16 if use_cuda else torch.float32
        return AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
            device_map="auto" if use_cuda else None,
        ).eval()

    used_4bit = load_in_4bit_req
    try:
        model = _load_lm(load_in_4bit_req)
    except RuntimeError as exc:
        if not load_in_4bit_req and "out of memory" in str(exc).lower():
            print("[hypa_orpheus_ext] bf16 OOM on load; retrying in 4-bit NF4...", flush=True)
            B._free_cuda()
            model = _load_lm(True)
            used_4bit = True
        else:
            raise

    # Encode reference WAV to SNAC 24 kHz codes once
    ref_wav_np, ref_sr = sf.read(str(cond.ref_wav), dtype="float32", always_2d=False)
    if ref_wav_np.ndim > 1:
        ref_wav_np = ref_wav_np.mean(axis=1).astype(np.float32)
    if int(ref_sr) != ORPHEUS_SNAC_SR:
        ref_wav_np = _resample_float32(ref_wav_np, int(ref_sr), ORPHEUS_SNAC_SR)
    with torch.inference_mode():
        ref_t = torch.from_numpy(ref_wav_np).to(dev)[None, None]
        raw_codes = snac_model.encode(ref_t)
        c0 = raw_codes[0][0].tolist()
        c1 = raw_codes[1][0].tolist()
        c2 = raw_codes[2][0].tolist()
    ref_snac_codes = dedup_snac_frames(interleave_snac_codes(c0, c1, c2))
    if not ref_snac_codes:
        raise RuntimeError("SNAC produced zero reference codes for hypa_orpheus_ext")

    ref_text_clean = ensure_trailing_punctuation(str(cond.ref_text))
    ref_text_ids = tokenizer.encode(ref_text_clean + " ", add_special_tokens=False)
    load_secs = time.perf_counter() - t_load
    print(
        f"[hypa_orpheus_ext] loaded {cond.model_id} in {load_secs:.1f}s | "
        f"4bit={used_4bit} method={vc_method} ref_codes={len(ref_snac_codes)}",
        flush=True,
    )

    lm_device = next(model.parameters()).device

    def _synth_one(sent: dict[str, Any], _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        B._seed_torch(int(base_seed))
        target_ids = tokenizer.encode(B._clean_text(str(sent["text"])), add_special_tokens=False)
        prompt_ids = build_hypa_orpheus_vc_prompt_ids(
            ref_text_ids,
            target_ids,
            ref_snac_codes,
            method=vc_method,
        )
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=lm_device)
        attn = torch.ones_like(inp)
        with torch.inference_mode():
            out = model.generate(
                input_ids=inp,
                attention_mask=attn,
                eos_token_id=[ORPHEUS_END_OF_SPEECH, ORPHEUS_END_OF_AI],
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            gen_ids = out[0, len(prompt_ids) :].tolist()
            l1, l2, l3, _ = deinterleave_snac_codes(gen_ids)
            if not l1:
                raise RuntimeError(f"hypa_orpheus_ext produced no valid SNAC frames for k={sent['k']}")
            tensors = [
                torch.tensor(l1, dtype=torch.long, device=dev)[None],
                torch.tensor(l2, dtype=torch.long, device=dev)[None],
                torch.tensor(l3, dtype=torch.long, device=dev)[None],
            ]
            wav = snac_model.decode(tensors).squeeze().detach().float().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), ORPHEUS_SNAC_SR

    try:
        return B.run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "hypa_orpheus_ext",
                "model_id": cond.model_id,
                "vc_method": vc_method,
                "load_in_4bit": used_4bit,
                "temperature": temperature,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "ref_name": cond.ref_name,
                "ref_wav": cond.ref_wav,
            },
        )
    finally:
        del model
        del snac_model
        B._free_cuda()


def synthesize_ghana_voice_asante(
    cond: B.ConditionSpec,
    sentences: list[dict[str, Any]],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Adapter 5: `ghanaopenai/ghana-voice_asante_twi` (244M Qwen3 + NeuCodec, PyTorch weights)."""
    import torch
    from africa_g2p import AfricaPipeline
    from neucodec import NeuCodec
    from transformers import AutoModelForCausalLM, AutoTokenizer

    params = dict(cond.params)
    temperature = float(params.get("temperature", 0.7))
    top_p = float(params.get("top_p", 0.8))
    top_k = int(params.get("top_k", 50))
    repetition_penalty = float(params.get("repetition_penalty", 1.05))
    max_new_tokens = int(params.get("max_new_tokens", 1000))

    t_load = time.perf_counter()
    # Explicitly skip GGUF files (PyTorch weights only!) + mandatory optimizer/scheduler/random_states
    model_dir = download_hf_snapshot(
        cond.model_id,
        extra_ignore_patterns=("*.gguf", "samples/*"),
    )
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype).to(dev).eval()
    codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(dev).eval()
    g2p = AfricaPipeline(lang="twi", output="ipa")

    end_id = tok.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
    speech_0_id = tok.convert_tokens_to_ids("<|speech_0|>")
    if speech_0_id is None or int(speech_0_id) < 0:
        speech_0_id = 382
    speech_0_id = int(speech_0_id)
    sr = 24000
    load_secs = time.perf_counter() - t_load
    print(
        f"[ghana_voice_asante] loaded {cond.model_id} in {load_secs:.1f}s | "
        f"sr={sr} speech_0_id={speech_0_id} end_id={end_id}",
        flush=True,
    )

    def _synth_chunk(chunk_text: str, chunk_seed: int) -> np.ndarray:
        B._seed_torch(chunk_seed)
        ipa = convert_twi_africa_g2p_ipa(chunk_text, pipeline_instance=g2p)
        prompt = f"<|TEXT_PROMPT_START|>{ipa}<|TEXT_PROMPT_END|><|SPEECH_GENERATION_START|>"
        ids = tok.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.inference_mode():
            out = model.generate(
                inp,
                eos_token_id=end_id,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
            codes = [
                t - speech_0_id
                for t in out[0, len(ids) :].tolist()
                if speech_0_id <= t < speech_0_id + 65536
            ]
            if not codes:
                raise RuntimeError("ghana_voice_asante generated 0 NeuCodec tokens")
            wav = codec.decode_code(torch.tensor(codes, dtype=torch.long, device=dev)[None, None])
            return wav.squeeze().detach().float().cpu().numpy().reshape(-1)

    def _synth_one(sent: dict[str, Any], _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        chunks = split_and_merge_sentences_for_ghana_voice(str(sent["text"]))
        gap = np.zeros(int(0.18 * sr), dtype=np.float32)
        pieces: list[np.ndarray] = []
        for c_idx, ch in enumerate(chunks):
            pieces.append(_synth_chunk(ch, int(base_seed) + c_idx))
            if c_idx + 1 < len(chunks):
                pieces.append(gap)
        return np.concatenate(pieces).astype(np.float32), sr

    try:
        return B.run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "ghana_voice_asante",
                "model_id": cond.model_id,
                "weights_format": "pytorch_safetensors",
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
                "ref_name": "none",
            },
        )
    finally:
        del model
        del codec
        B._free_cuda()


def synthesize_ghana_fast_voice_base(
    cond: B.ConditionSpec,
    sentences: list[dict[str, Any]],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Adapter 6: `ghanaopenai/ghana-fast-voice-base` (123M ZipVoice flow-matching).

    Uses ZipVoice's `--test-list` single-load CLI with `africa-g2p` universal orthography and
    `waxal_s4` ref. Raises a descriptive error caught by fail-isolation if `k2`/`zipvoice`
    wheels are incompatible with the Colab runtime.
    """
    if not cond.ref_wav or not Path(cond.ref_wav).exists():
        raise FileNotFoundError(f"ghana_fast_voice_base reference WAV missing: {cond.ref_wav!r}")
    if not cond.ref_text:
        raise ValueError("ghana_fast_voice_base requires ref_text (waxal_s4 transcript)")

    # Preflight check so incompatible `k2` wheels fail cleanly and fast
    try:
        import zipvoice  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            f"zipvoice / k2 runtime unavailable on this environment (graceful fail-isolation): {exc!r}"
        ) from exc

    params = dict(cond.params)
    num_step = int(params.get("num_step", 16))
    guidance_scale = float(params.get("guidance_scale", 1.0))

    t_load = time.perf_counter()
    model_dir = download_hf_snapshot(cond.model_id)
    prompt_univ = convert_twi_africa_g2p_universal(str(cond.ref_text), strict_simple_ascii=True)
    if not prompt_univ:
        raise ValueError("africa-g2p universal produced empty prompt text for ZipVoice")

    out_wav_dir = Path(out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    cond_dir = out_wav_dir.parent
    tsv_path = build_zipvoice_test_list_tsv(
        sentences=sentences,
        prompt_wav=Path(cond.ref_wav),
        prompt_text_univ=prompt_univ,
        text_converter_fn=lambda t: convert_twi_africa_g2p_universal(t, strict_simple_ascii=True),
        out_tsv=cond_dir / "zipvoice_test_list.tsv",
    )
    raw_res_dir = cond_dir / "_zipvoice_raw"
    raw_res_dir.mkdir(parents=True, exist_ok=True)
    load_secs = time.perf_counter() - t_load

    cmd = [
        sys.executable,
        "-m",
        "zipvoice.bin.infer_zipvoice",
        "--model-name",
        "zipvoice",
        "--model-dir",
        str(model_dir),
        "--checkpoint-name",
        "model.pt",
        "--tokenizer",
        "simple",
        "--test-list",
        str(tsv_path),
        "--res-dir",
        str(raw_res_dir),
        "--num-step",
        str(num_step),
        "--guidance-scale",
        str(guidance_scale),
        "--seed",
        str(int(seed)),
    ]
    print(f"[ghana_fast_voice_base] running: {' '.join(cmd)}", flush=True)
    t_wall = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_secs = time.perf_counter() - t_wall
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-4000:]
        raise RuntimeError(
            f"ZipVoice infer_zipvoice failed (exit={proc.returncode}; likely k2/CUDA incompatibility):\n{tail}"
        )

    rows: list[dict[str, Any]] = []
    total_audio_secs = 0.0
    sr_seen = 24000
    per_clip_est = wall_secs / max(len(sentences), 1)
    for sent in sentences:
        k = int(sent["k"])
        src = raw_res_dir / f"{k:03d}.wav"
        if not src.exists():
            raise FileNotFoundError(f"ZipVoice did not produce expected WAV: {src}")
        wav, sr = sf.read(str(src), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sr_seen = int(sr)
        B.write_wav_atomic(out_wav_dir / f"{k:03d}.wav", wav, sr_seen)
        dur = len(wav) / float(sr_seen)
        total_audio_secs += dur
        rows.append(
            {
                "k": k,
                "id": str(sent["id"]),
                "chars": len(str(sent["text"])),
                "sample_rate": sr_seen,
                "audio_secs": round(dur, 4),
                "synth_secs": round(per_clip_est, 4),
                "rtf": round(per_clip_est / dur, 4) if dur > 0 else float("nan"),
            }
        )

    gpu_name, _ = B._gpu_info()
    meta = {
        "backend": "ghana_fast_voice_base",
        "model_id": cond.model_id,
        "ref_name": cond.ref_name,
        "ref_wav": cond.ref_wav,
        "n_clips": len(rows),
        "sample_rate": sr_seen,
        "device": device,
        "gpu_name": gpu_name,
        "seed": int(seed),
        "model_load_secs": round(load_secs, 2),
        "warmup_secs": 0.0,
        "total_synth_secs": round(wall_secs, 3),
        "synth_wall_secs": round(wall_secs, 3),
        "total_audio_secs": round(total_audio_secs, 3),
        "rtf": round(wall_secs / total_audio_secs, 4) if total_audio_secs > 0 else None,
        "wall_rtf": round(wall_secs / total_audio_secs, 4) if total_audio_secs > 0 else None,
        "peak_vram_gb": None,
        "cu_per_hour": float(cu_per_hour),
        "est_cu": B._est_cu(load_secs + wall_secs, cu_per_hour),
    }
    B.write_rows_csv_atomic(cond_dir / "synth_timings.csv", rows)
    B.write_json_atomic(cond_dir / "synth_meta.json", meta)
    return meta


WAVE0A_SYNTHESIZERS: dict[str, Callable[..., dict[str, Any]]] = {
    "voxcpm2_ghana": synthesize_voxcpm2_ghana,
    "omnivoice_ghana": synthesize_omnivoice_ghana,
    "audiodit_twi_prompted": synthesize_audiodit_twi_prompted,
    "hypa_orpheus_ext": synthesize_hypa_orpheus_ext,
    "ghana_voice_asante": synthesize_ghana_voice_asante,
    "ghana_fast_voice_base": synthesize_ghana_fast_voice_base,
}


def build_wave0a_conditions(
    *,
    waxal_s4_wav: Path | None,
    waxal_s4_txt: Path | None,
    only_models: list[str] | None = None,
    hypa_load_in_4bit: bool = False,
) -> list[B.ConditionSpec]:
    """Assemble the 6 Wave 0A Ghanaian SOTA zero-shot probe ConditionSpecs."""
    s4_text = B._read_ref_text(waxal_s4_txt)
    s4_wav_str = str(waxal_s4_wav) if waxal_s4_wav else None

    conds: list[B.ConditionSpec] = [
        B.ConditionSpec(
            name="voxcpm2_ghana",
            backend="voxcpm2_ghana",
            ref_name="waxal_s4",
            model_id=VOXCPM2_GHANA_REPO,
            ref_wav=s4_wav_str,
            ref_text=s4_text,
            params={
                "g2p_lang": "Asante Twi",
                "cfg_value": 2.0,
                "inference_timesteps": 10,
                "normalize": False,
                "ref_target_dbfs": WAVE0B_STAGE1_TARGET_DBFS,
            },
        ),
        B.ConditionSpec(
            name="omnivoice_ghana",
            backend="omnivoice_ghana",
            ref_name="waxal_s4",
            model_id=OMNIVOICE_GHANA_REPO,
            ref_wav=s4_wav_str,
            ref_text=s4_text,
            params={
                "subfolder": OMNIVOICE_GHANA_SUBFOLDER,
                "language": OMNIVOICE_GHANA_LANG,
                "steps": 32,
                "guidance": 2.0,
                "denoise": True,
            },
        ),
        B.ConditionSpec(
            name="audiodit_twi_prompted",
            backend="audiodit_twi_prompted",
            ref_name="waxal_s4",
            model_id=AUDIODIT_TWI_REPO,
            ref_wav=s4_wav_str,
            ref_text=s4_text,
            params={
                "language": "Asante_Twi_twi",
                "steps": 16,
                "cfg_strength": 4.0,
                "guidance_method": "apg",
                "ref_target_dbfs": AUDIODIT_REF_TARGET_DBFS,
            },
        ),
        B.ConditionSpec(
            name="hypa_orpheus_ext",
            backend="hypa_orpheus_ext",
            ref_name="waxal_s4",
            model_id=HYPA_ORPHEUS_EXT_REPO,
            ref_wav=s4_wav_str,
            ref_text=s4_text,
            params={
                "method": "m2",
                "temperature": 0.6,
                "top_p": 0.95,
                "repetition_penalty": 1.1,
                "max_new_tokens": 1800,
                "load_in_4bit": bool(hypa_load_in_4bit),
            },
        ),
        B.ConditionSpec(
            name="ghana_voice_asante",
            backend="ghana_voice_asante",
            ref_name="none",
            model_id=GHANA_VOICE_ASANTE_REPO,
            ref_wav=None,
            ref_text=None,
            params={
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 50,
                "repetition_penalty": 1.05,
                "max_new_tokens": 1000,
                "weights_format": "pytorch_safetensors",
            },
        ),
        B.ConditionSpec(
            name="ghana_fast_voice_base",
            backend="ghana_fast_voice_base",
            ref_name="waxal_s4",
            model_id=GHANA_FAST_VOICE_BASE_REPO,
            ref_wav=s4_wav_str,
            ref_text=s4_text,
            params={
                "num_step": 16,
                "guidance_scale": 1.0,
            },
        ),
    ]
    if only_models:
        want = set(only_models)
        conds = [c for c in conds if c.name in want]
    return conds


def run_wave0a_subprocess(
    python_exe: str,
    cond: B.ConditionSpec,
    sentences_path: Path,
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Run one Wave 0A adapter in its isolated backend Python venv."""
    cond_dir = Path(out_wav_dir).parent
    cond_dir.mkdir(parents=True, exist_ok=True)
    spec_path = B.write_json_atomic(cond_dir / "condition_spec.json", cond.to_dict())
    meta_path = cond_dir / "synth_meta.json"
    if meta_path.exists():
        meta_path.unlink()

    cmd = [
        str(python_exe),
        str(Path(__file__).resolve()),
        "wave0a-worker",
        "--spec",
        str(spec_path),
        "--sentences",
        str(sentences_path),
        "--out-wav-dir",
        str(out_wav_dir),
        "--device",
        str(device),
        "--cu-per-hour",
        str(cu_per_hour),
        "--seed",
        str(seed),
    ]
    print(f"[{cond.name}] worker: {' '.join(cmd)}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-8000:]
        raise RuntimeError(
            f"wave0a-worker failed for {cond.name} (backend={cond.backend}, exit={proc.returncode}):\n{err_tail}"
        )
    meta = B.read_json_safe(meta_path)
    if meta is None:
        raise RuntimeError(f"wave0a-worker exited 0 for {cond.name} but did not write {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# Scoring helpers (stage3_eval_gate + optional stage3_eval_v2 + Griot ASR + Ear export)
# ---------------------------------------------------------------------------
def export_wave0_ear_test_wavs(
    cond_name: str,
    cand_wav_dir: Path,
    ear_test_dirs: list[Path],
    *,
    ear_test_ks: tuple[int, ...] = EAR_TEST_WAVE0_KS,
) -> dict[str, Any]:
    """Export clean Asante (`100,102,106,172,182,189`) + legacy (`137,153,172,211`) WAVs."""
    return B.export_ear_test_wavs(
        cond_name=cond_name,
        cand_wav_dir=cand_wav_dir,
        ear_test_dirs=ear_test_dirs,
        ear_test_ks=ear_test_ks,
    )


def maybe_run_eval_v2(
    *,
    cond_name: str,
    cand_wav_dir: Path,
    cond_out_dir: Path,
    sentences_path: Path,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    workers: int = 2,
    eval_v2_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Optionally run `scripts/stage3_eval_v2.py` (`run_eval_v2`) if available.

    Returns compact extracted v2 summary metrics or `None` if `stage3_eval_v2.py` is absent
    or fails (fail-isolated so Wave 0 never breaks on optional v2 sidebar).
    """
    fn = eval_v2_fn
    if fn is None:
        v2_script = SCRIPTS_DIR / "stage3_eval_v2.py"
        if not v2_script.exists():
            return None
        try:
            import stage3_eval_v2 as V2  # type: ignore[import-not-found]

            fn = getattr(V2, "run_eval_v2", None)
        except Exception as exc:
            print(f"  [eval_v2] skipped import for {cond_name}: {exc!r}", flush=True)
            return None
    if fn is None:
        return None

    v2_out = Path(cond_out_dir) / "eval_v2"
    v2_out.mkdir(parents=True, exist_ok=True)
    try:
        call_kw = {
            "cand_dir": Path(cand_wav_dir),
            "out_dir": v2_out,
            "sentences_path": Path(sentences_path),
            "ref_dir": Path(real_dir) if real_dir is not None else None,
            "real_parquet": Path(real_parquet) if real_parquet is not None else None,
            "set_name": cond_name,
            "workers": int(workers),
            "baseline_csv": Path(baseline_csv) if baseline_csv is not None else None,
        }
        sig = inspect.signature(fn)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        filtered_kw = call_kw if accepts_var_kw else {k: v for k, v in call_kw.items() if k in sig.parameters}
        v2_sum = fn(**filtered_kw)
    except Exception as exc:
        B.write_json_atomic(
            v2_out / "eval_v2_error.json",
            {"condition": cond_name, "error": repr(exc)[:500], "traceback": traceback.format_exc()},
        )
        print(f"  [eval_v2] WARNING {cond_name}: {exc!r}", flush=True)
        return None

    if not isinstance(v2_sum, dict):
        return None
    overall = v2_sum.get("overall") or {}
    slices = v2_sum.get("slices") or {}
    asante18 = slices.get("asante_clean_18") or {}
    asante9 = slices.get("asante_normal_9") or {}
    t4 = v2_sum.get("tier4_guardrail") or {}
    t4_means = t4.get("on_means") or {}
    return {
        "v2_tone_bacc_2class": overall.get("tone_bacc_2class_mean", overall.get("tone_bacc_2class")),
        "v2_tone_bacc_3class": overall.get("v2_tone_bacc_3class_mean", overall.get("v2_tone_bacc_3class")),
        "v2_unit_r": overall.get("unit_r_mean", overall.get("unit_r")),
        "v2_trans_r": overall.get("trans_r_mean", overall.get("trans_r")),
        "v2_big_sign_acc": overall.get("big_sign_acc_mean", overall.get("big_sign_acc")),
        "v2_asante_clean_18_tone_bacc_2class": asante18.get("tone_bacc_2class_mean", asante18.get("tone_bacc_2class")),
        "v2_asante_clean_18_unit_r": asante18.get("unit_r_mean", asante18.get("unit_r")),
        "v2_asante_normal_9_unit_r": asante9.get("unit_r_mean", asante9.get("unit_r")),
        "v2_tier4_pass_count": t4_means.get("tier4_pass_count", t4.get("tier4_pass_count")),
        "v2_tier4_all_pass": t4_means.get("tier4_all_pass", t4.get("tier4_all_pass")),
        "v2_tier4_clip_mean_pass": t4.get("clip_mean_pass_count", t4.get("all_pass_rate")),
    }


def _score_and_record_condition(
    *,
    cond_name: str,
    wave: str,
    stage_label: str,
    eval_split: str,
    backend: str,
    model_id: str,
    ref_name: str,
    sentences: list[dict[str, Any]],
    sentences_path: Path,
    cand_wav_dir: Path,
    cond_local: Path,
    ear_dirs: list[Path],
    baseline_csv: Path,
    real_parquet: Path | None,
    real_dir: Path | None,
    eval_workers: int,
    synth_meta: dict[str, Any],
    extra_fields: dict[str, Any] | None = None,
    eval_v2_fn: Callable[..., dict[str, Any]] | None = None,
    run_eval_v2_flag: bool = True,
) -> dict[str, Any]:
    """Run `stage3_eval_gate` + sidebar + optional `stage3_eval_v2` + ear-test export."""
    tone_summary = B.evaluate_condition_tone(
        cond_name=cond_name,
        sentences_path=sentences_path,
        cand_wav_dir=cand_wav_dir,
        cond_out_dir=cond_local,
        baseline_csv=baseline_csv,
        real_parquet=real_parquet,
        real_dir=real_dir,
        workers=eval_workers,
        synth_meta=synth_meta,
    )
    ear_info = export_wave0_ear_test_wavs(cond_name, cand_wav_dir, ear_dirs)
    v2_metrics = (
        maybe_run_eval_v2(
            cond_name=cond_name,
            cand_wav_dir=cand_wav_dir,
            cond_out_dir=cond_local,
            sentences_path=sentences_path,
            baseline_csv=baseline_csv,
            real_parquet=real_parquet,
            real_dir=real_dir,
            workers=eval_workers,
            eval_v2_fn=eval_v2_fn,
        )
        if run_eval_v2_flag
        else None
    )

    sidebar = tone_summary["sidebar"]
    trimmed = sidebar["trimmed_gold_L_ge_3"]
    is_locked30 = eval_split == "locked_30" and int(tone_summary["expected_n"]) >= 30
    raw_verdict = str(tone_summary["gate"]["verdict"])
    verdict = raw_verdict if is_locked30 else f"SCREEN_{raw_verdict}"

    rec: dict[str, Any] = {
        "condition": cond_name,
        "wave": wave,
        "stage": stage_label,
        "eval_split": eval_split,
        "backend": backend,
        "model_id": model_id,
        "ref_name": ref_name,
        "status": "ok",
        "n_scored": tone_summary["n_scored"],
        "expected_n": tone_summary["expected_n"],
        "tone_bacc_mean": tone_summary["candidate"]["tone_bacc_mean"],
        "tone_bacc_sd": tone_summary["candidate"]["tone_bacc_sd"],
        "tone_bacc_median": sidebar["tone_bacc_median"],
        "trimmed_tone_bacc_mean": trimmed["tone_bacc_mean"],
        "trimmed_tone_bacc_median": trimmed["tone_bacc_median"],
        "unit_r_mean": tone_summary["candidate"].get("unit_r_mean"),
        "frame_r_mean": tone_summary["candidate"].get("frame_r_mean"),
        "mean_diff_vs_bible": sidebar["vs_f5v2_ref_bible"]["paired"]["mean_diff"]
        if sidebar.get("vs_f5v2_ref_bible")
        else None,
        "wilcoxon_p_vs_bible": sidebar["vs_f5v2_ref_bible"]["paired"]["wilcoxon_p"]
        if sidebar.get("vs_f5v2_ref_bible")
        else None,
        "mean_diff_vs_waxal_s4": sidebar["vs_f5v2_ref_waxal_s4"]["paired"]["mean_diff"]
        if sidebar.get("vs_f5v2_ref_waxal_s4")
        else None,
        "wilcoxon_p_vs_waxal_s4": sidebar["vs_f5v2_ref_waxal_s4"]["paired"]["wilcoxon_p"]
        if sidebar.get("vs_f5v2_ref_waxal_s4")
        else None,
        "gate_passed": bool(tone_summary["gate"]["passed"]) if is_locked30 else False,
        "gate_verdict": verdict,
        "cer_pct": None,
        "wer_pct": None,
        "asr_error": "",
        "rtf": synth_meta.get("rtf"),
        "total_synth_secs": synth_meta.get("total_synth_secs"),
        "synth_wall_secs": synth_meta.get("synth_wall_secs"),
        "total_audio_secs": synth_meta.get("total_audio_secs"),
        "peak_vram_gb": synth_meta.get("peak_vram_gb"),
        "gpu_name": synth_meta.get("gpu_name"),
        "est_cu": synth_meta.get("est_cu"),
        "sample_rate": synth_meta.get("sample_rate"),
        "ear_test": ear_info,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if v2_metrics:
        rec["eval_v2"] = v2_metrics
        rec["v2_tone_bacc_2class"] = v2_metrics.get("v2_tone_bacc_2class")
        rec["v2_unit_r"] = v2_metrics.get("v2_unit_r")
        rec["v2_trans_r"] = v2_metrics.get("v2_trans_r")
    if extra_fields:
        rec.update(extra_fields)

    err_file = cond_local / "error.json"
    if err_file.exists():
        err_file.unlink()
    B.write_json_atomic(cond_local / "condition_result.json", rec)
    return rec


def _score_asr_batch_single_load(
    items: list[tuple[dict[str, Any], list[dict[str, Any]], Path, Path, Path | None]],
    *,
    device: str,
    griot_dir: str | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict[str, Any]], str] | None = None,
) -> None:
    """Load `Qlerqly/griot-nano-1` ONCE and score all pending items, updating condition_result.json."""
    pending = [it for it in items if it[0].get("status") == "ok" and it[0].get("cer_pct") is None]
    if not pending:
        return

    griot_model = None
    transcribe_fn = asr_transcribe_fn
    if transcribe_fn is None:
        try:
            ASR = B._import_compare_asr()
            griot_model = ASR.Griot(griot_dir, device)

            def _shared(wav_16k: np.ndarray, _sent: dict[str, Any]) -> str:
                return griot_model.transcribe(wav_16k, "aka")

            transcribe_fn = _shared
        except Exception as exc:
            err = repr(exc)[:500]
            print(f"  [asr] WARNING: could not load Griot-nano-1 ({err}); keeping tone scores", flush=True)
            for rec, _, _, cond_local, cond_drive in pending:
                rec["asr_error"] = err
                B.write_json_atomic(cond_local / "condition_result.json", rec)
                if cond_drive is not None:
                    B.sync_dir_atomic(cond_local, cond_drive)
            return

    try:
        for rec, sentences, wav_dir, cond_local, cond_drive in pending:
            try:
                asr_sum = B.score_asr_griot(
                    sentences=sentences,
                    cand_wav_dir=wav_dir,
                    cond_out_dir=cond_local,
                    device=device,
                    griot_dir=griot_dir,
                    transcribe_fn=transcribe_fn,
                )
                rec["cer_pct"] = asr_sum.get("cer_pct")
                rec["wer_pct"] = asr_sum.get("wer_pct")
                rec["asr_error"] = ""
                sum_obj = B.read_json_safe(cond_local / "summary.json")
                if sum_obj is not None:
                    sum_obj["asr_griot"] = asr_sum
                    B.write_json_atomic(cond_local / "summary.json", sum_obj)
            except Exception as exc:
                rec["asr_error"] = repr(exc)[:500]
                B.write_json_atomic(
                    cond_local / "asr_error.json",
                    {"condition": rec["condition"], "error": rec["asr_error"], "traceback": traceback.format_exc()},
                )
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)
    finally:
        if griot_model is not None:
            del griot_model
            B._free_cuda()


def _rank_key_wave0(r: dict[str, Any]) -> tuple[int, float, float, float, str]:
    ok = r.get("status") == "ok"
    tb = r.get("tone_bacc_mean")
    tb_v = float(tb) if (ok and tb is not None and math.isfinite(float(tb))) else -1.0
    ur = r.get("unit_r_mean")
    ur_v = float(ur) if (ok and ur is not None and math.isfinite(float(ur))) else -1.0
    cer = r.get("cer_pct")
    cer_v = float(cer) if (ok and cer is not None and math.isfinite(float(cer))) else 1e9
    return (0 if ok else 1, -tb_v, -ur_v, cer_v, str(r.get("condition", "")))


# ---------------------------------------------------------------------------
# Wave 0A Orchestrator (6 Untested Ghanaian SOTA Probes + Auto-Promotion)
# ---------------------------------------------------------------------------
def run_wave0a_probes(
    *,
    conditions: list[B.ConditionSpec],
    sentences_path: Path,
    out_dir: Path,
    drive_out_dir: Path | None = None,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    full_30: bool = False,
    promote_top: int = 2,
    screen_ks: tuple[int, ...] = SCREEN_10_KS,
    device: str = "cpu",
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
    cu_spent_before: float = 0.0,
    seed: int = 0,
    eval_workers: int = 2,
    force_rerun: bool = False,
    backend_pythons: dict[str, str] | None = None,
    synthesizers: dict[str, Callable[..., dict[str, Any]]] | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict[str, Any]], str] | None = None,
    griot_dir: str | None = None,
    skip_asr: bool = False,
    eval_v2_fn: Callable[..., dict[str, Any]] | None = None,
    run_eval_v2_flag: bool = True,
) -> dict[str, Any]:
    """Run Wave 0A (6 Ghanaian SOTA zero-shot probes) with fail-isolation, resume & auto-promotion."""
    t_session = time.perf_counter()
    all_sentences = B.load_sentences(sentences_path)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ear_dirs = [out_dir / "ear_test_wavs"]
    ear_dirs[0].mkdir(parents=True, exist_ok=True)
    if drive_out_dir is not None:
        drive_out_dir = Path(drive_out_dir)
        drive_out_dir.mkdir(parents=True, exist_ok=True)
        d_ear = drive_out_dir / "ear_test_wavs"
        d_ear.mkdir(parents=True, exist_ok=True)
        if d_ear.resolve() != ear_dirs[0].resolve():
            ear_dirs.append(d_ear)

    screen_sents = all_sentences if full_30 else filter_sentences_by_ks(all_sentences, screen_ks)
    screen_split = "locked_30" if full_30 else "screen_10"
    screen_sents_path = (
        Path(sentences_path)
        if full_30
        else B.write_json_atomic(out_dir / "screen_10_sentences.json", screen_sents)
    )
    backend_pythons = dict(backend_pythons or {})
    cond_by_name = {c.name: c for c in conditions}

    def _run_one(
        cond: B.ConditionSpec,
        run_name: str,
        run_sents: list[dict[str, Any]],
        run_sents_path: Path,
        eval_split: str,
        stage_label: str,
    ) -> tuple[dict[str, Any], Path, Path, Path | None]:
        cond_local = out_dir / run_name
        cond_drive = (drive_out_dir / run_name) if drive_out_dir is not None else None
        cond_local.mkdir(parents=True, exist_ok=True)
        expected_n = len(run_sents)

        # Resume check (Drive first, then local)
        if not force_rerun:
            existing = None
            src_wavs = None
            if cond_drive is not None:
                existing = B._condition_is_complete(cond_drive, expected_n)
                if existing is not None:
                    src_wavs = cond_drive / "wavs"
            if existing is None:
                existing = B._condition_is_complete(cond_local, expected_n)
                if existing is not None:
                    src_wavs = cond_local / "wavs"
            if existing is not None:
                print(f"[resume] skipping completed Wave 0A run: {run_name}", flush=True)
                if src_wavs is not None:
                    export_wave0_ear_test_wavs(run_name, src_wavs, ear_dirs)
                if cond_drive is not None and src_wavs == cond_local / "wavs":
                    B.sync_dir_atomic(cond_local, cond_drive)
                return existing, (src_wavs or cond_local / "wavs"), cond_local, cond_drive

        # CU cap guard
        cur_cum_cu = float(cu_spent_before) + B._est_cu(time.perf_counter() - t_session, cu_per_hour)
        if cu_cap > 0 and cur_cum_cu >= cu_cap:
            msg = f"CU cap reached ({cur_cum_cu:.3f} >= {cu_cap:.2f}); skipping {run_name}"
            print(f"[budget] {msg}", flush=True)
            rec = {
                "condition": run_name,
                "wave": "wave0a",
                "stage": stage_label,
                "eval_split": eval_split,
                "backend": cond.backend,
                "model_id": cond.model_id,
                "ref_name": cond.ref_name,
                "status": "skipped_cu_cap",
                "error": msg,
            }
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)
            return rec, cond_local / "wavs", cond_local, cond_drive

        stage = "synth"
        print(f"\n=== [Wave 0A:{stage_label}] {run_name} ({cond.model_id}) ===", flush=True)
        try:
            wav_dir = cond_local / "wavs"
            if synthesizers is not None and cond.backend in synthesizers:
                synth_meta = synthesizers[cond.backend](
                    cond=cond,
                    sentences=run_sents,
                    out_wav_dir=wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                )
            elif cond.backend in backend_pythons and backend_pythons[cond.backend]:
                synth_meta = run_wave0a_subprocess(
                    python_exe=backend_pythons[cond.backend],
                    cond=cond,
                    sentences_path=run_sents_path,
                    out_wav_dir=wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                )
            elif cond.backend in WAVE0A_SYNTHESIZERS:
                synth_meta = WAVE0A_SYNTHESIZERS[cond.backend](
                    cond=cond,
                    sentences=run_sents,
                    out_wav_dir=wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                )
            else:
                raise ValueError(f"Unknown Wave 0A backend: {cond.backend!r}")

            stage = "tone_gate"
            rec = _score_and_record_condition(
                cond_name=run_name,
                wave="wave0a",
                stage_label=stage_label,
                eval_split=eval_split,
                backend=cond.backend,
                model_id=cond.model_id,
                ref_name=cond.ref_name,
                sentences=run_sents,
                sentences_path=run_sents_path,
                cand_wav_dir=wav_dir,
                cond_local=cond_local,
                ear_dirs=ear_dirs,
                baseline_csv=baseline_csv,
                real_parquet=real_parquet,
                real_dir=real_dir,
                eval_workers=eval_workers,
                synth_meta=synth_meta,
                extra_fields={"base_condition": cond.name},
                eval_v2_fn=eval_v2_fn,
                run_eval_v2_flag=run_eval_v2_flag,
            )
        except Exception as exc:
            err_payload = {
                "condition": run_name,
                "wave": "wave0a",
                "stage": stage,
                "backend": cond.backend,
                "model_id": cond.model_id,
                "error": repr(exc)[:1000],
                "traceback": traceback.format_exc(),
                "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            B.write_json_atomic(cond_local / "error.json", err_payload)
            rec = {
                "condition": run_name,
                "wave": "wave0a",
                "stage": stage_label,
                "eval_split": eval_split,
                "backend": cond.backend,
                "model_id": cond.model_id,
                "ref_name": cond.ref_name,
                "base_condition": cond.name,
                "status": "error",
                "error_stage": stage,
                "error": repr(exc)[:500],
                "gate_verdict": "ERROR",
            }
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            print(f"  [ERROR] {run_name} failed at stage={stage}: {exc!r} (fail-isolated; continuing)", flush=True)

        if cond_drive is not None:
            B.sync_dir_atomic(cond_local, cond_drive)
        return rec, cond_local / "wavs", cond_local, cond_drive

    # Phase 1: Screen-10 (or Full-30 if --full-30)
    screen_results: list[dict[str, Any]] = []
    asr_queue_1: list[tuple[dict[str, Any], list[dict[str, Any]], Path, Path, Path | None]] = []
    for cond in conditions:
        rec, w_dir, c_loc, c_drv = _run_one(
            cond,
            cond.name,
            screen_sents,
            screen_sents_path,
            screen_split,
            "full30" if full_30 else "screen10",
        )
        screen_results.append(rec)
        asr_queue_1.append((rec, screen_sents, w_dir, c_loc, c_drv))

    if not skip_asr:
        _score_asr_batch_single_load(
            asr_queue_1,
            device=device,
            griot_dir=griot_dir,
            asr_transcribe_fn=asr_transcribe_fn,
        )

    # Phase 2: Auto-promote Top-N screen winners to Locked 30 sentences
    promoted_results: list[dict[str, Any]] = []
    promoted_names: list[str] = []
    if not full_30 and int(promote_top) > 0:
        ok_screen = sorted([r for r in screen_results if r.get("status") == "ok"], key=_rank_key_wave0)
        to_promote = ok_screen[: int(promote_top)]
        asr_queue_2: list[tuple[dict[str, Any], list[dict[str, Any]], Path, Path, Path | None]] = []
        for winner in to_promote:
            base_name = str(winner.get("base_condition") or winner["condition"])
            cond = cond_by_name[base_name]
            prom_name = f"{base_name}_full30"
            promoted_names.append(prom_name)
            rec, w_dir, c_loc, c_drv = _run_one(
                cond,
                prom_name,
                all_sentences,
                Path(sentences_path),
                "locked_30",
                "promoted_full30",
            )
            promoted_results.append(rec)
            asr_queue_2.append((rec, all_sentences, w_dir, c_loc, c_drv))

        if not skip_asr:
            _score_asr_batch_single_load(
                asr_queue_2,
                device=device,
                griot_dir=griot_dir,
                asr_transcribe_fn=asr_transcribe_fn,
            )

    all_results = sorted(screen_results + promoted_results, key=_rank_key_wave0)
    session_wall = time.perf_counter() - t_session
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wave": "wave0a",
        "full_30": bool(full_30),
        "screen_ks": list(screen_ks),
        "promote_top": int(promote_top),
        "promoted_conditions": promoted_names,
        "counts": {
            "total": len(all_results),
            "ok": sum(1 for r in all_results if r.get("status") == "ok"),
            "errored": sum(1 for r in all_results if r.get("status") == "error"),
            "skipped": sum(1 for r in all_results if str(r.get("status", "")).startswith("skipped")),
        },
        "compute": {
            "cu_per_hour": float(cu_per_hour),
            "cu_cap": float(cu_cap),
            "cu_spent_before": round(float(cu_spent_before), 4),
            "session_wall_secs": round(session_wall, 2),
            "session_est_cu": B._est_cu(session_wall, cu_per_hour),
            "cumulative_est_cu": round(float(cu_spent_before) + B._est_cu(session_wall, cu_per_hour), 4),
        },
        "screen_results": sorted(screen_results, key=_rank_key_wave0),
        "promoted_results": sorted(promoted_results, key=_rank_key_wave0),
        "conditions": all_results,
    }
    B.write_json_atomic(out_dir / "wave0a_summary.json", summary)
    if drive_out_dir is not None:
        B.copy_file_atomic(out_dir / "wave0a_summary.json", drive_out_dir / "wave0a_summary.json")
    return summary


# ---------------------------------------------------------------------------
# Wave 0B Orchestrator (14-Ref Screening -> Hyperparam/Prompt Ablations -> Full-30)
# ---------------------------------------------------------------------------
def _run_voxcpm_batch_subprocess(
    voxcpm_python: str,
    batch_spec: dict[str, Any],
    spec_path: Path,
) -> dict[str, Any]:
    """Invoke `scripts/stage3_bakeoff.py synth-worker-batch` inside isolated VoxCPM venv."""
    B.write_json_atomic(spec_path, batch_spec)
    out_json = Path(batch_spec["out_results_json"])
    if out_json.exists():
        out_json.unlink()

    cmd = [
        str(voxcpm_python),
        str(SCRIPTS_DIR / "stage3_bakeoff.py"),
        "synth-worker-batch",
        "--batch-spec-json",
        str(spec_path),
        "--out-results-json",
        str(out_json),
    ]
    print(f"[wave0b-batch] {' '.join(cmd)}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-8000:]
        raise RuntimeError(f"VoxCPM batch synthesis failed (exit={proc.returncode}):\n{tail}")
    res = B.read_json_safe(out_json)
    if res is None:
        raise RuntimeError(f"VoxCPM batch worker exited 0 without writing {out_json}")
    return res


def build_wave0b_stage1_runs(
    ref_manifest: dict[str, Any],
    *,
    base_model_id: str,
    r3_lora_path: Path | None,
    out_runs_dir: Path,
    models: tuple[str, ...] = ("r3_s750", "zs_72k"),
) -> list[dict[str, Any]]:
    """Build Stage 1 runs: 14 refs (all -20 dBFS active RMS) x {r3_s750, zs_72k}."""
    runs: list[dict[str, Any]] = []
    active_models: list[tuple[str, str | None]] = []
    for m in models:
        if m == "r3_s750":
            if r3_lora_path is not None and Path(r3_lora_path).exists():
                active_models.append(("r3_s750", str(Path(r3_lora_path).resolve())))
        elif m == "zs_72k":
            active_models.append(("zs_72k", None))
        else:
            raise ValueError(f"Unsupported Wave 0B model tag: {m!r}")

    for m_tag, lora_p in active_models:
        for ref in ref_manifest.get("refs", []):
            rid = str(ref["ref_id"])
            run_id = f"s1_{m_tag}_{rid}"
            runs.append(
                {
                    "run_id": run_id,
                    "stage": "stage1_14ref",
                    "ckpt_tag": m_tag,
                    "model_tag": m_tag,
                    "model_id": str(base_model_id),
                    "lora_weights_path": lora_p,
                    "ref_name": rid,
                    "ref_group": ref.get("group"),
                    "ref_wav": str(ref["norm_wav"]),
                    "ref_text": str(ref["text"]),
                    "loudness_tag": "n20db",
                    "out_wav_dir": str(Path(out_runs_dir) / run_id / "wavs"),
                    "params": {
                        "lang_tag": B.VOXCPM_LANG_TAG,
                        "use_lang_tag": True,
                        "cfg_value": 2.0,
                        "inference_timesteps": 10,
                        "normalize": False,
                    },
                }
            )
    return runs


def select_top_refs_from_stage1(
    stage1_results: list[dict[str, Any]],
    ref_manifest: dict[str, Any],
    *,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Pick the Top-K distinct reference entries from Stage 1 results."""
    by_id = {str(r["ref_id"]): r for r in ref_manifest.get("refs", [])}
    ok_rows = sorted([r for r in stage1_results if r.get("status") == "ok"], key=_rank_key_wave0)
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in ok_rows:
        rn = str(row.get("ref_name") or "")
        if rn in by_id and rn not in seen:
            picked.append(by_id[rn])
            seen.add(rn)
        if len(picked) >= int(top_k):
            break
    # Fallback to first manifest refs if Stage 1 had fewer ok entries
    for ref in ref_manifest.get("refs", []):
        if len(picked) >= int(top_k):
            break
        rid = str(ref["ref_id"])
        if rid not in seen:
            picked.append(ref)
            seen.add(rid)
    return picked


def build_wave0b_stage2_runs(
    top_refs: list[dict[str, Any]],
    ref_manifest: dict[str, Any],
    *,
    base_model_id: str,
    r3_lora_path: Path | None,
    out_runs_dir: Path,
    loudness_cache_dir: Path,
) -> list[dict[str, Any]]:
    """Build Stage 2 hyperparameter & prompt-format ablation runs on Top-2 Stage 1 refs.

    Covers:
      - `cfg_value in [1.4, 2.0, 2.4, 3.0]`
      - `inference_timesteps in [10, 20, 26]`
      - `use_lang_tag in [True, False]`
      - Prompt loudness: `raw` vs `-16.0 dBFS` vs `-24.0 dBFS` (+ `native_asante` raw control)
      - `bible` ref with trailing `"."` added vs without
      - Prompt-free (`ref_name="none"`) control on `r3_s750` vs zero-shot `ghana-tts-72k`
    """
    has_r3 = r3_lora_path is not None and Path(r3_lora_path).exists()
    r3_str = str(Path(r3_lora_path).resolve()) if has_r3 else None
    primary_tag = "r3_s750" if has_r3 else "zs_72k"
    primary_lora = r3_str if has_r3 else None

    runs: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add_run(
        *,
        run_id: str,
        ablation: str,
        model_tag: str,
        lora_p: str | None,
        ref_name: str,
        ref_wav: str | None,
        ref_text: str | None,
        loudness_tag: str,
        cfg_value: float = 2.0,
        steps: int = 10,
        use_lang_tag: bool = True,
    ) -> None:
        dedup_key = (
            model_tag,
            ref_name,
            loudness_tag,
            round(float(cfg_value), 3),
            int(steps),
            bool(use_lang_tag),
            ref_text or "",
        )
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        runs.append(
            {
                "run_id": run_id,
                "stage": "stage2_ablations",
                "ablation": ablation,
                "ckpt_tag": model_tag,
                "model_tag": model_tag,
                "model_id": str(base_model_id),
                "lora_weights_path": lora_p,
                "ref_name": ref_name,
                "ref_wav": ref_wav,
                "ref_text": ref_text,
                "loudness_tag": loudness_tag,
                "out_wav_dir": str(Path(out_runs_dir) / run_id / "wavs"),
                "params": {
                    "lang_tag": B.VOXCPM_LANG_TAG,
                    "use_lang_tag": bool(use_lang_tag),
                    "cfg_value": float(cfg_value),
                    "inference_timesteps": int(steps),
                    "normalize": False,
                },
            }
        )

    # 1. Ablations on Top-2 refs from Stage 1
    for ref in top_refs:
        rid = str(ref["ref_id"])
        rtxt = str(ref["text"])
        n20_wav = str(ref["norm_wav"])

        # 1a. CFG sweep: [1.4, 2.0, 2.4, 3.0]
        for cfg in STAGE2_CFG_VALUES:
            cfg_s = str(cfg).replace(".", "p")
            _add_run(
                run_id=f"s2_{primary_tag}_{rid}_cfg{cfg_s}",
                ablation="cfg",
                model_tag=primary_tag,
                lora_p=primary_lora,
                ref_name=rid,
                ref_wav=n20_wav,
                ref_text=rtxt,
                loudness_tag="n20db",
                cfg_value=cfg,
                steps=10,
                use_lang_tag=True,
            )

        # 1b. Inference timesteps sweep: [10, 20, 26]
        for st in STAGE2_STEPS_VALUES:
            _add_run(
                run_id=f"s2_{primary_tag}_{rid}_steps{st}",
                ablation="steps",
                model_tag=primary_tag,
                lora_p=primary_lora,
                ref_name=rid,
                ref_wav=n20_wav,
                ref_text=rtxt,
                loudness_tag="n20db",
                cfg_value=2.0,
                steps=st,
                use_lang_tag=True,
            )

        # 1c. Language tag on vs off
        for use_tag in (True, False):
            tag_s = "tagon" if use_tag else "tagoff"
            _add_run(
                run_id=f"s2_{primary_tag}_{rid}_{tag_s}",
                ablation="lang_tag",
                model_tag=primary_tag,
                lora_p=primary_lora,
                ref_name=rid,
                ref_wav=n20_wav,
                ref_text=rtxt,
                loudness_tag="n20db",
                cfg_value=2.0,
                steps=10,
                use_lang_tag=use_tag,
            )

        # 1d. Prompt loudness: raw vs -16 dBFS (ghana-tts-72k pretrain) vs -24 dBFS (R3 train)
        for lvl in STAGE2_LOUDNESS_LEVELS:
            lwav, ltag = get_or_create_loudness_variant(ref, lvl, loudness_cache_dir)
            _add_run(
                run_id=f"s2_{primary_tag}_{rid}_loud_{ltag}",
                ablation="loudness",
                model_tag=primary_tag,
                lora_p=primary_lora,
                ref_name=rid,
                ref_wav=lwav,
                ref_text=rtxt,
                loudness_tag=ltag,
                cfg_value=2.0,
                steps=10,
                use_lang_tag=True,
            )

    # 2. Zero-shot comparison on Top-1 ref for lang_tag=False & loudness (-16 / -24 dBFS)
    if has_r3 and top_refs:
        top1 = top_refs[0]
        rid1 = str(top1["ref_id"])
        rtxt1 = str(top1["text"])
        _add_run(
            run_id=f"s2_zs_72k_{rid1}_tagoff",
            ablation="lang_tag",
            model_tag="zs_72k",
            lora_p=None,
            ref_name=rid1,
            ref_wav=str(top1["norm_wav"]),
            ref_text=rtxt1,
            loudness_tag="n20db",
            cfg_value=2.0,
            steps=10,
            use_lang_tag=False,
        )
        for lvl in (-16.0, -24.0):
            lwav, ltag = get_or_create_loudness_variant(top1, lvl, loudness_cache_dir)
            _add_run(
                run_id=f"s2_zs_72k_{rid1}_loud_{ltag}",
                ablation="loudness",
                model_tag="zs_72k",
                lora_p=None,
                ref_name=rid1,
                ref_wav=lwav,
                ref_text=rtxt1,
                loudness_tag=ltag,
                cfg_value=2.0,
                steps=10,
                use_lang_tag=True,
            )

    # 3. native_asante raw (-14.7 dBFS) vs normalized control on both models
    native_ref = next((r for r in ref_manifest.get("refs", []) if r.get("ref_id") == "native_asante"), None)
    if native_ref is not None:
        raw_wav, raw_tag = get_or_create_loudness_variant(native_ref, "raw", loudness_cache_dir)
        for m_tag, lp in ([("r3_s750", r3_str), ("zs_72k", None)] if has_r3 else [("zs_72k", None)]):
            _add_run(
                run_id=f"s2_{m_tag}_native_asante_loud_{raw_tag}",
                ablation="native_raw_control",
                model_tag=m_tag,
                lora_p=lp,
                ref_name="native_asante",
                ref_wav=raw_wav,
                ref_text=str(native_ref["text"]),
                loudness_tag=raw_tag,
                cfg_value=2.0,
                steps=10,
                use_lang_tag=True,
            )

    # 4. bible ref with trailing "." added vs without
    bible_ref = (ref_manifest.get("extra_refs") or {}).get("bible")
    if bible_ref is not None:
        txt_no_dot = str(bible_ref.get("text_no_period") or format_bible_ref_text(bible_ref["text"], with_period=False))
        txt_dot = str(bible_ref.get("text_with_period") or format_bible_ref_text(bible_ref["text"], with_period=True))
        for m_tag, lp in ([("r3_s750", r3_str), ("zs_72k", None)] if has_r3 else [("zs_72k", None)]):
            _add_run(
                run_id=f"s2_{m_tag}_bible_noperiod",
                ablation="bible_period",
                model_tag=m_tag,
                lora_p=lp,
                ref_name="bible",
                ref_wav=str(bible_ref["raw_wav"]),
                ref_text=txt_no_dot,
                loudness_tag="raw",
                cfg_value=2.0,
                steps=10,
                use_lang_tag=True,
            )
            _add_run(
                run_id=f"s2_{m_tag}_bible_withperiod",
                ablation="bible_period",
                model_tag=m_tag,
                lora_p=lp,
                ref_name="bible",
                ref_wav=str(bible_ref["raw_wav"]),
                ref_text=txt_dot,
                loudness_tag="raw",
                cfg_value=2.0,
                steps=10,
                use_lang_tag=True,
            )

    # 5. Prompt-free (`ref_name="none"`) control on r3_s750 vs zero-shot ghana-tts-72k
    for m_tag, lp in ([("r3_s750", r3_str), ("zs_72k", None)] if has_r3 else [("zs_72k", None)]):
        _add_run(
            run_id=f"s2_{m_tag}_prompt_free",
            ablation="prompt_free",
            model_tag=m_tag,
            lora_p=lp,
            ref_name="none",
            ref_wav=None,
            ref_text=None,
            loudness_tag="none",
            cfg_value=2.0,
            steps=10,
            use_lang_tag=True,
        )

    return runs


def run_wave0b_sweep(
    *,
    ref_manifest: dict[str, Any],
    base_model_id: str,
    r3_lora_path: Path | None,
    sentences_path: Path,
    out_dir: Path,
    drive_out_dir: Path | None = None,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    screen_ks: tuple[int, ...] = SCREEN_10_KS,
    stage1_models: tuple[str, ...] = ("r3_s750", "zs_72k"),
    top_refs_k: int = 2,
    promote_top: int = 2,
    voxcpm_python: str | None = None,
    device: str = "cpu",
    optimize: bool = True,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
    cu_spent_before: float = 0.0,
    seed: int = 0,
    eval_workers: int = 2,
    force_rerun: bool = False,
    batch_synth_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict[str, Any]], str] | None = None,
    griot_dir: str | None = None,
    skip_asr: bool = False,
    eval_v2_fn: Callable[..., dict[str, Any]] | None = None,
    run_eval_v2_flag: bool = True,
) -> dict[str, Any]:
    """Execute Wave 0B (Stage 1 14-Ref Screen -> Stage 2 Ablations -> Stage 3 Locked-30 Winners)."""
    t_session = time.perf_counter()
    all_sentences = B.load_sentences(sentences_path)
    screen_sents = filter_sentences_by_ks(all_sentences, screen_ks)

    out_dir = Path(out_dir)
    runs_dir = out_dir / "runs"
    loud_cache = out_dir / "ref_loudness_cache"
    for d in (out_dir, runs_dir, loud_cache):
        d.mkdir(parents=True, exist_ok=True)
    screen_sents_path = B.write_json_atomic(out_dir / "screen_10_sentences.json", screen_sents)

    ear_dirs = [out_dir / "ear_test_wavs"]
    ear_dirs[0].mkdir(parents=True, exist_ok=True)
    if drive_out_dir is not None:
        drive_out_dir = Path(drive_out_dir)
        drive_out_dir.mkdir(parents=True, exist_ok=True)
        d_ear = drive_out_dir / "ear_test_wavs"
        d_ear.mkdir(parents=True, exist_ok=True)
        if d_ear.resolve() != ear_dirs[0].resolve():
            ear_dirs.append(d_ear)

    def _cu_exceeded() -> tuple[bool, float]:
        cur = float(cu_spent_before) + B._est_cu(time.perf_counter() - t_session, cu_per_hour)
        return (cu_cap > 0 and cur >= cu_cap), cur

    def _execute_stage(
        stage_name: str,
        stage_runs: list[dict[str, Any]],
        stage_sents: list[dict[str, Any]],
        stage_sents_path: Path,
        eval_split: str,
    ) -> list[dict[str, Any]]:
        if not stage_runs:
            return []
        expected_n = len(stage_sents)
        results: list[dict[str, Any]] = []
        pending_runs: list[dict[str, Any]] = []
        run_lookup = {r["run_id"]: r for r in stage_runs}

        # 1. Resume check per run
        for r in stage_runs:
            rid = r["run_id"]
            cond_local = runs_dir / rid
            cond_drive = (drive_out_dir / "runs" / rid) if drive_out_dir is not None else None
            cond_local.mkdir(parents=True, exist_ok=True)
            existing = None
            src_wavs = None
            if not force_rerun:
                if cond_drive is not None:
                    existing = B._condition_is_complete(cond_drive, expected_n)
                    if existing is not None:
                        src_wavs = cond_drive / "wavs"
                if existing is None:
                    existing = B._condition_is_complete(cond_local, expected_n)
                    if existing is not None:
                        src_wavs = cond_local / "wavs"
            if existing is not None:
                print(f"[resume] skipping completed Wave 0B run: {rid}", flush=True)
                if src_wavs is not None:
                    export_wave0_ear_test_wavs(rid, src_wavs, ear_dirs)
                if cond_drive is not None and src_wavs == cond_local / "wavs":
                    B.sync_dir_atomic(cond_local, cond_drive)
                results.append(existing)
            else:
                pending_runs.append(r)

        if not pending_runs:
            return results

        # 2. CU cap guard before launching batch GPU synthesis
        over, cur_cu = _cu_exceeded()
        if over:
            msg = f"CU cap reached ({cur_cu:.3f} >= {cu_cap:.2f}); skipping {len(pending_runs)} runs in {stage_name}"
            print(f"[budget] {msg}", flush=True)
            for r in pending_runs:
                rid = r["run_id"]
                cond_local = runs_dir / rid
                cond_drive = (drive_out_dir / "runs" / rid) if drive_out_dir is not None else None
                rec = {
                    "condition": rid,
                    "wave": "wave0b",
                    "stage": stage_name,
                    "eval_split": eval_split,
                    "backend": "voxcpm",
                    "model_id": r["model_id"],
                    "model_tag": r.get("model_tag"),
                    "ref_name": r["ref_name"],
                    "status": "skipped_cu_cap",
                    "error": msg,
                }
                B.write_json_atomic(cond_local / "condition_result.json", rec)
                if cond_drive is not None:
                    B.sync_dir_atomic(cond_local, cond_drive)
                results.append(rec)
            return results

        # 3. Single-load optimize=True batch synthesis for all pending runs in this stage
        batch_spec = {
            "base_model_id": str(base_model_id),
            "sentences_path": str(stage_sents_path),
            "device": device,
            "cu_per_hour": float(cu_per_hour),
            "seed": int(seed),
            "optimize": bool(optimize),
            "lang_tag": B.VOXCPM_LANG_TAG,
            "use_lang_tag": True,
            "cfg_value": B.VOXCPM_CFG,
            "inference_timesteps": B.VOXCPM_STEPS,
            "normalize": False,
            "out_results_json": str(out_dir / f"{stage_name}_batch_results.json"),
            "runs": pending_runs,
        }
        spec_path = out_dir / f"{stage_name}_batch_spec.json"
        try:
            if batch_synth_fn is not None:
                B.write_json_atomic(spec_path, batch_spec)
                batch_res = batch_synth_fn(batch_spec)
                if not Path(batch_spec["out_results_json"]).exists():
                    B.write_json_atomic(Path(batch_spec["out_results_json"]), batch_res)
            elif voxcpm_python:
                batch_res = _run_voxcpm_batch_subprocess(voxcpm_python, batch_spec, spec_path)
            else:
                B.write_json_atomic(spec_path, batch_spec)
                batch_res = B.synthesize_voxcpm_batch(batch_spec)
        except Exception as exc:
            err_msg = repr(exc)[:1000]
            B.write_json_atomic(
                out_dir / f"{stage_name}_error.json",
                {"stage": stage_name, "error": err_msg, "traceback": traceback.format_exc()},
            )
            print(f"  [ERROR] Wave 0B {stage_name} batch failed: {err_msg}", flush=True)
            for r in pending_runs:
                rid = r["run_id"]
                cond_local = runs_dir / rid
                cond_drive = (drive_out_dir / "runs" / rid) if drive_out_dir is not None else None
                rec = {
                    "condition": rid,
                    "wave": "wave0b",
                    "stage": stage_name,
                    "eval_split": eval_split,
                    "backend": "voxcpm",
                    "model_id": r["model_id"],
                    "model_tag": r.get("model_tag"),
                    "ref_name": r["ref_name"],
                    "status": "error",
                    "error_stage": "batch_synth",
                    "error": err_msg[:500],
                    "gate_verdict": "ERROR",
                }
                B.write_json_atomic(cond_local / "condition_result.json", rec)
                if cond_drive is not None:
                    B.sync_dir_atomic(cond_local, cond_drive)
                results.append(rec)
            return results

        synth_metas = dict(batch_res.get("runs") or {})
        asr_queue: list[tuple[dict[str, Any], list[dict[str, Any]], Path, Path, Path | None]] = []

        # 4. Score tone gate (+ optional Eval v2) per run with fail-isolation
        for r in pending_runs:
            rid = r["run_id"]
            cond_local = runs_dir / rid
            cond_drive = (drive_out_dir / "runs" / rid) if drive_out_dir is not None else None
            wav_dir = cond_local / "wavs"
            smeta = synth_metas.get(rid) or B.read_json_safe(cond_local / "synth_meta.json") or {}
            try:
                rec = _score_and_record_condition(
                    cond_name=rid,
                    wave="wave0b",
                    stage_label=stage_name,
                    eval_split=eval_split,
                    backend="voxcpm",
                    model_id=r["model_id"],
                    ref_name=r["ref_name"],
                    sentences=stage_sents,
                    sentences_path=stage_sents_path,
                    cand_wav_dir=wav_dir,
                    cond_local=cond_local,
                    ear_dirs=ear_dirs,
                    baseline_csv=baseline_csv,
                    real_parquet=real_parquet,
                    real_dir=real_dir,
                    eval_workers=eval_workers,
                    synth_meta=smeta,
                    extra_fields={
                        "model_tag": r.get("model_tag"),
                        "ablation": r.get("ablation", "ref_screen"),
                        "loudness_tag": r.get("loudness_tag"),
                        "cfg_value": r["params"]["cfg_value"],
                        "inference_timesteps": r["params"]["inference_timesteps"],
                        "use_lang_tag": r["params"]["use_lang_tag"],
                        "lora_weights_path": r.get("lora_weights_path"),
                        "ref_wav": r.get("ref_wav"),
                        "ref_text": r.get("ref_text"),
                    },
                    eval_v2_fn=eval_v2_fn,
                    run_eval_v2_flag=run_eval_v2_flag,
                )
            except Exception as exc:
                rec = {
                    "condition": rid,
                    "wave": "wave0b",
                    "stage": stage_name,
                    "eval_split": eval_split,
                    "backend": "voxcpm",
                    "model_id": r["model_id"],
                    "model_tag": r.get("model_tag"),
                    "ref_name": r["ref_name"],
                    "status": "error",
                    "error_stage": "eval",
                    "error": repr(exc)[:500],
                    "gate_verdict": "ERROR",
                }
                B.write_json_atomic(cond_local / "error.json", {**rec, "traceback": traceback.format_exc()})
                B.write_json_atomic(cond_local / "condition_result.json", rec)

            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)
            results.append(rec)
            if rec.get("status") == "ok":
                asr_queue.append((rec, stage_sents, wav_dir, cond_local, cond_drive))

        # 5. Single-load Griot ASR across newly scored runs in this stage
        if not skip_asr and asr_queue:
            _score_asr_batch_single_load(
                asr_queue,
                device=device,
                griot_dir=griot_dir,
                asr_transcribe_fn=asr_transcribe_fn,
            )

        _ = run_lookup
        return results

    # Stage 1: 14-Ref Screening on SCREEN_10_KS
    stage1_runs = build_wave0b_stage1_runs(
        ref_manifest=ref_manifest,
        base_model_id=base_model_id,
        r3_lora_path=r3_lora_path,
        out_runs_dir=runs_dir,
        models=stage1_models,
    )
    stage1_results = _execute_stage(
        "stage1_14ref",
        stage1_runs,
        screen_sents,
        screen_sents_path,
        "screen_10",
    )
    top_refs = select_top_refs_from_stage1(stage1_results, ref_manifest, top_k=top_refs_k)

    # Stage 2: Hyperparameter & Prompt-Format Ablations on Top-2 Refs (SCREEN_10_KS)
    stage2_runs = build_wave0b_stage2_runs(
        top_refs=top_refs,
        ref_manifest=ref_manifest,
        base_model_id=base_model_id,
        r3_lora_path=r3_lora_path,
        out_runs_dir=runs_dir,
        loudness_cache_dir=loud_cache,
    )
    stage2_results = _execute_stage(
        "stage2_ablations",
        stage2_runs,
        screen_sents,
        screen_sents_path,
        "screen_10",
    )

    # Stage 3: Auto-Promote Top-2 Wave 0B Winners to Locked 30 Sentences + Griot ASR + Ear-Test Export
    stage12_spec_by_id = {r["run_id"]: r for r in (stage1_runs + stage2_runs)}
    stage12_ok = sorted(
        [r for r in (stage1_results + stage2_results) if r.get("status") == "ok"],
        key=_rank_key_wave0,
    )
    stage3_runs: list[dict[str, Any]] = []
    seen_winner_sigs: set[tuple[Any, ...]] = set()
    for win in stage12_ok:
        if len(stage3_runs) >= int(promote_top):
            break
        src_spec = stage12_spec_by_id.get(win["condition"])
        if src_spec is None:
            continue
        sig = (
            src_spec.get("model_tag"),
            src_spec.get("ref_name"),
            src_spec.get("loudness_tag"),
            src_spec["params"]["cfg_value"],
            src_spec["params"]["inference_timesteps"],
            src_spec["params"]["use_lang_tag"],
            src_spec.get("ref_text") or "",
        )
        if sig in seen_winner_sigs:
            continue
        seen_winner_sigs.add(sig)
        rank_i = len(stage3_runs) + 1
        prom_id = f"s3_top{rank_i}_{win['condition']}_full30"
        stage3_runs.append(
            {
                **src_spec,
                "run_id": prom_id,
                "stage": "stage3_full30",
                "ablation": f"promoted_from_{win['condition']}",
                "out_wav_dir": str(runs_dir / prom_id / "wavs"),
                "params": dict(src_spec["params"]),
            }
        )

    stage3_results = _execute_stage(
        "stage3_full30",
        stage3_runs,
        all_sentences,
        Path(sentences_path),
        "locked_30",
    )

    all_results = sorted(stage1_results + stage2_results + stage3_results, key=_rank_key_wave0)
    session_wall = time.perf_counter() - t_session
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wave": "wave0b",
        "base_model_id": str(base_model_id),
        "r3_lora_path": str(r3_lora_path) if r3_lora_path else None,
        "screen_ks": list(screen_ks),
        "top_stage1_refs": [str(r["ref_id"]) for r in top_refs],
        "promoted_stage3_runs": [r["run_id"] for r in stage3_runs],
        "counts": {
            "total": len(all_results),
            "stage1": len(stage1_results),
            "stage2": len(stage2_results),
            "stage3_full30": len(stage3_results),
            "ok": sum(1 for r in all_results if r.get("status") == "ok"),
            "errored": sum(1 for r in all_results if r.get("status") == "error"),
            "skipped": sum(1 for r in all_results if str(r.get("status", "")).startswith("skipped")),
        },
        "compute": {
            "cu_per_hour": float(cu_per_hour),
            "cu_cap": float(cu_cap),
            "cu_spent_before": round(float(cu_spent_before), 4),
            "session_wall_secs": round(session_wall, 2),
            "session_est_cu": B._est_cu(session_wall, cu_per_hour),
            "cumulative_est_cu": round(float(cu_spent_before) + B._est_cu(session_wall, cu_per_hour), 4),
        },
        "stage1_results": sorted(stage1_results, key=_rank_key_wave0),
        "stage2_results": sorted(stage2_results, key=_rank_key_wave0),
        "stage3_results": sorted(stage3_results, key=_rank_key_wave0),
        "conditions": all_results,
    }
    B.write_json_atomic(out_dir / "wave0b_summary.json", summary)
    if drive_out_dir is not None:
        B.copy_file_atomic(out_dir / "wave0b_summary.json", drive_out_dir / "wave0b_summary.json")
    return summary


# ---------------------------------------------------------------------------
# Combined Wave 0 Leaderboard & Markdown Report
# ---------------------------------------------------------------------------
def build_wave0_combined_summary(
    *,
    wave0a_summary: dict[str, Any] | None = None,
    wave0b_summary: dict[str, Any] | None = None,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
) -> dict[str, Any]:
    """Combine Wave 0A + Wave 0B results into a single ranked leaderboard."""
    all_conds: list[dict[str, Any]] = []
    if wave0b_summary:
        all_conds.extend(wave0b_summary.get("conditions") or [])
    if wave0a_summary:
        all_conds.extend(wave0a_summary.get("conditions") or [])

    locked_30 = sorted([r for r in all_conds if r.get("eval_split") == "locked_30"], key=_rank_key_wave0)
    screen_10 = sorted([r for r in all_conds if r.get("eval_split") != "locked_30"], key=_rank_key_wave0)

    for grp in (locked_30, screen_10):
        rank_i = 0
        for r in grp:
            if r.get("status") == "ok":
                rank_i += 1
                r["rank"] = rank_i
            else:
                r["rank"] = None

    est_cu_total = round(
        sum(
            float((s.get("compute") or {}).get("session_est_cu") or 0.0)
            for s in (wave0a_summary, wave0b_summary)
            if s
        ),
        4,
    )
    ok_30 = [r for r in locked_30 if r.get("status") == "ok"]
    passed_30 = [r for r in ok_30 if r.get("gate_passed")]

    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "screen_10_ks": list(SCREEN_10_KS),
        "fante_excluded_ks": list(FANTE_KS),
        "ear_test_clean_asante_ks": list(EAR_TEST_CLEAN_ASANTE_KS),
        "ear_test_legacy_ks": list(EAR_TEST_LEGACY_KS),
        "ear_test_all_ks": list(EAR_TEST_WAVE0_KS),
        "counts": {
            "total": len(all_conds),
            "locked_30_total": len(locked_30),
            "locked_30_ok": len(ok_30),
            "locked_30_gate_pass": len(passed_30),
            "screen_10_total": len(screen_10),
            "screen_10_ok": sum(1 for r in screen_10 if r.get("status") == "ok"),
            "errored": sum(1 for r in all_conds if r.get("status") == "error"),
            "skipped": sum(1 for r in all_conds if str(r.get("status", "")).startswith("skipped")),
        },
        "top_locked_30": ok_30[0]["condition"] if ok_30 else None,
        "top_screen_10": next((r["condition"] for r in screen_10 if r.get("status") == "ok"), None),
        "any_gate_pass": bool(passed_30),
        "compute": {
            "cu_per_hour": float(cu_per_hour),
            "cu_cap": float(cu_cap),
            "combined_session_est_cu": est_cu_total,
        },
        "wave0b_top_refs": (wave0b_summary or {}).get("top_stage1_refs", []),
        "wave0a_promoted": (wave0a_summary or {}).get("promoted_conditions", []),
        "reference_baselines": list(B.REFERENCE_BASELINES),
        "locked_30_leaderboard": locked_30,
        "screen_10_leaderboard": screen_10,
    }


def format_wave0_markdown(summary: dict[str, Any]) -> str:
    """Render unified `wave0_summary.md` leaderboard covering Locked 30 + Screen 10 + Errors."""
    lines = [
        "# Stage 3 Wave 0 — Ghanaian SOTA Probes (0A) & VoxCPM 14-Ref/CFG Sweep (0B)",
        "",
        f"Generated: `{summary['generated_utc']}` | "
        f"Locked-30 OK: `{summary['counts']['locked_30_ok']}/{summary['counts']['locked_30_total']}` "
        f"(Gate PASS: `{summary['counts']['locked_30_gate_pass']}`) | "
        f"Screen-10 OK: `{summary['counts']['screen_10_ok']}/{summary['counts']['screen_10_total']}` | "
        f"Est. CU: `{summary['compute']['combined_session_est_cu']:.3f}` / `{summary['compute']['cu_cap']:.1f}`",
        "",
    ]

    def _render_table(title: str, rows: list[dict[str, Any]]) -> None:
        lines.extend(
            [
                f"## {title}",
                "",
                "| Rank | Condition | Wave | Backend | Ref | `tone_bacc` (mean ± SD) | Median | `unit_r` | `v2 2-cl` | `p` vs bible | Gate | Griot CER | Griot WER | RTF | Est CU |",
                "|---:|---|---|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|",
            ]
        )
        if not rows:
            lines.append("| — | *(none)* | — | — | — | — | — | — | — | — | — | — | — | — | — |")
            lines.append("")
            return
        for r in rows:
            rank_s = str(r["rank"]) if r.get("rank") is not None else "—"
            if r.get("status") == "ok":
                mean_sd = f"{B._fmt_num(r.get('tone_bacc_mean'), '.4f')} ± {B._fmt_num(r.get('tone_bacc_sd'), '.3f')}"
                verdict = f"**{r.get('gate_verdict', 'FAIL')}**"
            else:
                mean_sd = f"`{r.get('status', 'error')}`"
                verdict = f"`{str(r.get('status', 'ERROR')).upper()}`"
            lines.append(
                f"| {rank_s} | `{r['condition']}` | {r.get('wave', '—')} | {r.get('backend', '—')} | "
                f"{r.get('ref_name', '—')} | {mean_sd} | {B._fmt_num(r.get('tone_bacc_median'), '.4f')} | "
                f"{B._fmt_num(r.get('unit_r_mean'), '.4f')} | "
                f"{B._fmt_num(r.get('v2_tone_bacc_2class'), '.4f')} | "
                f"{B._fmt_num(r.get('wilcoxon_p_vs_bible'), '.4g')} | {verdict} | "
                f"{B._fmt_num(r.get('cer_pct'), '.2f', '%')} | {B._fmt_num(r.get('wer_pct'), '.2f', '%')} | "
                f"{B._fmt_num(r.get('rtf'), '.3f')} | {B._fmt_num(r.get('est_cu'), '.3f')} |"
            )
        lines.append("")

    _render_table("Locked 30 WAXAL Sentences Leaderboard (Promoted Winners & Full-30 Runs)", summary["locked_30_leaderboard"])
    _render_table("10-Clip Pure-Asante Screening Leaderboard (`SCREEN_10_KS`, Fante Excluded)", summary["screen_10_leaderboard"])

    failed = [
        r
        for r in (summary["locked_30_leaderboard"] + summary["screen_10_leaderboard"])
        if r.get("status") != "ok"
    ]
    if failed:
        lines.extend(["## Errors / Skipped Runs", ""])
        for r in failed:
            lines.append(f"- **`{r['condition']}`** (`{r.get('status')}`): {r.get('error', 'see error.json')}")
        lines.append("")

    lines.extend(
        [
            "## Ear-Test Bundle",
            "",
            f"- Clean Asante 6: `{list(EAR_TEST_CLEAN_ASANTE_KS)}`",
            f"- Legacy 4: `{list(EAR_TEST_LEGACY_KS)}`",
            f"- Combined exported WAVs: `ear_test_wavs/<k>_<condition>.wav` for `k in {list(EAR_TEST_WAVE0_KS)}`",
            "",
        ]
    )
    return "\n".join(lines)


def combine_wave0_outputs(
    *,
    out_dir: Path,
    drive_out_dir: Path | None = None,
    wave0a_dir: Path | None = None,
    wave0b_dir: Path | None = None,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
) -> dict[str, Any]:
    """Load Wave 0A & 0B summaries, unify ear-test WAVs, and write `wave0_summary.{json,md}`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w0a_dir = Path(wave0a_dir) if wave0a_dir else (out_dir / "wave0a")
    w0b_dir = Path(wave0b_dir) if wave0b_dir else (out_dir / "wave0b")

    w0a_sum = B.read_json_safe(w0a_dir / "wave0a_summary.json")
    w0b_sum = B.read_json_safe(w0b_dir / "wave0b_summary.json")
    if w0a_sum is None and drive_out_dir is not None:
        w0a_sum = B.read_json_safe(Path(drive_out_dir) / "wave0a" / "wave0a_summary.json")
    if w0b_sum is None and drive_out_dir is not None:
        w0b_sum = B.read_json_safe(Path(drive_out_dir) / "wave0b" / "wave0b_summary.json")

    combined = build_wave0_combined_summary(
        wave0a_summary=w0a_sum,
        wave0b_summary=w0b_sum,
        cu_per_hour=cu_per_hour,
        cu_cap=cu_cap,
    )
    md = format_wave0_markdown(combined)
    B.write_json_atomic(out_dir / "wave0_summary.json", combined)
    B.write_text_atomic(out_dir / "wave0_summary.md", md)

    # Consolidate ear-test WAVs into unified ear_test_wavs/
    ear_local = out_dir / "ear_test_wavs"
    ear_local.mkdir(parents=True, exist_ok=True)
    for src_ear in (w0b_dir / "ear_test_wavs", w0a_dir / "ear_test_wavs"):
        if src_ear.is_dir():
            B.sync_dir_atomic(src_ear, ear_local)

    if drive_out_dir is not None:
        d_out = Path(drive_out_dir)
        d_out.mkdir(parents=True, exist_ok=True)
        B.copy_file_atomic(out_dir / "wave0_summary.json", d_out / "wave0_summary.json")
        B.copy_file_atomic(out_dir / "wave0_summary.md", d_out / "wave0_summary.md")
        B.sync_dir_atomic(ear_local, d_out / "ear_test_wavs")
    return combined


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. prepare-refs
    pr = sub.add_parser("prepare-refs", help="Build & cache the 14-ref Wave 0B manifest (+ bible extra ref)")
    pr.add_argument("--out-dir", required=True, help="Directory to store cached ref WAVs, TXTs, and ref_manifest.json")
    pr.add_argument("--target-rms-dbfs", type=float, default=WAVE0B_STAGE1_TARGET_DBFS)
    pr.add_argument("--waxal-twi-parquet", default=None)
    pr.add_argument("--prompts-parquet", default=None)
    pr.add_argument("--speaker17-wav", default=None)
    pr.add_argument("--native-asante-wav", default=None)
    pr.add_argument("--native-asante-txt", default=None)
    pr.add_argument("--bible-wav", default=None)
    pr.add_argument("--bible-txt", default=None)
    pr.add_argument("--waxal-s4-wav", default=None)
    pr.add_argument("--waxal-s4-txt", default=None)
    pr.add_argument("--no-network", action="store_true")

    # 2. wave0a-worker
    w = sub.add_parser("wave0a-worker", help="Synthesize one Wave 0A model inside its isolated backend venv")
    w.add_argument("--spec", required=True)
    w.add_argument("--sentences", required=True)
    w.add_argument("--out-wav-dir", required=True)
    w.add_argument("--device", default="cuda")
    w.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    w.add_argument("--seed", type=int, default=0)

    # 3. run-wave0b
    wb = sub.add_parser("run-wave0b", help="Run Wave 0B VoxCPM 14-ref + CFG/steps/loudness/tag sweep")
    wb.add_argument("--ref-manifest", required=True, help="Path to ref_manifest.json from prepare-refs")
    wb.add_argument("--out", required=True)
    wb.add_argument("--drive-out", default=None)
    wb.add_argument("--base-model", default=B.VOXCPM_MODEL_ID)
    wb.add_argument("--r3-lora-path", default=None, help="Path to Round 3 step_0000750 / model_best LoRA dir")
    wb.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    wb.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV))
    wb.add_argument("--real-parquet", default=None)
    wb.add_argument("--real-dir", default=None)
    wb.add_argument("--stage1-models", default="r3_s750,zs_72k")
    wb.add_argument("--top-refs", type=int, default=2)
    wb.add_argument("--promote-top", type=int, default=2)
    wb.add_argument("--voxcpm-python", default=None)
    wb.add_argument("--device", default=None)
    wb.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=True)
    wb.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    wb.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    wb.add_argument("--cu-spent-before", type=float, default=0.0)
    wb.add_argument("--seed", type=int, default=0)
    wb.add_argument("--workers", type=int, default=2)
    wb.add_argument("--griot-dir", default=None)
    wb.add_argument("--skip-asr", action="store_true")
    wb.add_argument("--skip-eval-v2", action="store_true")
    wb.add_argument("--force-rerun", action="store_true")

    # 4. run-wave0a
    wa = sub.add_parser("run-wave0a", help="Run Wave 0A 6 untested Ghanaian SOTA zero-shot probes")
    wa.add_argument("--out", required=True)
    wa.add_argument("--drive-out", default=None)
    wa.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    wa.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV))
    wa.add_argument("--real-parquet", default=None)
    wa.add_argument("--real-dir", default=None)
    wa.add_argument("--waxal-s4-wav", required=True)
    wa.add_argument("--waxal-s4-txt", required=True)
    wa.add_argument("--models", nargs="+", default=None, choices=list(WAVE0A_ADAPTER_NAMES))
    wa.add_argument("--full-30", action="store_true", help="Run directly on locked 30 sentences instead of SCREEN_10_KS")
    wa.add_argument("--promote-top", type=int, default=2, help="Auto-promote top-N screen winners to locked 30")
    wa.add_argument("--hypa-4bit", action="store_true", help="Load Hypa-Orpheus 3B in 4-bit NF4")
    wa.add_argument("--voxcpm2-python", default=None)
    wa.add_argument("--omnivoice-python", default=None)
    wa.add_argument("--audiodit-python", default=None)
    wa.add_argument("--hypa-orpheus-python", default=None)
    wa.add_argument("--ghana-voice-python", default=None)
    wa.add_argument("--zipvoice-python", default=None)
    wa.add_argument("--device", default=None)
    wa.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    wa.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    wa.add_argument("--cu-spent-before", type=float, default=0.0)
    wa.add_argument("--seed", type=int, default=0)
    wa.add_argument("--workers", type=int, default=2)
    wa.add_argument("--griot-dir", default=None)
    wa.add_argument("--skip-asr", action="store_true")
    wa.add_argument("--skip-eval-v2", action="store_true")
    wa.add_argument("--force-rerun", action="store_true")

    # 5. combine
    cb = sub.add_parser("combine", help="Combine Wave 0B + Wave 0A outputs into unified leaderboard & ear-test bundle")
    cb.add_argument("--out", required=True)
    cb.add_argument("--drive-out", default=None)
    cb.add_argument("--wave0a-dir", default=None)
    cb.add_argument("--wave0b-dir", default=None)
    cb.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    cb.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "prepare-refs":
        manifest = build_wave0b_ref_manifest(
            out_dir=Path(args.out_dir),
            target_rms_dbfs=args.target_rms_dbfs,
            waxal_twi_parquet=Path(args.waxal_twi_parquet) if args.waxal_twi_parquet else None,
            prompts_parquet=Path(args.prompts_parquet) if args.prompts_parquet else None,
            speaker17_wav=Path(args.speaker17_wav) if args.speaker17_wav else None,
            native_asante_wav=Path(args.native_asante_wav) if args.native_asante_wav else None,
            native_asante_txt=Path(args.native_asante_txt) if args.native_asante_txt else None,
            bible_wav=Path(args.bible_wav) if args.bible_wav else None,
            bible_txt=Path(args.bible_txt) if args.bible_txt else None,
            waxal_s4_wav=Path(args.waxal_s4_wav) if args.waxal_s4_wav else None,
            waxal_s4_txt=Path(args.waxal_s4_txt) if args.waxal_s4_txt else None,
            allow_network=not args.no_network,
        )
        print(
            json.dumps(
                {
                    "n_refs": manifest["n_refs"],
                    "ref_ids": [r["ref_id"] for r in manifest["refs"]],
                    "extra_refs": list((manifest.get("extra_refs") or {}).keys()),
                    "warnings": manifest["warnings"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.cmd == "wave0a-worker":
        cond = B.ConditionSpec.from_dict(json.loads(Path(args.spec).read_text(encoding="utf-8")))
        sentences = B.load_sentences(Path(args.sentences))
        fn = WAVE0A_SYNTHESIZERS.get(cond.backend)
        if fn is None:
            raise SystemExit(f"error: unknown Wave 0A backend {cond.backend!r}")
        fn(
            cond=cond,
            sentences=sentences,
            out_wav_dir=Path(args.out_wav_dir),
            device=args.device,
            cu_per_hour=args.cu_per_hour,
            seed=args.seed,
        )
        return 0

    if args.cmd == "run-wave0b":
        device = args.device or ("cuda" if B._gpu_info()[1] else "cpu")
        manifest = json.loads(Path(args.ref_manifest).read_text(encoding="utf-8"))
        models = tuple(m.strip() for m in str(args.stage1_models).split(",") if m.strip())
        summary = run_wave0b_sweep(
            ref_manifest=manifest,
            base_model_id=args.base_model,
            r3_lora_path=Path(args.r3_lora_path) if args.r3_lora_path else None,
            sentences_path=Path(args.sentences),
            out_dir=Path(args.out),
            drive_out_dir=Path(args.drive_out) if args.drive_out else None,
            baseline_csv=Path(args.baseline_csv),
            real_parquet=Path(args.real_parquet) if args.real_parquet else None,
            real_dir=Path(args.real_dir) if args.real_dir else None,
            stage1_models=models,
            top_refs_k=args.top_refs,
            promote_top=args.promote_top,
            voxcpm_python=args.voxcpm_python,
            device=device,
            optimize=args.optimize,
            cu_per_hour=args.cu_per_hour,
            cu_cap=args.cu_cap,
            cu_spent_before=args.cu_spent_before,
            seed=args.seed,
            eval_workers=args.workers,
            force_rerun=args.force_rerun,
            griot_dir=args.griot_dir,
            skip_asr=args.skip_asr,
            run_eval_v2_flag=not args.skip_eval_v2,
        )
        print(
            f"\nWave 0B complete: {summary['counts']} | top refs={summary['top_stage1_refs']} | "
            f"promoted={summary['promoted_stage3_runs']}",
            flush=True,
        )
        return 0

    if args.cmd == "run-wave0a":
        device = args.device or ("cuda" if B._gpu_info()[1] else "cpu")
        conds = build_wave0a_conditions(
            waxal_s4_wav=Path(args.waxal_s4_wav),
            waxal_s4_txt=Path(args.waxal_s4_txt),
            only_models=args.models,
            hypa_load_in_4bit=args.hypa_4bit,
        )
        backend_pythons = {
            k: v
            for k, v in (
                ("voxcpm2_ghana", args.voxcpm2_python),
                ("omnivoice_ghana", args.omnivoice_python),
                ("audiodit_twi_prompted", args.audiodit_python),
                ("hypa_orpheus_ext", args.hypa_orpheus_python),
                ("ghana_voice_asante", args.ghana_voice_python),
                ("ghana_fast_voice_base", args.zipvoice_python),
            )
            if v
        }
        summary = run_wave0a_probes(
            conditions=conds,
            sentences_path=Path(args.sentences),
            out_dir=Path(args.out),
            drive_out_dir=Path(args.drive_out) if args.drive_out else None,
            baseline_csv=Path(args.baseline_csv),
            real_parquet=Path(args.real_parquet) if args.real_parquet else None,
            real_dir=Path(args.real_dir) if args.real_dir else None,
            full_30=args.full_30,
            promote_top=args.promote_top,
            device=device,
            cu_per_hour=args.cu_per_hour,
            cu_cap=args.cu_cap,
            cu_spent_before=args.cu_spent_before,
            seed=args.seed,
            eval_workers=args.workers,
            force_rerun=args.force_rerun,
            backend_pythons=backend_pythons,
            griot_dir=args.griot_dir,
            skip_asr=args.skip_asr,
            run_eval_v2_flag=not args.skip_eval_v2,
        )
        print(
            f"\nWave 0A complete: {summary['counts']} | promoted={summary['promoted_conditions']}",
            flush=True,
        )
        return 0

    # cmd == "combine"
    combined = combine_wave0_outputs(
        out_dir=Path(args.out),
        drive_out_dir=Path(args.drive_out) if args.drive_out else None,
        wave0a_dir=Path(args.wave0a_dir) if args.wave0a_dir else None,
        wave0b_dir=Path(args.wave0b_dir) if args.wave0b_dir else None,
        cu_per_hour=args.cu_per_hour,
        cu_cap=args.cu_cap,
    )
    print("\n" + format_wave0_markdown(combined), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
