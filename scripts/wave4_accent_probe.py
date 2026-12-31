#!/usr/bin/env python3
"""Stage 3 Wave 4 Step 4.0 — Controlled Accent-Isolation Probe (Arm 0 vs Arm A vs Arm B).

Implements the apples-to-apples Step 4.0 Accent-Isolation Probe without modifying any
frozen Wave 2/3 script:

  - **Arm 0 (0-Train-CU Control):** Base untoned `ghananlpcommunity/omnivoice-ghana`
    `checkpoint-45000` (`strip_surface_tones` on `ref_text`, Eval-30, and CF-40).
  - **Arm A (OmniVoice Atomic-Tone Fix):** `checkpoint-45000` + 3 clean atomic tokens
    (`<|H|>`=151676, `<|L|>`=151677 as `extra_special_tokens`, `Ɔ`=151678 as non-special
    `AddedToken`; vocab `151676->151679`), deterministic embedding init (`Ɔ` copied from
    `ɔ` id 145347; `<|H|>`/`<|L|>` antipodal `±0.10 * mean_norm * u`), Full SFT (100%
    unfrozen `embed_tokens` + `audio_embeddings` + `audio_heads` + 28 LLM layers),
    `RuleDurationEstimator` atomic-tag stripping patch, and strict automated tokenizer
    invariants (0 split-byte tokens, 0 mid-word `Mn` splits, 0 European-accented vowels,
    100% roundtrip + `ref_text` parity).
  - **Arm B (Char-Level Toned F5-TTS):** `F5TTS_v1_Base` warm-started from `f5_r1`
    (`model_backup_a.pt`) with +2 non-combining post-TBU Chao tone bars (`˥` U+02E5 /
    `˩` U+02E9) via `train_tts_f5.py --vocab-from --grow-vocab`, trained on the exact
    same 21.3 h leak-excluded 24 kHz slice (`10.48 h` cached `waxal_twi` + `10.8 h` /
    4 shards `ghanaopenai/new-twi-tts-aligned-ipa` `qc_pass=True`).
  - **Unified Step 4.0 Summarizer & Matched 7-Clip Ear-Check Exporter:** Aggregates
    Eval-30 + CF-40 + Wave 4 Accent Gate across Arm 0, Arm A, Arm B (and optional
    `vrpo_s300` reference), exports matched 7 ear-check WAVs (`k011, k100, k106, k124,
    k172, k182, k189`) for every arm, and outputs the Step 4.0 Decision Gate verdict.

CLI subcommands:
  prepare-atomic-init-ckpt  Add 3 atomic tokens, audit Eval-30/CF-40/ref, resize & init checkpoint
  audit-tokenizer           Run strict automated Arm A tokenizer invariant check on Eval-30/CF-40
  prepare-shared-data       Prepare 21.3 h leak-excluded V3-toned manifests for Arm A & Arm B
  rewrite-atomic-shards     Rewrite cached OmniVoice Higgs token shards to atomic `<|H|>/<|L|>`
  build-arm-a-config        Emit validated Arm A Full-SFT `train_config.json` & `data_config.json`
  build-arm-b-commands      Emit & verify Arm B `train_tts_f5.py` prepare/train CLI commands
  synth-omnivoice-arm       Run Arm 0 (untoned) or Arm A (atomic) single-load OmniVoice eval synth
  synth-f5-arm              Run Arm B (Chao-toned) F5-TTS eval synth (Eval-30 / CF-40)
  summarize-step40          Aggregate Arm 0 / Arm A / Arm B metrics + export 7 ear-check WAVs/arm

All heavy ML imports (`torch`, `transformers`, `omnivoice`, `f5_tts`, `pyarrow`) are lazy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_tts_f5 as F5  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402


# ---------------------------------------------------------------------------
# Constants: Atomic-Tone & Chao-Tone Inventory, Token IDs, Data & Eval Locks
# ---------------------------------------------------------------------------
ATOMIC_H: str = "<|H|>"
ATOMIC_L: str = "<|L|>"
ATOMIC_OPEN_O_UPPER: str = "Ɔ"  # U+0186

CHAO_H: str = "˥"  # U+02E5 MODIFIER LETTER EXTRA-HIGH TONE BAR (non-combining, Sk)
CHAO_L: str = "˩"  # U+02E9 MODIFIER LETTER EXTRA-LOW TONE BAR (non-combining, Sk)

WAVE4_TONE_STYLES: tuple[str, ...] = ("untoned", "unicode", "ascii", "atomic", "chao")

OMNIVOICE_BASE_REPO: str = "ghananlpcommunity/omnivoice-ghana"
OMNIVOICE_BASE_SUBFOLDER: str = "checkpoint-45000"
OMNIVOICE_BASE_VOCAB_SIZE: int = 151676
ARM_A_VOCAB_SIZE: int = 151679
ARM_A_TOKEN_IDS: dict[str, int] = {
    ATOMIC_H: 151676,
    ATOMIC_L: 151677,
    ATOMIC_OPEN_O_UPPER: 151678,
}
OMNIVOICE_LOWER_OPEN_O_ID: int = 145347  # lowercase 'ɔ' in checkpoint-45000 Qwen2Tokenizer
OMNIVOICE_CONTROL_TOKENS: tuple[str, ...] = (
    "<|denoise|>",
    "<|lang_start|>",
    "<|lang_end|>",
    "<|instruct_start|>",
    "<|instruct_end|>",
    "<|text_start|>",
    "<|text_end|>",
)

# European-accented precomposed Latin vowels that MUST NEVER appear in Arm A atomic tokens
EUROPEAN_ACCENTED_VOWELS: frozenset[str] = frozenset(
    "áàâäãåéèêëíìîïóòôöõúùûüÁÀÂÄÃÅÉÈÊËÍÌÎÏÓÒÔÖÕÚÙÛÜ"
)

# Matched 7 ear-check prompt IDs (identical to Stage 3.0 / 3.1 / 3.2b / 3.2c)
EAR_CHECK_KS: tuple[int, ...] = (11, 100, 106, 124, 172, 182, 189)

# Shared 21.3 h Step 4.0 data slice: 4 train shards of ghanaopenai/new-twi-tts-aligned-ipa
JW_TWI_REPO: str = "ghanaopenai/new-twi-tts-aligned-ipa"
JW_TWI_4_SHARDS: tuple[str, ...] = (
    "data/train-00000-of-00054.parquet",
    "data/train-00001-of-00054.parquet",
    "data/train-00002-of-00054.parquet",
    "data/train-00003-of-00054.parquet",
)
EXCLUDED_WAXAL_REF_IDS: frozenset[str] = frozenset({"twi_898", "twi_50", "twi_968"})

DEFAULT_EVAL30_PATH: Path = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_EVAL220_PATH: Path = REPO_ROOT / "scripts" / "synth_exclude" / "twi_tts_eval_220.tsv"
DEFAULT_CF40_PATH: Path = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"

# Arm A Full SFT locked defaults (from backbone-and-tokenizer-spec)
ARM_A_TRAIN_DEFAULTS: dict[str, Any] = {
    "use_lora": False,
    "steps": 400,
    "save_steps": 200,
    "eval_steps": 200,
    "keep_last_n_checkpoints": 2,
    "learning_rate": 1.5e-5,
    "lr_scheduler_type": "cosine",
    "warmup_type": "ratio",
    "warmup_ratio": 0.08,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "batch_tokens": 8192,
    "gradient_accumulation_steps": 1,
    "mixed_precision": "bf16",
    "allow_tf32": True,
    "attn_implementation": "sdpa",
    "seed": 42,
    "language_ratio": 0.8,
    "drop_cond_ratio": 0.1,
    "prompt_ratio_range": [0.0, 0.3],
    "mask_ratio_range": [0.0, 1.0],
    "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2],
}

# Step 4.0 Decision Gate thresholds
DECISION_THRESHOLDS: dict[str, float] = {
    "native_accent_pass": 0.70,
    "arm_a_cf40_flip_min": 0.75,
    "arm_b_cf40_flip_min": 0.70,
    "accent_improvement_margin": 0.10,
}

_ATOMIC_TAG_RE = re.compile(r"<\|[HL]\|>")
_CHAO_TAG_RE = re.compile(r"[˥˩]")
_ASCII_TAG_RE = re.compile(r":!?[HL]")
_BYTE_FALLBACK_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


# ---------------------------------------------------------------------------
# Atomic I/O Helpers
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


def copy_file_atomic(src: Path | str, dst: Path | str) -> Path:
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f"{dst_p.name}.tmp.{os.getpid()}")
    shutil.copy2(src_p, tmp)
    os.replace(tmp, dst_p)
    return dst_p


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_hf_audio_to_f32(
    audio_obj: Any,
    target_sr: int = 16000,
) -> tuple[np.ndarray, float]:
    """Decode a HuggingFace `datasets` Audio item (or raw bytes/path) to mono float32 at
    `target_sr` Hz and return `(wav_f32, duration_seconds)`.

    Handles:
      (a) decoded `datasets` Audio dicts `{"array": ndarray, "sampling_rate": sr, ...}`
          even when `"path"` is a non-existent relative filename (e.g. streaming LibriSpeech);
      (b) dicts with `"bytes"` or an existing local `"path"` (and raw bytes/str/Path) via
          `soundfile` / `train_tts_f5.decode_and_resample_audio`;
      (c) `torchcodec` `AudioDecoder` / objects exposing `.get_all_samples()` in `datasets>=4`.
    """
    from scipy.signal import resample_poly

    def _finalize(arr_in: Any, sr_in: int, *, channel_first: bool = False) -> tuple[np.ndarray, float]:
        if hasattr(arr_in, "detach"):
            arr_in = arr_in.detach().cpu().numpy()
        arr = np.asarray(arr_in, dtype=np.float32)
        if arr.ndim == 2:
            if channel_first:
                axis = 0 if arr.shape[0] <= arr.shape[1] else 1
            else:
                axis = 1 if (arr.shape[1] <= 8 and arr.shape[0] >= arr.shape[1]) else 0
            arr = arr.mean(axis=axis).astype(np.float32)
        elif arr.ndim > 2:
            arr = arr.reshape(-1).astype(np.float32)
        else:
            arr = arr.reshape(-1).astype(np.float32)
        sr_int = int(sr_in)
        if len(arr) == 0 or sr_int <= 0:
            raise ValueError(f"Empty or invalid audio (frames={len(arr)}, sr={sr_int})")
        dur = float(len(arr) / sr_int)
        tgt = int(target_sr)
        if sr_int != tgt:
            g = math.gcd(sr_int, tgt)
            arr = resample_poly(arr.astype(np.float64), tgt // g, sr_int // g).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32), dur

    # (c) torchcodec AudioDecoder or callable .get_all_samples() (datasets>=4)
    get_samples = getattr(audio_obj, "get_all_samples", None)
    if callable(get_samples):
        samples = get_samples()
        data = getattr(samples, "data", None)
        sr_val = getattr(samples, "sample_rate", None)
        if sr_val is None:
            sr_val = getattr(samples, "sampling_rate", None)
        if data is None or sr_val is None:
            raise ValueError(f"get_all_samples() returned object missing data/sample_rate: {type(samples)!r}")
        return _finalize(data, int(sr_val), channel_first=True)

    # (a) / (b) HuggingFace Audio dict
    if isinstance(audio_obj, Mapping):
        if audio_obj.get("array") is not None and audio_obj.get("sampling_rate") is not None:
            return _finalize(audio_obj["array"], int(audio_obj["sampling_rate"]), channel_first=False)
        if audio_obj.get("bytes"):
            return F5.decode_and_resample_audio({"bytes": audio_obj["bytes"]}, target_sr=int(target_sr))
        if audio_obj.get("path"):
            p = Path(str(audio_obj["path"]))
            if not p.is_file():
                raise FileNotFoundError(
                    f"HF audio dict has non-existent path {audio_obj['path']!r} and no 'array' or 'bytes'"
                )
            return F5.decode_and_resample_audio({"path": str(p)}, target_sr=int(target_sr))
        raise ValueError(f"Unsupported HF audio dict keys: {sorted(audio_obj.keys())}")

    # Fallback: raw bytes, bytearray, memoryview, str, or Path
    return F5.decode_and_resample_audio(audio_obj, target_sr=int(target_sr))


# ---------------------------------------------------------------------------
# 1. Atomic-Tone & Chao-Tone Notation Conversion & Parity Validation
# ---------------------------------------------------------------------------
def strip_wave4_tones(text: str) -> str:
    """Deterministically strip atomic `<|H|>/<|L|>`, Chao `˥/˩`, ASCII `:H/:L/:!H`, and
    Unicode combining acute/grave/downstep marks, returning clean NFC untoned Akan text."""
    s = str(text or "")
    s = _ATOMIC_TAG_RE.sub("", s)
    s = _CHAO_TAG_RE.sub("", s)
    s = _ASCII_TAG_RE.sub("", s)
    s = s.replace(W2.DOWNSTEP_SIGN, "")
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if ch not in W2.TONE_COMBINING_MARKS)
    return unicodedata.normalize("NFC", stripped)


def normalize_for_match_wave4(text: str) -> str:
    """Leakage-matching normalizer that strips `<|H|>/<|L|>` and Chao `˥/˩` BEFORE regex
    punctuation replacement so toned words are never split mid-word."""
    return F5.normalize_for_match(strip_wave4_tones(text))


def _extract_wave4_tbu_tones(toned_text: str) -> tuple[str, list[str | None], str]:
    """Parse unicode, ascii, atomic (`<|H|>/<|L|>`), or chao (`˥/˩`) toned text into
    `(base_untoned_text, tones_per_tbu, detected_style)`. Downstep `!H` maps to `H`."""
    raw = str(toned_text or "")
    has_atomic = bool(_ATOMIC_TAG_RE.search(raw))
    has_chao = bool(_CHAO_TAG_RE.search(raw))

    if has_atomic:
        base_chars: list[str] = []
        tone_by_base_idx: dict[int, str] = {}
        i = 0
        while i < len(raw):
            if raw.startswith(ATOMIC_H, i):
                if base_chars:
                    tone_by_base_idx[len(base_chars) - 1] = "H"
                i += len(ATOMIC_H)
            elif raw.startswith(ATOMIC_L, i):
                if base_chars:
                    tone_by_base_idx[len(base_chars) - 1] = "L"
                i += len(ATOMIC_L)
            else:
                base_chars.append(raw[i])
                i += 1
        base_text = unicodedata.normalize("NFC", "".join(base_chars))
        tbu_pos = W2.find_akan_tbu_positions(base_text)
        tones = [tone_by_base_idx.get(p) for p in tbu_pos]
        return base_text, tones, "atomic"

    if has_chao:
        base_chars = []
        tone_by_base_idx = {}
        for ch in raw:
            if ch == CHAO_H:
                if base_chars:
                    tone_by_base_idx[len(base_chars) - 1] = "H"
            elif ch == CHAO_L:
                if base_chars:
                    tone_by_base_idx[len(base_chars) - 1] = "L"
            else:
                base_chars.append(ch)
        base_text = unicodedata.normalize("NFC", "".join(base_chars))
        tbu_pos = W2.find_akan_tbu_positions(base_text)
        tones = [tone_by_base_idx.get(p) for p in tbu_pos]
        return base_text, tones, "chao"

    # Delegate Unicode / ASCII / untoned extraction to wave2_toned_tts
    info = W2.extract_surface_tones(W2.strip_downstep_markers(raw))
    base_text = unicodedata.normalize("NFC", str(info["base_text"]))
    raw_tones = info.get("tbu_tones") if "tbu_tones" in info else (info.get("tones") or [])
    tones = [("H" if t == "!H" else t) for t in raw_tones]
    return base_text, tones, str(info.get("detected_style") or "none")


def apply_wave4_tones(
    base_text: str,
    tones: Sequence[str | None],
    *,
    style: str,
    strict: bool = False,
) -> str:
    """Apply 2-class (`H`/`L`) tones to `base_text` in `untoned`, `unicode`, `ascii`, `atomic`, or `chao`."""
    if style not in WAVE4_TONE_STYLES:
        raise ValueError(f"Unsupported Wave 4 tone style {style!r}; valid={WAVE4_TONE_STYLES}")
    clean_base = strip_wave4_tones(base_text)
    if style == "untoned":
        return clean_base

    norm_tones: list[str | None] = []
    for t in tones:
        if t is None:
            norm_tones.append(None)
        elif t in ("H", "!H"):
            norm_tones.append("H")
        elif t == "L":
            norm_tones.append("L")
        else:
            raise ValueError(f"Invalid tone label {t!r}; expected H/L/!H/None")

    if style in ("unicode", "ascii"):
        return W2.apply_surface_tones(clean_base, norm_tones, style=style, strict=strict)

    tbu_positions = W2.find_akan_tbu_positions(clean_base)
    if strict and len(norm_tones) != len(tbu_positions):
        raise ValueError(
            f"Tone count ({len(norm_tones)}) != Akan TBU count ({len(tbu_positions)}) in {clean_base!r}"
        )
    pos_to_tone = {pos: tone for pos, tone in zip(tbu_positions, norm_tones) if tone is not None}
    h_tok = ATOMIC_H if style == "atomic" else CHAO_H
    l_tok = ATOMIC_L if style == "atomic" else CHAO_L

    out: list[str] = []
    for idx, ch in enumerate(clean_base):
        out.append(ch)
        tone = pos_to_tone.get(idx)
        if tone == "H":
            out.append(h_tok)
        elif tone == "L":
            out.append(l_tok)
    return "".join(out)


def convert_tone_notation_wave4(toned_text: str, target_style: str) -> str:
    """Convert any Akan toned string (`unicode`, `ascii`, `atomic`, `chao`) into `target_style`."""
    if target_style not in WAVE4_TONE_STYLES:
        raise ValueError(f"Unsupported target_style {target_style!r}; valid={WAVE4_TONE_STYLES}")
    base_text, tones, _ = _extract_wave4_tbu_tones(toned_text)
    return apply_wave4_tones(base_text, tones, style=target_style, strict=False)


def validate_ref_text_parity(ref_text: str, arm: str) -> dict[str, Any]:
    """Enforce strict `ref_text` notation parity for each Step 4.0 arm (`arm0`, `arm_a`, `arm_b`)."""
    txt = str(ref_text or "").strip()
    if not txt:
        raise ValueError(f"Empty ref_text for {arm!r}")

    has_atomic = bool(_ATOMIC_TAG_RE.search(txt))
    has_chao = bool(_CHAO_TAG_RE.search(txt))
    nfd = unicodedata.normalize("NFD", txt)
    has_combining = any(ch in W2.TONE_COMBINING_MARKS for ch in nfd)
    has_euro = any(ch in EUROPEAN_ACCENTED_VOWELS for ch in txt)

    if arm == "arm0":
        if has_atomic or has_chao or has_combining or has_euro:
            raise ValueError(
                f"Arm 0 ref_text must be strictly untoned (atomic={has_atomic}, chao={has_chao}, "
                f"combining={has_combining}, euro={has_euro}): {txt!r}"
            )
        return {"arm": "arm0", "style": "untoned", "ok": True, "untoned_text": txt}

    if arm == "arm_a":
        if not has_atomic or has_chao or has_combining or has_euro:
            raise ValueError(
                f"Arm A ref_text must use atomic <|H|>/<|L|> with zero combining/Chao/European vowels: {txt!r}"
            )
        return {"arm": "arm_a", "style": "atomic", "ok": True, "untoned_text": strip_wave4_tones(txt)}

    if arm == "arm_b":
        if not has_chao or has_atomic or has_combining or has_euro:
            raise ValueError(
                f"Arm B ref_text must use Chao ˥/˩ with zero combining/atomic/European vowels: {txt!r}"
            )
        if not F5.is_latin_text(txt):
            raise ValueError(f"Arm B ref_text failed F5.is_latin_text(): {txt!r}")
        if F5.fold_map([CHAO_H, CHAO_L], set()):
            raise RuntimeError("F5.fold_map unexpectedly folded Chao tone bars!")
        return {"arm": "arm_b", "style": "chao", "ok": True, "untoned_text": strip_wave4_tones(txt)}

    raise ValueError(f"Unknown Step 4.0 arm {arm!r}; expected 'arm0', 'arm_a', or 'arm_b'")


# ---------------------------------------------------------------------------
# 2. Arm A OmniVoice Tokenizer Registration, Automated Audit & Embedding Resize
# ---------------------------------------------------------------------------
def _make_non_special_added_token(token: str) -> Any:
    try:
        from transformers import AddedToken

        return AddedToken(
            token,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=False,
        )
    except ImportError:
        return token


def register_arm_a_atomic_tokens(
    tokenizer: Any,
    *,
    expected_base_vocab_size: int | None = OMNIVOICE_BASE_VOCAB_SIZE,
) -> Any:
    """Register `<|H|>`, `<|L|>` as preserved special tokens and `Ɔ` as non-special `AddedToken`.

    Guards against the `transformers 5.x` footgun where `add_special_tokens` overwrites
    OmniVoice's 7 control tokens (`<|denoise|>`..`<|text_end|>`) unless
    `replace_extra_special_tokens=False` is passed.
    """
    base_len = len(tokenizer)
    if expected_base_vocab_size is not None and base_len not in (
        expected_base_vocab_size,
        expected_base_vocab_size + 3,
    ):
        raise ValueError(
            f"Unexpected base tokenizer length {base_len} (expected {expected_base_vocab_size})"
        )

    vocab = tokenizer.get_vocab()
    specials_to_add = [t for t in (ATOMIC_H, ATOMIC_L) if t not in vocab]
    if specials_to_add:
        sig = inspect.signature(tokenizer.add_special_tokens)
        if "replace_extra_special_tokens" in sig.parameters:
            tokenizer.add_special_tokens(
                {"extra_special_tokens": specials_to_add},
                replace_extra_special_tokens=False,
            )
        elif "replace_additional_special_tokens" in sig.parameters:
            tokenizer.add_special_tokens(
                {"additional_special_tokens": specials_to_add},
                replace_additional_special_tokens=False,
            )
        else:
            existing = list(getattr(tokenizer, "additional_special_tokens", []))
            tokenizer.add_special_tokens({"additional_special_tokens": existing + specials_to_add})

    if ATOMIC_OPEN_O_UPPER not in tokenizer.get_vocab():
        tokenizer.add_tokens([_make_non_special_added_token(ATOMIC_OPEN_O_UPPER)])

    # Post-conditions
    expected_final = (expected_base_vocab_size + 3) if expected_base_vocab_size is not None else (
        base_len if all(t in vocab for t in (ATOMIC_H, ATOMIC_L, ATOMIC_OPEN_O_UPPER)) else base_len + 3
    )
    assert len(tokenizer) == expected_final, f"Expected vocab len {expected_final}, got {len(tokenizer)}"

    if expected_base_vocab_size == OMNIVOICE_BASE_VOCAB_SIZE:
        for tok, expected_id in ARM_A_TOKEN_IDS.items():
            actual_id = int(tokenizer.convert_tokens_to_ids(tok))
            assert actual_id == expected_id, f"Token {tok!r} expected ID {expected_id}, got {actual_id}"

    all_specials = set(getattr(tokenizer, "all_special_tokens", []))
    for ctrl in (*OMNIVOICE_CONTROL_TOKENS, ATOMIC_H, ATOMIC_L):
        assert ctrl in all_specials, f"Lost required OmniVoice special token: {ctrl!r}"
    assert ATOMIC_OPEN_O_UPPER not in all_specials, "Uppercase Ɔ MUST be non-special (special=False)"

    return tokenizer


def _is_split_byte_token(tok_str: str, decoded_piece: str) -> bool:
    if "\ufffd" in decoded_piece:
        return True
    if _BYTE_FALLBACK_TOKEN_RE.match(tok_str):
        return True
    return False


def assert_arm_a_tokenizer_invariants(
    tokenizer: Any,
    atomic_texts: Sequence[str],
    *,
    ref_text_atomic: str | None = None,
    label: str = "eval30+cf40",
) -> dict[str, Any]:
    """Strict automated Arm A tokenizer gate:
      - 0 split-byte tokens
      - 0 mid-word `Mn` combining-mark splits
      - 0 European-accented vowels
      - 100% exact roundtrip (`decode(ids, skip_special_tokens=True) == untoned` preserving `Ɔ`)
      - Single-token encoding of `<|H|>`, `<|L|>`, and `Ɔ`
      - Optional `ref_text` parity verification
    """
    h_id = int(tokenizer.convert_tokens_to_ids(ATOMIC_H))
    l_id = int(tokenizer.convert_tokens_to_ids(ATOMIC_L))
    open_o_id = int(tokenizer.convert_tokens_to_ids(ATOMIC_OPEN_O_UPPER))
    assert h_id >= 0 and l_id >= 0 and open_o_id >= 0, "Atomic tokens missing from tokenizer"
    assert len({h_id, l_id, open_o_id}) == 3, "Atomic token IDs collided"

    all_texts = list(atomic_texts)
    if ref_text_atomic is not None:
        validate_ref_text_parity(ref_text_atomic, "arm_a")
        all_texts.append(ref_text_atomic)
    if not all_texts:
        raise ValueError("assert_arm_a_tokenizer_invariants requires at least one text")

    split_byte_count = 0
    mn_split_count = 0
    euro_vowel_count = 0
    roundtrip_failures: list[dict[str, str]] = []
    h_occ = 0
    l_occ = 0
    open_o_occ = 0
    total_tokens = 0
    examples_bad: list[str] = []

    for idx, txt in enumerate(all_texts):
        ids = list(tokenizer.encode(txt, add_special_tokens=False))
        total_tokens += len(ids)
        toks = list(tokenizer.convert_ids_to_tokens(ids))
        for tid, tstr in zip(ids, toks):
            if int(tid) == h_id:
                h_occ += 1
                continue
            if int(tid) == l_id:
                l_occ += 1
                continue
            if int(tid) == open_o_id:
                open_o_occ += 1
            piece = str(tokenizer.decode([int(tid)], skip_special_tokens=False))
            if _is_split_byte_token(str(tstr), piece):
                split_byte_count += 1
                if len(examples_bad) < 5:
                    examples_bad.append(f"split_byte@{idx}: id={tid} tok={tstr!r} piece={piece!r}")
            if any(unicodedata.category(ch) == "Mn" for ch in piece):
                mn_split_count += 1
                if len(examples_bad) < 5:
                    examples_bad.append(f"mn_split@{idx}: id={tid} piece={piece!r}")
            if any(ch in EUROPEAN_ACCENTED_VOWELS for ch in piece):
                euro_vowel_count += 1
                if len(examples_bad) < 5:
                    examples_bad.append(f"euro_vowel@{idx}: id={tid} piece={piece!r}")

        decoded = str(tokenizer.decode(ids, skip_special_tokens=True))
        expected_untoned = strip_wave4_tones(txt)
        if decoded != expected_untoned:
            roundtrip_failures.append({"idx": str(idx), "expected": expected_untoned, "decoded": decoded})

    audit = {
        "label": label,
        "n_texts": len(all_texts),
        "vocab_size": int(len(tokenizer)),
        "token_ids": {ATOMIC_H: h_id, ATOMIC_L: l_id, ATOMIC_OPEN_O_UPPER: open_o_id},
        "total_tokens": int(total_tokens),
        "atomic_h_occurrences": int(h_occ),
        "atomic_l_occurrences": int(l_occ),
        "upper_open_o_occurrences": int(open_o_occ),
        "split_byte_tokens": int(split_byte_count),
        "mid_word_mn_splits": int(mn_split_count),
        "european_accented_vowels": int(euro_vowel_count),
        "roundtrip_failures": len(roundtrip_failures),
        "ref_text_checked": ref_text_atomic is not None,
        "passed": (
            split_byte_count == 0
            and mn_split_count == 0
            and euro_vowel_count == 0
            and len(roundtrip_failures) == 0
            and h_occ > 0
            and l_occ > 0
        ),
        "bad_examples": examples_bad,
    }
    if not audit["passed"]:
        raise AssertionError(
            f"Arm A tokenizer invariant failure ({label}): "
            f"split_byte={split_byte_count}, mn_splits={mn_split_count}, "
            f"euro_vowels={euro_vowel_count}, roundtrip_fail={len(roundtrip_failures)}, "
            f"H={h_occ}, L={l_occ}, examples={examples_bad}, rt_first={roundtrip_failures[:1]}"
        )
    return audit


def resize_and_init_arm_a_embeddings(
    model: Any,
    tokenizer: Any,
    *,
    seed: int = 42,
    open_o_lower_id: int = OMNIVOICE_LOWER_OPEN_O_ID,
    antipodal_scale: float = 0.10,
) -> dict[str, Any]:
    """Resize `model.llm` token embeddings (`mean_resizing=False`) and deterministically init:
      - Row `Ɔ` (`151678`) = exact copy of lowercase `ɔ` (`open_o_lower_id = 145347`)
      - Row `<|H|>` (`151676`) = `+0.10 * mean_norm * u`
      - Row `<|L|>` (`151677`) = `-0.10 * mean_norm * u` (cosine = -1.0)
    Works with both PyTorch `nn.Module` models and lightweight NumPy mock models for CPU tests.
    """
    old_emb = model.llm.get_input_embeddings().weight
    old_vocab = int(old_emb.shape[0])
    new_vocab = int(len(tokenizer))
    if new_vocab < old_vocab:
        raise ValueError(f"Cannot shrink embeddings from {old_vocab} to {new_vocab}")

    resize_fn = model.llm.resize_token_embeddings
    try:
        sig = inspect.signature(resize_fn)
        if "mean_resizing" in sig.parameters:
            resize_fn(new_vocab, mean_resizing=False)
        else:
            resize_fn(new_vocab)
    except (TypeError, ValueError):
        resize_fn(new_vocab)

    if hasattr(model, "config") and hasattr(model.config, "llm_config"):
        model.config.llm_config.vocab_size = new_vocab

    h_id = int(tokenizer.convert_tokens_to_ids(ATOMIC_H))
    l_id = int(tokenizer.convert_tokens_to_ids(ATOMIC_L))
    open_o_id = int(tokenizer.convert_tokens_to_ids(ATOMIC_OPEN_O_UPPER))

    w = model.llm.get_input_embeddings().weight
    is_torch = hasattr(w, "detach") and hasattr(w, "copy_")

    if is_torch:
        import torch

        with torch.no_grad():
            base_rows = w[:old_vocab].float()
            mean_norm = float(base_rows.norm(dim=-1).mean().item())
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            u = torch.randn(int(w.shape[1]), generator=gen, dtype=torch.float32)
            u = u / u.norm().clamp(min=1e-8)
            delta = (float(antipodal_scale) * mean_norm) * u
            w[h_id].copy_(delta.to(device=w.device, dtype=w.dtype))
            w[l_id].copy_((-delta).to(device=w.device, dtype=w.dtype))
            w[open_o_id].copy_(w[int(open_o_lower_id)])

            wh = w[h_id].detach().float().cpu().numpy()
            wl = w[l_id].detach().float().cpu().numpy()
            wo_up = w[open_o_id].detach().float().cpu().numpy()
            wo_lo = w[int(open_o_lower_id)].detach().float().cpu().numpy()
    else:
        w_arr = np.asarray(w, dtype=np.float32)
        base_rows = w_arr[:old_vocab].astype(np.float64)
        mean_norm = float(np.mean(np.linalg.norm(base_rows, axis=-1)))
        rng = np.random.default_rng(int(seed))
        u = rng.standard_normal(w_arr.shape[1]).astype(np.float64)
        u = u / max(float(np.linalg.norm(u)), 1e-8)
        delta = (float(antipodal_scale) * mean_norm) * u
        w[h_id] = delta.astype(w_arr.dtype)
        w[l_id] = (-delta).astype(w_arr.dtype)
        w[open_o_id] = w[int(open_o_lower_id)].copy()

        wh = np.asarray(w[h_id], dtype=np.float64)
        wl = np.asarray(w[l_id], dtype=np.float64)
        wo_up = np.asarray(w[open_o_id], dtype=np.float64)
        wo_lo = np.asarray(w[int(open_o_lower_id)], dtype=np.float64)

    h_norm = float(np.linalg.norm(wh))
    l_norm = float(np.linalg.norm(wl))
    cos_hl = float(np.dot(wh, wl) / max(h_norm * l_norm, 1e-12))
    open_o_diff = float(np.max(np.abs(wo_up - wo_lo)))

    return {
        "old_vocab_size": int(old_vocab),
        "new_vocab_size": int(new_vocab),
        "hidden_dim": int(w.shape[1]),
        "seed": int(seed),
        "base_mean_norm": round(mean_norm, 6),
        "h_norm": round(h_norm, 6),
        "l_norm": round(l_norm, 6),
        "h_norm_ratio": round(h_norm / max(mean_norm, 1e-12), 6),
        "l_norm_ratio": round(l_norm / max(mean_norm, 1e-12), 6),
        "h_l_cosine": round(cos_hl, 6),
        "open_o_copy_max_abs_diff": round(open_o_diff, 8),
        "token_ids": {ATOMIC_H: h_id, ATOMIC_L: l_id, ATOMIC_OPEN_O_UPPER: open_o_id},
    }


# ---------------------------------------------------------------------------
# 3. RuleDurationEstimator Patch (Prevents 3.0x Weight Inflation on <|H|>/<|L|>)
# ---------------------------------------------------------------------------
def patch_rule_duration_estimator_for_atomic(duration_estimator: Any) -> Any:
    """Wrap `duration_estimator.calculate_total_weight` so atomic `<|H|>`/`<|L|>` (and Chao
    `˥`/`˩`) are stripped before character-weight duration estimation. Idempotent."""
    if duration_estimator is None:
        return None
    fn = getattr(duration_estimator, "calculate_total_weight", None)
    if fn is None or getattr(fn, "_wave4_atomic_patched", False):
        return duration_estimator

    orig_fn = fn

    def _wrapped_calculate_total_weight(text: str, *args: Any, **kwargs: Any) -> Any:
        cleaned = strip_wave4_tones(str(text))
        return orig_fn(cleaned, *args, **kwargs)

    _wrapped_calculate_total_weight._wave4_atomic_patched = True  # type: ignore[attr-defined]
    duration_estimator.calculate_total_weight = _wrapped_calculate_total_weight
    return duration_estimator


# ---------------------------------------------------------------------------
# 4. Shared Zero-Leakage Exclusion Index & Dual-Arm Data Prep Helpers
# ---------------------------------------------------------------------------
def load_minimal_pairs_exclusion_texts(path: Path | str = DEFAULT_CF40_PATH) -> list[str]:
    """Load untoned Twi sentences from `minimal_pairs_40.json` (`twi_text` key, which frozen
    `train_tts_f5.load_exclusion_texts` misses)."""
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    items = obj.get("pairs") if isinstance(obj, dict) else obj
    out: list[str] = []
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict):
                for key in ("twi_text", "text", "original_text", "counterfactual_text"):
                    val = it.get(key)
                    if val:
                        out.append(strip_wave4_tones(str(val)))
            elif isinstance(it, str):
                out.append(strip_wave4_tones(it))
    return list(dict.fromkeys(t for t in out if t.strip()))


def build_wave4_exclusion_index(
    *,
    waxal_test_file: Path | str | None = None,
    eval_30_path: Path | str | None = DEFAULT_EVAL30_PATH,
    eval_220_path: Path | str | None = DEFAULT_EVAL220_PATH,
    cf40_path: Path | str | None = DEFAULT_CF40_PATH,
    load_waxal_test: bool = True,
    min_sentence_chars: int = 25,
) -> F5.ExclusionIndex:
    """Build the shared Step 4.0 zero-leakage exclusion index covering ALL 4 required sources:
    WAXAL aka-test, Eval-30, Eval-220, and CF-40 (`minimal_pairs_40.json` `twi_text`)."""
    idx = F5.build_stage3_exclusions(
        waxal_test_file=waxal_test_file,
        eval_30_path=eval_30_path,
        eval_220_path=eval_220_path,
        extra_files=(),
        load_waxal_test=load_waxal_test,
        min_sentence_chars=min_sentence_chars,
    )
    if cf40_path is not None:
        p40 = Path(cf40_path)
        if not p40.is_file():
            raise FileNotFoundError(f"CF-40 minimal pairs exclusion file not found: {p40}")
        idx.add_source("minimal_pairs_40", load_minimal_pairs_exclusion_texts(p40))
    return idx


def filter_shared_step40_row(
    *,
    clip_id: str,
    untoned_text: str,
    duration_s: float,
    excl: F5.ExclusionIndex,
    qc_pass: bool = True,
    min_sec: float = 1.0,
    max_sec: float = 20.0,
) -> tuple[bool, str]:
    """Deterministic filter applied identically to Arm A and Arm B before V3 tone tagging."""
    if not qc_pass:
        return False, "qc_fail"
    if str(clip_id) in EXCLUDED_WAXAL_REF_IDS:
        return False, "excluded_ref_id"
    txt = F5.normalize(strip_wave4_tones(untoned_text))
    if not txt or not F5.is_latin_text(txt):
        return False, "empty_or_non_latin"
    if re.search(r"\d", txt):
        return False, "contains_digits"
    if F5.is_fante_text(txt):
        return False, "fante_marker"
    if not (float(min_sec) <= float(duration_s) <= float(max_sec)):
        return False, "duration_out_of_range"
    hit = excl.check(txt)
    if hit is not None:
        return False, f"leakage:{','.join(hit['sources'])}"
    return True, "keep"


def rewrite_omnivoice_shards_to_atomic(
    tokens_root: Path | str,
    v3_preds_by_id: Mapping[str, str],
    *,
    splits: Sequence[str] = ("train", "dev"),
    exclusion_index: F5.ExclusionIndex | None = None,
    excluded_ids: Sequence[str] = tuple(EXCLUDED_WAXAL_REF_IDS),
) -> dict[str, Any]:
    """Rewrite cached OmniVoice Higgs token shard JSONLs into `txts_v3_2cl_atomic/` with
    zero audio re-tokenization, optionally enforcing 4-source zero-leakage exclusion
    (including CF-40 `twi_text`) and `EXCLUDED_WAXAL_REF_IDS`."""
    root = Path(tokens_root).resolve()
    excl_id_set = {str(x) for x in excluded_ids}
    manifests: dict[str, str] = {}
    stats: dict[str, Any] = {}

    for split in splits:
        lst_p = root / split / "data.lst"
        if not lst_p.is_file():
            continue
        out_txts_dir = root / split / "txts_v3_2cl_atomic"
        out_txts_dir.mkdir(parents=True, exist_ok=True)
        out_lst_lines: list[str] = []
        n_total = 0
        n_kept = 0
        n_matched_v3 = 0
        n_converted_existing = 0
        n_excluded_id = 0
        n_excluded_leakage = 0
        n_filtered_tars = 0
        n_omitted_shards = 0
        leakage_by_source: dict[str, int] = {}

        for raw_ln in lst_p.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 4:
                raise ValueError(f"Malformed data.lst line in {lst_p}: {ln!r}")
            tar_p, txt_p, cnt_s, secs_s = parts
            raw_tar = Path(tar_p)
            if raw_tar.is_file():
                resolved_tar = raw_tar.resolve()
            else:
                resolved_tar = (root / split / "audios" / raw_tar.name).resolve()
            if not resolved_tar.is_file():
                raise FileNotFoundError(
                    f"OmniVoice audio token tar shard not found for {lst_p}: "
                    f"data.lst path={tar_p!r}, relocated={resolved_tar}"
                )

            src_jsonl = Path(txt_p)
            if not src_jsonl.is_file():
                src_jsonl = root / split / "txts" / Path(txt_p).name
            dst_jsonl = out_txts_dir / src_jsonl.name

            out_rows: list[str] = []
            kept_ids: set[str] = set()
            shard_in_rows = 0
            shard_kept_secs = 0.0
            has_row_durs = True
            for row_raw in src_jsonl.read_text(encoding="utf-8").splitlines():
                row_raw = row_raw.strip()
                if not row_raw:
                    continue
                rec = json.loads(row_raw)
                cid = str(rec.get("id") or rec.get("utt_id") or "")
                n_total += 1
                shard_in_rows += 1

                if cid and cid in excl_id_set:
                    n_excluded_id += 1
                    continue

                raw_existing = str(rec.get("text") or "")
                src_text = v3_preds_by_id[cid] if cid in v3_preds_by_id else raw_existing
                if exclusion_index is not None:
                    hit = exclusion_index.check(strip_wave4_tones(src_text))
                    if hit is None and raw_existing and raw_existing != src_text:
                        hit = exclusion_index.check(strip_wave4_tones(raw_existing))
                    if hit is not None:
                        n_excluded_leakage += 1
                        for sname in hit.get("sources") or ():
                            leakage_by_source[str(sname)] = leakage_by_source.get(str(sname), 0) + 1
                        continue

                if cid in v3_preds_by_id:
                    atomic_txt = convert_tone_notation_wave4(v3_preds_by_id[cid], "atomic")
                    n_matched_v3 += 1
                else:
                    atomic_txt = convert_tone_notation_wave4(raw_existing, "atomic")
                    n_converted_existing += 1
                rec["text"] = atomic_txt
                out_rows.append(json.dumps(rec, ensure_ascii=False))
                if cid:
                    kept_ids.add(cid)
                n_kept += 1
                if rec.get("duration") is not None:
                    shard_kept_secs += float(rec["duration"])
                else:
                    has_row_durs = False

            write_text_atomic(dst_jsonl, "\n".join(out_rows) + ("\n" if out_rows else ""))
            if not out_rows:
                n_omitted_shards += 1
                continue

            if len(out_rows) == shard_in_rows:
                out_tar = resolved_tar
                out_cnt_str, out_secs_str = cnt_s, secs_s
            else:
                out_audios_dir = root / split / "audios_v3_2cl_atomic"
                out_audios_dir.mkdir(parents=True, exist_ok=True)
                filtered_tar = (out_audios_dir / resolved_tar.name).resolve()
                tmp_tar = filtered_tar.with_name(f"{filtered_tar.name}.tmp.{os.getpid()}")
                tar_write_mode = "w:gz" if resolved_tar.name.endswith((".gz", ".tgz")) else "w"
                kept_tar_keys: set[str] = set()
                try:
                    with tarfile.open(resolved_tar, "r:*") as src_tf, tarfile.open(tmp_tar, tar_write_mode) as dst_tf:
                        for member in src_tf.getmembers():
                            if not member.isfile():
                                continue
                            mkey = Path(member.name).name.split(".", 1)[0]
                            if mkey in kept_ids:
                                fh = src_tf.extractfile(member)
                                if fh is None:
                                    continue
                                info = tarfile.TarInfo(name=member.name)
                                info.size = member.size
                                info.mtime = member.mtime
                                info.mode = member.mode
                                dst_tf.addfile(info, fh)
                                kept_tar_keys.add(mkey)
                    if len(kept_tar_keys) == 0:
                        raise ValueError(
                            f"Filtered tar shard {filtered_tar} matched 0 member keys from "
                            f"{len(kept_ids)} kept JSONL IDs in {resolved_tar}"
                        )
                    extra_keys = kept_tar_keys - kept_ids
                    if extra_keys:
                        raise AssertionError(
                            f"Filtered tar shard {filtered_tar} retained unexpected keys: {sorted(extra_keys)[:5]}"
                        )
                    os.replace(tmp_tar, filtered_tar)
                except Exception:
                    if tmp_tar.exists():
                        tmp_tar.unlink()
                    raise
                out_tar = filtered_tar
                n_filtered_tars += 1
                out_cnt_str = str(len(out_rows))
                est_secs = (
                    shard_kept_secs
                    if has_row_durs
                    else float(secs_s) * (float(len(out_rows)) / max(1.0, float(shard_in_rows)))
                )
                out_secs_str = f"{est_secs:.3f}"

            out_lst_lines.append(f"{out_tar.as_posix()} {dst_jsonl.as_posix()} {out_cnt_str} {out_secs_str}")

        out_lst = root / split / "data_v3_2cl_atomic.lst"
        write_text_atomic(out_lst, "\n".join(out_lst_lines) + ("\n" if out_lst_lines else ""))
        manifests[split] = str(out_lst)
        stats[split] = {
            "shards": len(out_lst_lines),
            "omitted_shards": n_omitted_shards,
            "filtered_tars": n_filtered_tars,
            "samples_in": n_total,
            "samples": n_kept,
            "matched_v3_preds": n_matched_v3,
            "converted_existing": n_converted_existing,
            "excluded_ref_ids": n_excluded_id,
            "excluded_leakage": n_excluded_leakage,
            "leakage_by_source": leakage_by_source,
        }

    return {"manifests": manifests, "stats": stats}


# ---------------------------------------------------------------------------
# 5. Arm A Full-SFT Config Builder & Arm B F5-TTS CLI Wrapper
# ---------------------------------------------------------------------------
def build_arm_a_train_config(
    *,
    init_checkpoint_dir: Path | str,
    output_dir: Path | str,
    waxal_train_lst: Path | str,
    jw_train_lst: Path | str,
    dev_lst: Path | str | None = None,
    steps: int = 400,
    save_steps: int = 200,
    eval_steps: int = 200,
    keep_last_n_checkpoints: int = 2,
    learning_rate: float = 1.5e-5,
    warmup_ratio: float = 0.08,
    batch_tokens: int = 8192,
    gradient_accumulation_steps: int = 1,
    seed: int = 42,
    waxal_repeat: int = 1,
    jw_repeat: int = 1,
    jw_dataset_name: str = "jw_twi_4shards_atomic_v3_2cl",
    resume_from_checkpoint: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Emit Arm A Full-SFT `train_config.json` (100% unfrozen) and balanced `data_config.json`."""
    if not isinstance(waxal_repeat, int) or isinstance(waxal_repeat, bool) or waxal_repeat < 1:
        raise ValueError(f"waxal_repeat must be a positive integer, got {waxal_repeat!r}")
    if not isinstance(jw_repeat, int) or isinstance(jw_repeat, bool) or jw_repeat < 1:
        raise ValueError(f"jw_repeat must be a positive integer, got {jw_repeat!r}")
    if int(keep_last_n_checkpoints) < 1:
        raise ValueError(f"keep_last_n_checkpoints must be >= 1, got {keep_last_n_checkpoints!r}")

    train_cfg: dict[str, Any] = {
        **ARM_A_TRAIN_DEFAULTS,
        "init_from_checkpoint": str(init_checkpoint_dir),
        "output_dir": str(output_dir),
        "use_lora": False,
        "steps": int(steps),
        "save_steps": int(save_steps),
        "eval_steps": int(eval_steps),
        "keep_last_n_checkpoints": int(keep_last_n_checkpoints),
        "learning_rate": float(learning_rate),
        "warmup_ratio": float(warmup_ratio),
        "batch_tokens": int(batch_tokens),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "seed": int(seed),
    }
    if resume_from_checkpoint is not None and str(resume_from_checkpoint).strip():
        train_cfg["resume_from_checkpoint"] = str(resume_from_checkpoint)

    data_cfg: dict[str, Any] = {
        "train": [
            {
                "name": "waxal_twi_atomic_v3_2cl",
                "manifest_path": [str(waxal_train_lst)],
                "repeat": int(waxal_repeat),
            },
            {
                "name": str(jw_dataset_name),
                "manifest_path": [str(jw_train_lst)],
                "repeat": int(jw_repeat),
            },
        ]
    }
    if dev_lst is not None:
        data_cfg["dev"] = [
            {
                "name": "waxal_twi_atomic_dev",
                "manifest_path": [str(dev_lst)],
                "repeat": 1,
            }
        ]
    return train_cfg, data_cfg


def build_arm_b_f5_commands(
    *,
    python_exe: str,
    chao_audio_folder: Path | str,
    f5_data_out: Path | str,
    f5_ckpt_out: Path | str,
    init_ckpt: Path | str,
    init_vocab: Path | str,
    backup_dir: Path | str | None = None,
    name: str = "wave4_step40_arm_b_chao",
    epochs: int = 3,
    lr: float = 1e-5,
    warmup: int = 120,
    batch_frames: int = 8000,
    grad_accum: int = 2,
    cu_cap: float = 2.5,
    cu_per_hour: float = 9.6,
    cu_reserve: float = 0.5,
) -> dict[str, list[str]]:
    """Build verified `scripts/train_tts_f5.py` prepare + train commands for Arm B Chao-toned F5-TTS.

    Note: `--no-leakage-check` is passed to `train_tts_f5.py prepare` ONLY because Step 4.0's
    `prepare-shared-data` already enforced strict 4-source zero-leakage exclusion on untoned
    text BEFORE V3 tone tagging (avoiding `train_tts_f5.normalize_for_match` splitting on `˥/˩`).
    """
    prepare_cmd = [
        str(python_exe),
        "scripts/train_tts_f5.py",
        "prepare",
        "--name", str(name),
        "--input", str(chao_audio_folder),
        "--out", str(f5_data_out),
        "--vocab-from", str(init_vocab),
        "--grow-vocab",
        "--min-sec", "1.0",
        "--max-sec", "20.0",
        "--no-leakage-check",
    ]
    train_cmd = [
        str(python_exe),
        "scripts/train_tts_f5.py",
        "train",
        "--name", str(name),
        "--data", str(f5_data_out),
        "--out", str(f5_ckpt_out),
        "--init-ckpt", str(init_ckpt),
        "--init-vocab", str(init_vocab),
        "--epochs", str(int(epochs)),
        "--lr", str(float(lr)),
        "--warmup", str(int(warmup)),
        "--batch-frames", str(int(batch_frames)),
        "--grad-accum", str(int(grad_accum)),
        "--save-every", "500",
        "--keep-checkpoints", "1",
        "--cu-cap", str(float(cu_cap)),
        "--cu-per-hour", str(float(cu_per_hour)),
        "--cu-reserve", str(float(cu_reserve)),
    ]
    if backup_dir is not None:
        train_cmd.extend(["--backup-dir", str(backup_dir), "--backup-every", "15.0"])
    return {"prepare_cmd": prepare_cmd, "train_cmd": train_cmd}


def compute_arm_b_untoned_duration_frames(
    ref_frames: int,
    ref_text_chao: str,
    gen_text_chao: str,
    *,
    speed: float = 1.0,
    min_duration_s: float = 2.2,
    sr: int = 24000,
    hop_length: int = 256,
) -> int:
    """Compute F5-TTS total mel frames using UNTONED UTF-8 byte lengths so Chao tone bars
    (`˥`/`˩`, 2 UTF-8 bytes each) never inflate duration, with short-floor protection."""
    ref_u = strip_wave4_tones(ref_text_chao).strip()
    gen_u = strip_wave4_tones(gen_text_chao).strip()
    ref_bytes = max(1, len(ref_u.encode("utf-8")))
    gen_bytes = max(1, len(gen_u.encode("utf-8")))
    eff_speed = float(speed) * 0.3 if gen_bytes < 10 else float(speed)
    gen_frames = int(round((float(ref_frames) / float(ref_bytes)) * float(gen_bytes) / max(eff_speed, 0.2)))
    min_frames = int(math.ceil(float(min_duration_s) * float(sr) / float(hop_length)))
    return int(ref_frames) + max(gen_frames, min_frames)


# ---------------------------------------------------------------------------
# 6. Unified Step 4.0 Comparison Summarizer, Decision Gate & 7-Clip Export
# ---------------------------------------------------------------------------
def _extract_eval30_metrics(eval_json: Mapping[str, Any] | None) -> dict[str, float | None]:
    if not eval_json:
        return {}
    # Unwrap wave3_score_batch `step30_summary.json` (`support_gate` wrapper) or flat dicts
    root = eval_json.get("support_gate") if isinstance(eval_json.get("support_gate"), Mapping) else eval_json
    cand: Mapping[str, Any] = root
    for key in ("single_take", "single_take_baseline", "ref_free_bo8", "bo8_winner", "overall", "eval30"):
        if isinstance(root.get(key), Mapping):
            cand = root[key]
            break
    slices = cand.get("slices") or root.get("slices") or eval_json.get("slices") or {}
    asante_24 = slices.get("asante_24") if isinstance(slices, Mapping) else {}
    out: dict[str, float | None] = {}
    for k in (
        "tone_bacc_2class",
        "unit_r",
        "frame_r",
        "cer_pct",
        "wer_pct",
        "hnr_db",
        "pitch_glitch_rate",
        "octave_jump_total",
        "tier4_clip_all_pass_rate",
    ):
        val = cand.get(k)
        if val is None and k == "cer_pct":
            val = cand.get("cer_pct_mean")
        if val is None and isinstance(asante_24, Mapping):
            val = asante_24.get(k)
        out[k] = float(val) if val is not None else None
    if isinstance(asante_24, Mapping) and asante_24.get("tone_bacc_2class") is not None:
        out["asante_24_tone_bacc_2class"] = float(asante_24["tone_bacc_2class"])
    else:
        out["asante_24_tone_bacc_2class"] = out.get("tone_bacc_2class")
    return out


def _extract_cf40_metrics(cf40_json: Mapping[str, Any] | None) -> dict[str, float | int | None]:
    if not cf40_json:
        return {}
    root = cf40_json.get("support_gate") if isinstance(cf40_json.get("support_gate"), Mapping) else cf40_json
    cand: Mapping[str, Any] = root
    for key in ("cf40_single_take", "single_take", "cf40_bon"):
        if isinstance(root.get(key), Mapping):
            cand = root[key]
            break
    no_voiced = cand.get("no_voiced_f0_count")
    if no_voiced is None:
        no_voiced = cand.get("no_voiced_f0")
    return {
        "cf40_flip_accuracy": float(cand["flip_accuracy"]) if cand.get("flip_accuracy") is not None else None,
        "cf40_signed_delta_f0_st": (
            float(cand["signed_delta_f0_st"])
            if cand.get("signed_delta_f0_st") is not None
            else (float(cand["mean_signed_delta_f0_st"]) if cand.get("mean_signed_delta_f0_st") is not None else None)
        ),
        "cf40_valid_pairs": int(cand["valid_pairs"]) if cand.get("valid_pairs") is not None else None,
        "cf40_no_voiced_f0": int(no_voiced) if no_voiced is not None else None,
    }


def _extract_accent_metrics(accent_json: Mapping[str, Any] | None) -> dict[str, float | None]:
    if not accent_json:
        return {}
    slices = accent_json.get("slices") or {}
    block = (
        slices.get("asante_24")
        if isinstance(slices, Mapping) and isinstance(slices.get("asante_24"), Mapping)
        else (accent_json.get("overall") if isinstance(accent_json.get("overall"), Mapping) else accent_json)
    )

    def _med(k: str) -> float | None:
        v = block.get(k)
        if isinstance(v, Mapping):
            m = v.get("median") if v.get("median") is not None else v.get("mean")
            return float(m) if m is not None else None
        return float(v) if v is not None else None

    return {
        "native_accent_score": _med("native_accent_score"),
        "native_manifold_score": _med("native_manifold_score"),
        "accent_native_prob": _med("accent_native_prob"),
        "vowel_diphthong_bark": _med("vowel_diphthong_bark"),
        "rhythm_npvi_v": _med("rhythm_npvi_v"),
        "stop_aspiration_proxy_ms": _med("stop_aspiration_proxy_ms"),
        "griot_atr_eo_conf_rate": _med("griot_atr_eo_conf_rate"),
    }


def decide_step40_outcome(
    arm_metrics: Mapping[str, Mapping[str, Any]],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate the Step 4.0 Decision Gate Matrix across Arm 0, Arm A, and Arm B."""
    thr = dict(DECISION_THRESHOLDS)
    if thresholds:
        thr.update({str(k): float(v) for k, v in thresholds.items()})

    def _get(arm: str, key: str) -> float | None:
        m = arm_metrics.get(arm) or {}
        v = m.get(key)
        return float(v) if v is not None and math.isfinite(float(v)) else None

    a0_acc = _get("arm0", "native_accent_score")
    aa_acc = _get("arm_a", "native_accent_score")
    ab_acc = _get("arm_b", "native_accent_score")
    aa_cf = _get("arm_a", "cf40_flip_accuracy")
    ab_cf = _get("arm_b", "cf40_flip_accuracy")

    native_thr = thr["native_accent_pass"]
    arm0_native = (a0_acc is not None) and (a0_acc >= native_thr)
    arm_a_native = (aa_acc is not None) and (aa_acc >= native_thr)
    arm_b_native = (ab_acc is not None) and (ab_acc >= native_thr)
    arm_a_cf_ok = (aa_cf is not None) and (aa_cf >= thr["arm_a_cf40_flip_min"])
    arm_b_cf_ok = (ab_cf is not None) and (ab_cf >= thr["arm_b_cf40_flip_min"])

    if arm_a_native and arm_b_native:
        verdict = "BOTH_NATIVE_HEAD_TO_HEAD"
        recommended_backbone = (
            "arm_a_atomic_omnivoice"
            if (aa_acc or 0.0) >= (ab_acc or 0.0) and arm_a_cf_ok
            else ("arm_b_chao_f5tts" if arm_b_cf_ok else "arm_a_atomic_omnivoice")
        )
        diagnosis = (
            "Both Arm A (atomic-tone OmniVoice) and Arm B (Chao-tone F5-TTS) cleared the native "
            "accent gate; select winner using blind 7-clip Amos ear-check + CF-40 + CER."
        )
    elif arm_a_native and arm_a_cf_ok:
        verdict = "PROMOTE_ARM_A_ATOMIC_OMNIVOICE"
        recommended_backbone = "arm_a_atomic_omnivoice"
        diagnosis = (
            "Wave 2 NFC diacritic shattering + 10.48 h data starvation caused the Anglicized accent; "
            "Arm A atomic-tone OmniVoice restored native Ghanaian accent and kept CF-40 tone control."
            if arm0_native
            else "Arm A atomic-tone OmniVoice + 21.3 h multi-speaker adaptation cleared both accent and CF-40 gates."
        )
    elif arm_b_native and arm_b_cf_ok and not arm_a_native:
        verdict = "PIVOT_ARM_B_TONED_F5"
        recommended_backbone = "arm_b_chao_f5tts"
        diagnosis = (
            "OmniVoice Qwen3 backbone prior remains Anglicized on both Arm 0 and Arm A, while Arm B "
            "(char-level Chao-toned F5-TTS) achieves native Ghanaian accent and CF-40 tone control."
        )
    else:
        verdict = "NEITHER_CLEARED_INVESTIGATE"
        recommended_backbone = None
        diagnosis = (
            "Neither Arm A nor Arm B cleared both the Native Accent Gate and CF-40 tone control floor; "
            "inspect Amos blind 7-clip ear-check WAVs and Axis 3 phonetic diagnostics before scaling."
        )

    return {
        "verdict": verdict,
        "recommended_backbone": recommended_backbone,
        "diagnosis": diagnosis,
        "flags": {
            "arm0_native": arm0_native,
            "arm_a_native": arm_a_native,
            "arm_a_cf40_ok": arm_a_cf_ok,
            "arm_b_native": arm_b_native,
            "arm_b_cf40_ok": arm_b_cf_ok,
        },
        "thresholds": thr,
    }


def export_matched_ear_check_wavs(
    arm_wav_dirs: Mapping[str, Path | str],
    out_dir: Path | str,
    *,
    ear_ks: Sequence[int] = EAR_CHECK_KS,
    require_all_7: bool = True,
) -> dict[str, Any]:
    """Export matched 7 ear-check WAVs (`k011, k100, k106, k124, k172, k182, k189`) for every
    evaluated arm into `out_dir/k{k:03d}_{arm}.wav` + `ear_test_manifest.json`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    exported: dict[str, list[str]] = {}
    missing: dict[str, list[int]] = {}

    for arm_name, wdir_raw in arm_wav_dirs.items():
        wdir = Path(wdir_raw)
        arm_exp: list[str] = []
        arm_miss: list[int] = []
        for k in ear_ks:
            k_int = int(k)
            candidates = (
                wdir / f"k{k_int:03d}_s0.wav",
                wdir / f"k{k_int:03d}.wav",
                wdir / f"{k_int:03d}.wav",
                wdir / f"k{k_int:03d}_{arm_name}.wav",
            )
            src = next((c for c in candidates if c.is_file()), None)
            if src is None:
                arm_miss.append(k_int)
                continue
            dst_name = f"k{k_int:03d}_{arm_name}.wav"
            copy_file_atomic(src, out_p / dst_name)
            arm_exp.append(dst_name)
        if require_all_7 and arm_miss:
            raise FileNotFoundError(f"Missing ear-check WAVs for {arm_name} in {wdir}: {arm_miss}")
        exported[str(arm_name)] = arm_exp
        missing[str(arm_name)] = arm_miss

    manifest = {
        "ear_check_ks": [int(k) for k in ear_ks],
        "arms": list(arm_wav_dirs.keys()),
        "exported_by_arm": exported,
        "missing_by_arm": missing,
    }
    write_json_atomic(out_p / "ear_test_manifest.json", manifest)
    return manifest


def summarize_step40(
    *,
    arm_inputs: Mapping[str, Mapping[str, Path | str | None]],
    out_dir: Path | str,
    ear_out_dir: Path | str | None = None,
    require_all_7: bool = True,
) -> dict[str, Any]:
    """Unified Step 4.0 comparison summarizer across Arm 0, Arm A, Arm B (+ optional 3.2c ref)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    arm_metrics: dict[str, dict[str, Any]] = {}
    arm_wav_dirs: dict[str, Path] = {}

    for arm_name, spec in arm_inputs.items():
        ev_j = json.loads(Path(spec["eval_json"]).read_text(encoding="utf-8")) if spec.get("eval_json") else None
        cf_j = json.loads(Path(spec["cf40_json"]).read_text(encoding="utf-8")) if spec.get("cf40_json") else None
        ac_j = json.loads(Path(spec["accent_json"]).read_text(encoding="utf-8")) if spec.get("accent_json") else None
        arm_metrics[str(arm_name)] = {
            **_extract_eval30_metrics(ev_j),
            **_extract_cf40_metrics(cf_j),
            **_extract_accent_metrics(ac_j),
        }
        if spec.get("eval_wav_dir"):
            arm_wav_dirs[str(arm_name)] = Path(str(spec["eval_wav_dir"]))

    decision = decide_step40_outcome(arm_metrics)
    ear_manifest = None
    if ear_out_dir is not None and arm_wav_dirs:
        ear_manifest = export_matched_ear_check_wavs(
            arm_wav_dirs,
            ear_out_dir,
            ear_ks=EAR_CHECK_KS,
            require_all_7=require_all_7,
        )

    summary = {
        "schema_version": "wave4_step40_summary_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": arm_metrics,
        "decision": decision,
        "ear_check_manifest": ear_manifest,
    }
    write_json_atomic(out_p / "step40_summary.json", summary)

    def _fmt(val: Any, fmt: str = ".4f") -> str:
        if val is None:
            return "—"
        if isinstance(val, int):
            return str(val)
        return format(float(val), fmt)

    md_lines = [
        f"# Wave 4 Step 4.0 Accent-Isolation Probe Summary (`{decision['verdict']}`)",
        "",
        f"- **Recommended Backbone:** `{decision['recommended_backbone']}`",
        f"- **Diagnosis:** {decision['diagnosis']}",
        "",
        "| Arm | Accent Score | Manifold | Probe Prob | Diphthong (Bark) | nPVI-V | Asante-24 BAcc | Unit r | Griot CER% | CF-40 Flip | CF-40 ΔF0 (st) | HNR (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, m in arm_metrics.items():
        md_lines.append(
            f"| `{arm_name}` | {_fmt(m.get('native_accent_score'), '.3f')} | "
            f"{_fmt(m.get('native_manifold_score'), '.3f')} | {_fmt(m.get('accent_native_prob'), '.3f')} | "
            f"{_fmt(m.get('vowel_diphthong_bark'), '.3f')} | {_fmt(m.get('rhythm_npvi_v'), '.1f')} | "
            f"{_fmt(m.get('asante_24_tone_bacc_2class'), '.4f')} | {_fmt(m.get('unit_r'), '.4f')} | "
            f"{_fmt(m.get('cer_pct'), '.2f')} | {_fmt(m.get('cf40_flip_accuracy'), '.3f')} | "
            f"{_fmt(m.get('cf40_signed_delta_f0_st'), '+.2f')} | {_fmt(m.get('hnr_db'), '.2f')} |"
        )
    write_text_atomic(out_p / "step40_summary.md", "\n".join(md_lines) + "\n")
    return summary


# ---------------------------------------------------------------------------
# 7. CLI Subcommand Implementations
# ---------------------------------------------------------------------------
def _load_texts_from_prompt_json(path: Path | str, target_style: str) -> list[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    items = (
        obj.get("records")
        if isinstance(obj, dict) and "records" in obj
        else (obj.get("pairs") if isinstance(obj, dict) and "pairs" in obj else obj)
    )
    out: list[str] = []
    if isinstance(items, list):
        for rec in items:
            if isinstance(rec, Mapping):
                for key in ("toned_unicode", "toned_text", "original_text", "counterfactual_text", "twi_text", "text"):
                    if rec.get(key):
                        out.append(convert_tone_notation_wave4(str(rec[key]), target_style))
                        if key in ("toned_unicode", "toned_text", "twi_text", "text"):
                            break
    return out


def resolve_omnivoice_pretrained_dir(
    repo_or_dir: str | Path,
    subfolder: str | None = None,
) -> str:
    """Resolve an OmniVoice checkpoint directory, downloading a HF repo subfolder locally
    via `huggingface_hub.snapshot_download` when `subfolder` is provided (because
    `OmniVoice.from_pretrained` does not accept a `subfolder` kwarg)."""
    raw = str(repo_or_dir)
    if not subfolder:
        return raw
    sub = str(subfolder).strip("/")
    local_cand = Path(raw) / sub
    if local_cand.is_dir():
        return str(local_cand)
    from huggingface_hub import snapshot_download

    snap_dir = snapshot_download(raw, allow_patterns=[f"{sub}/*"])
    return str(Path(snap_dir) / sub)


def cmd_prepare_atomic_init_ckpt(args: argparse.Namespace) -> int:
    import torch
    from omnivoice.models.omnivoice import OmniVoice  # type: ignore[import-not-found]
    from transformers import AutoTokenizer

    resolved_base = resolve_omnivoice_pretrained_dir(args.base_repo, args.subfolder)
    tokenizer = AutoTokenizer.from_pretrained(resolved_base)
    register_arm_a_atomic_tokens(tokenizer)

    audit_texts: list[str] = []
    for p in (args.eval30_json, args.cf40_json):
        if p and Path(p).is_file():
            audit_texts.extend(_load_texts_from_prompt_json(p, "atomic"))
    ref_atomic = None
    if args.ref_text_file and Path(args.ref_text_file).is_file():
        ref_atomic = convert_tone_notation_wave4(Path(args.ref_text_file).read_text(encoding="utf-8").strip(), "atomic")
    audit = assert_arm_a_tokenizer_invariants(tokenizer, audit_texts, ref_text_atomic=ref_atomic)

    model = OmniVoice.from_pretrained(resolved_base, dtype=torch.float32, train=True)
    resize_info = resize_and_init_arm_a_embeddings(model, tokenizer, seed=int(args.seed))

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_p))
    tokenizer.save_pretrained(str(out_p))

    st_p = out_p / "model.safetensors"
    sha = sha256_file(st_p) if st_p.is_file() else None
    report = {
        "status": "ok",
        "out_dir": str(out_p),
        "model_safetensors_sha256": sha,
        "tokenizer_audit": audit,
        "embedding_resize": resize_info,
    }
    write_json_atomic(out_p / "arm_a_init_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def cmd_audit_tokenizer(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    load_kw: dict[str, Any] = {}
    if args.subfolder:
        load_kw["subfolder"] = args.subfolder
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, **load_kw)
    if args.register_if_missing:
        register_arm_a_atomic_tokens(tokenizer)

    audit_texts: list[str] = []
    for p in (args.eval30_json, args.cf40_json):
        if p and Path(p).is_file():
            audit_texts.extend(_load_texts_from_prompt_json(p, "atomic"))
    ref_atomic = None
    if args.ref_text_file and Path(args.ref_text_file).is_file():
        ref_atomic = convert_tone_notation_wave4(Path(args.ref_text_file).read_text(encoding="utf-8").strip(), "atomic")

    audit = assert_arm_a_tokenizer_invariants(tokenizer, audit_texts, ref_text_atomic=ref_atomic)
    if args.out_json:
        write_json_atomic(args.out_json, audit)
    print(json.dumps(audit, indent=2))
    return 0


def cmd_rewrite_atomic_shards(args: argparse.Namespace) -> int:
    preds_by_id: dict[str, str] = {}
    if args.v3_predictions_jsonl and Path(args.v3_predictions_jsonl).is_file():
        for raw_ln in Path(args.v3_predictions_jsonl).read_text(encoding="utf-8").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            rec = json.loads(raw_ln)
            cid = str(rec.get("id") or rec.get("utt_id") or "")
            txt = rec.get("toned_unicode") or rec.get("pred_toned") or rec.get("toned_text") or rec.get("text")
            if cid and txt:
                preds_by_id[cid] = str(txt)
    excl: F5.ExclusionIndex | None = None
    if not bool(getattr(args, "no_exclusions", False)) and any(
        getattr(args, k, None) is not None
        for k in ("waxal_aka_test_file", "eval30_json", "eval220_tsv", "cf40_json")
    ):
        excl = build_wave4_exclusion_index(
            waxal_test_file=getattr(args, "waxal_aka_test_file", None),
            eval_30_path=getattr(args, "eval30_json", None),
            eval_220_path=getattr(args, "eval220_tsv", None),
            cf40_path=getattr(args, "cf40_json", None),
            load_waxal_test=not bool(getattr(args, "no_exclude_waxal_test", False)),
        )
    res = rewrite_omnivoice_shards_to_atomic(args.tokens_dir, preds_by_id, exclusion_index=excl)
    if args.out_stats_json:
        write_json_atomic(args.out_stats_json, res)
    print(json.dumps(res, indent=2))
    return 0


def cmd_prepare_shared_data(args: argparse.Namespace) -> int:
    """Filter 4 shards of `ghanaopenai/new-twi-tts-aligned-ipa` + optional cached `waxal_twi`
    under strict 4-source zero-leakage exclusion (untoned text FIRST) and write unified
    24 kHz mono FLAC + untoned JSONL ready for single-pass V3 2-class tone tagging."""
    import pyarrow.parquet as pq

    excl = build_wave4_exclusion_index(
        waxal_test_file=args.waxal_aka_test_file,
        eval_30_path=args.eval30_json,
        eval_220_path=args.eval220_tsv,
        cf40_path=args.cf40_json,
        load_waxal_test=not bool(args.no_exclude_waxal_test),
    )
    shard_paths: list[Path] = []
    if args.jw_parquet_files:
        shard_paths = [Path(p) for p in args.jw_parquet_files]
    else:
        from huggingface_hub import hf_hub_download

        for rel in JW_TWI_4_SHARDS[: int(args.max_shards)]:
            shard_paths.append(Path(hf_hub_download(JW_TWI_REPO, rel, repo_type="dataset")))

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "jw_twi_24k_flac"
    wav_dir.mkdir(parents=True, exist_ok=True)

    kept_rows: list[dict[str, Any]] = []
    drop_counts: dict[str, int] = {}
    speakers: set[str] = set()
    total_secs = 0.0

    for s_idx, pq_path in enumerate(shard_paths):
        pf = pq.ParquetFile(str(pq_path))
        cols = [
            c
            for c in ("id", "speaker_id", "speaker", "speaker_idx", "text", "qc_pass", "duration", "audio")
            if c in pf.schema_arrow.names
        ]
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg, columns=cols).to_pydict()
            n = len(batch["text"])
            for i in range(n):
                cid = str(batch["id"][i]) if "id" in batch and batch["id"][i] else f"jw_s{s_idx}_{rg:03d}_{i:05d}"
                raw_txt = str(batch["text"][i] or "")
                qc_ok = bool(batch["qc_pass"][i]) if "qc_pass" in batch else True
                dur_meta = float(batch["duration"][i]) if "duration" in batch and batch["duration"][i] is not None else 5.0
                ok, reason = filter_shared_step40_row(
                    clip_id=cid,
                    untoned_text=raw_txt,
                    duration_s=dur_meta,
                    excl=excl,
                    qc_pass=qc_ok,
                    min_sec=float(args.min_sec),
                    max_sec=float(args.max_sec),
                )
                if not ok:
                    drop_counts[reason] = drop_counts.get(reason, 0) + 1
                    continue
                wav, dur_actual = F5.decode_and_resample_audio(batch["audio"][i], target_sr=24000)
                if not (float(args.min_sec) <= dur_actual <= float(args.max_sec)):
                    drop_counts["duration_actual_out_of_range"] = drop_counts.get("duration_actual_out_of_range", 0) + 1
                    continue
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", cid)
                flac_p = wav_dir / f"{safe_id}.flac"
                tmp_p = flac_p.with_name(f"{flac_p.name}.tmp.{os.getpid()}.flac")
                sf.write(str(tmp_p), wav, 24000)
                os.replace(tmp_p, flac_p)

                spk_val: str | None = None
                for spk_col in ("speaker_id", "speaker", "speaker_idx"):
                    if spk_col in batch:
                        cand_spk = batch[spk_col][i]
                        if cand_spk is not None and str(cand_spk).strip() != "":
                            spk_val = str(cand_spk).strip()
                            break
                spk = spk_val if spk_val is not None else "unknown"
                speakers.add(spk)
                total_secs += dur_actual
                kept_rows.append(
                    {
                        "id": safe_id,
                        "speaker_id": spk,
                        "untoned_text": F5.normalize(strip_wave4_tones(raw_txt)),
                        "audio_path": str(flac_p.resolve()),
                        "duration_s": round(dur_actual, 4),
                    }
                )
                if args.limit and len(kept_rows) >= int(args.limit):
                    break
            if args.limit and len(kept_rows) >= int(args.limit):
                break
        if args.limit and len(kept_rows) >= int(args.limit):
            break

    manifest_p = out_dir / "jw_twi_4shards_untoned.jsonl"
    write_text_atomic(manifest_p, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows))
    stats = {
        "status": "ok",
        "manifest": str(manifest_p),
        "kept_clips": len(kept_rows),
        "kept_hours": round(total_secs / 3600.0, 3),
        "unique_speakers": len(speakers),
        "drop_counts": drop_counts,
        "exclusion_sources": excl.source_counts,
    }
    write_json_atomic(out_dir / "shared_data_prep_stats.json", stats)
    print(json.dumps(stats, indent=2))
    return 0


def cmd_build_arm_a_config(args: argparse.Namespace) -> int:
    train_cfg, data_cfg = build_arm_a_train_config(
        init_checkpoint_dir=args.init_ckpt,
        output_dir=args.train_out_dir,
        waxal_train_lst=args.waxal_train_lst,
        jw_train_lst=args.jw_train_lst,
        dev_lst=args.dev_lst,
        steps=args.steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        keep_last_n_checkpoints=args.keep_last_n_checkpoints,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        batch_tokens=args.batch_tokens,
        gradient_accumulation_steps=args.grad_accum,
        seed=args.seed,
        waxal_repeat=args.waxal_repeat,
        jw_repeat=args.jw_repeat,
        jw_dataset_name=args.jw_dataset_name,
        resume_from_checkpoint=args.resume_from,
    )
    out_p = Path(args.config_out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tc_p = write_json_atomic(out_p / "train_config.json", train_cfg)
    dc_p = write_json_atomic(out_p / "data_config.json", data_cfg)
    print(json.dumps({"status": "ok", "train_config": str(tc_p), "data_config": str(dc_p)}, indent=2))
    return 0


def cmd_build_arm_b_commands(args: argparse.Namespace) -> int:
    cmds = build_arm_b_f5_commands(
        python_exe=args.python_exe,
        chao_audio_folder=args.chao_folder,
        f5_data_out=args.f5_data_out,
        f5_ckpt_out=args.f5_ckpt_out,
        init_ckpt=args.init_ckpt,
        init_vocab=args.init_vocab,
        backup_dir=args.backup_dir,
        name=args.name,
        epochs=args.epochs,
        lr=args.lr,
        warmup=args.warmup,
        batch_frames=args.batch_frames,
        grad_accum=args.grad_accum,
        cu_cap=args.cu_cap,
        cu_per_hour=args.cu_per_hour,
        cu_reserve=args.cu_reserve,
    )
    if args.out_json:
        write_json_atomic(args.out_json, cmds)
    print(json.dumps(cmds, indent=2))
    return 0


def cmd_synth_omnivoice_arm(args: argparse.Namespace) -> int:
    """Single-load OmniVoice batch synthesis for Arm 0 (untoned) or Arm A (atomic) with
    `RuleDurationEstimator` atomic-tag patch, CF-40 voiced-frac retry loop & Wave 3 trimmer."""
    import torch
    from omnivoice.models.omnivoice import OmniVoice  # type: ignore[import-not-found]
    from omnivoice.utils import lang_map  # type: ignore[import-not-found]
    import wave3_bo8_worker as W3W

    lang_map.LANG_IDS.add(W2.OMNIVOICE_LANG_ID)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    refs = dict(manifest.get("refs") or {})
    jobs = list(manifest.get("jobs") or [])

    resolved_ckpt = resolve_omnivoice_pretrained_dir(args.ckpt_dir, args.subfolder)
    load_kw: dict[str, Any] = {
        "device_map": "cuda:0" if args.device == "cuda" else args.device,
        "dtype": torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32,
        "load_asr": False,
    }
    model = OmniVoice.from_pretrained(resolved_ckpt, **load_kw)
    if hasattr(model, "duration_estimator"):
        patch_rule_duration_estimator_for_atomic(model.duration_estimator)

    # Validate ref parity & (for Arm A) tokenizer invariants before synthesis
    for rid, rspec in refs.items():
        validate_ref_text_parity(str(rspec.get("ref_text") or ""), args.arm)
    if args.arm == "arm_a" and hasattr(model, "text_tokenizer"):
        ref_t = next((str(r.get("ref_text")) for r in refs.values() if r.get("ref_text")), None)
        assert_arm_a_tokenizer_invariants(
            model.text_tokenizer,
            [str(j["text"]) for j in jobs],
            ref_text_atomic=ref_t,
            label=f"synth:{args.arm}",
        )

    sr = int(getattr(model, "sampling_rate", 24000) or 24000)
    vc_cache: dict[str, tuple[Any, str, float]] = {}
    for rid, rspec in refs.items():
        ref_wav_s = str(rspec["ref_wav"])
        ref_text_s = str(rspec["ref_text"])
        with torch.inference_mode():
            vc = model.create_voice_clone_prompt(
                ref_audio=ref_wav_s,
                ref_text=ref_text_s,
                preprocess_prompt=True,
            )
        _, ref_dur_s = W3W._extract_ref_token_frames_and_dur(vc, model, fallback_wav_path=ref_wav_s)
        if ref_dur_s is None:
            info = sf.info(ref_wav_s)
            ref_dur_s = float(info.frames / max(1, int(info.samplerate)))
        vc_cache[rid] = (vc, ref_text_s, float(ref_dur_s))

    n_done = 0
    n_retries_total = 0
    for job in jobs:
        wav_p = Path(str(job["wav_path"]))
        if not args.force and W3W.is_valid_wav_file(wav_p):
            n_done += 1
            continue
        vc, ref_text_s, ref_dur_s = vc_cache[str(job["ref_id"])]
        dur_override = job.get("duration_override")
        if dur_override is None and job.get("min_duration_s") is not None:
            est_fn = getattr(getattr(model, "duration_estimator", None), "estimate_duration", None)
            if callable(est_fn):
                try:
                    est_s = float(est_fn(str(job["text"]), ref_text_s, float(ref_dur_s)))
                    if est_s < float(job["min_duration_s"]):
                        dur_override = float(job["min_duration_s"])
                except Exception as exc:
                    print(
                        f"[warn:synth-omnivoice] estimate_duration failed for job={job.get('job_id')}: {exc!r}",
                        file=sys.stderr,
                        flush=True,
                    )

        base_seed = int(job.get("seed", 42))
        min_voiced_frac = float(job["min_voiced_frac"]) if job.get("min_voiced_frac") is not None else None
        max_retries = max(0, int(job.get("max_retries", 2 if min_voiced_frac is not None else 0)))

        attempt = 0
        best_wav: np.ndarray | None = None
        best_vf: float | None = None
        while True:
            cur_seed = base_seed + attempt * 1009
            W3W._seed_all(cur_seed)
            kw, _ = W3W.build_omnivoice_generate_kwargs(
                model,
                text=str(job["text"]),
                vc_prompt=vc,
                language=W2.OMNIVOICE_LANG_ID,
                num_step=int(job.get("num_step", 32)),
                guidance_scale=float(job.get("guidance_scale", 2.0)),
                t_shift=float(job.get("t_shift", 0.1)),
                speed=float(job.get("speed", 1.0)),
                class_temperature=float(job.get("class_temperature", 0.0)),
                denoise=False,
                duration=dur_override,
            )
            with torch.inference_mode():
                out_wavs = model.generate(**kw)
            wav = out_wavs[0] if isinstance(out_wavs, (list, tuple)) else out_wavs
            if hasattr(wav, "detach"):
                wav = wav.detach().float().cpu().numpy()
            wav_f32 = np.asarray(wav, dtype=np.float32).reshape(-1)
            trimmed = W2.trim_generated_audio_f32(
                wav_f32,
                sr,
                max_internal_pause_ms=480.0,
                target_internal_pause_ms=340.0,
                soften_tail_cliff=True,
            )
            if isinstance(trimmed, tuple):
                trimmed = trimmed[0]
            vf = W3W._estimate_fast_voiced_frac(trimmed, sr) if min_voiced_frac is not None else None
            if best_wav is None or (vf is not None and (best_vf is None or vf > best_vf)):
                best_wav = trimmed
                best_vf = vf
            if min_voiced_frac is None or (vf is not None and vf >= min_voiced_frac) or attempt >= max_retries:
                break
            attempt += 1
            n_retries_total += 1

        assert best_wav is not None
        W3W._write_wav_pcm16_atomic(wav_p, best_wav, sr)
        n_done += 1

    out_sum = {
        "status": "ok",
        "arm": args.arm,
        "ckpt_dir": str(resolved_ckpt),
        "n_jobs": len(jobs),
        "n_done": n_done,
        "n_retries_total": n_retries_total,
    }
    if args.summary_json:
        write_json_atomic(args.summary_json, out_sum)
    print(json.dumps(out_sum, indent=2))
    return 0


def cmd_synth_f5_arm(args: argparse.Namespace) -> int:
    """Synthesize Eval-30 or CF-40 manifest with Arm B Chao-toned F5-TTS, CF-40 voiced-frac
    retry loop & identical Wave 3 trimmer."""
    import phase0_checks as p0
    import wave3_bo8_worker as W3W

    vocab = F5.read_vocab(Path(args.vocab_path))
    assert CHAO_H in vocab and CHAO_L in vocab, f"Arm B vocab.txt missing Chao tone bars ˥/˩: {args.vocab_path}"

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    refs = dict(manifest.get("refs") or {})
    jobs = list(manifest.get("jobs") or [])
    for rspec in refs.values():
        validate_ref_text_parity(str(rspec.get("ref_text") or ""), "arm_b")

    f5 = p0.F5Batch(str(args.ckpt_path), str(args.vocab_path), args.device, use_ema=True)
    ref_cache: dict[str, tuple[np.ndarray, float, str]] = {}
    for rid, rspec in refs.items():
        rw, rrms = p0.load_ref_audio(str(rspec["ref_wav"]))
        ref_cache[rid] = (rw, rrms, str(rspec["ref_text"]))

    from f5_tts.model.utils import convert_char_to_pinyin  # type: ignore[import-not-found]
    import torch

    n_done = 0
    n_retries_total = 0
    for job in jobs:
        wav_p = Path(str(job["wav_path"]))
        if not args.force and W3W.is_valid_wav_file(wav_p):
            n_done += 1
            continue
        rw, rrms, rtxt = ref_cache[str(job["ref_id"])]
        ref_t_fmt = p0.f5_ref_text(rtxt)
        gen_t = str(job["text"])
        ref_frames = len(rw) // int(p0.F5_HOP)
        dur_frames = compute_arm_b_untoned_duration_frames(
            ref_frames,
            ref_t_fmt,
            gen_t,
            speed=float(job.get("speed", 1.0)),
            min_duration_s=float(job.get("min_duration_s", 2.2)),
            sr=int(p0.F5_SR),
            hop_length=int(p0.F5_HOP),
        )
        char_lists = convert_char_to_pinyin([ref_t_fmt + gen_t])
        d_eff = max(int(dur_frames), len(char_lists[0]) + 1, ref_frames + 1)
        cond = torch.from_numpy(rw).to(f5.device).unsqueeze(0)
        dur_t = torch.tensor([d_eff], dtype=torch.long, device=f5.device)

        base_seed = int(job.get("seed", 42))
        min_voiced_frac = float(job["min_voiced_frac"]) if job.get("min_voiced_frac") is not None else None
        max_retries = max(0, int(job.get("max_retries", 2 if min_voiced_frac is not None else 0)))

        attempt = 0
        best_wav: np.ndarray | None = None
        best_vf: float | None = None
        while True:
            cur_seed = base_seed + attempt * 1009
            with torch.inference_mode():
                mel, _ = f5.model.sample(
                    cond=cond,
                    text=char_lists,
                    duration=dur_t,
                    steps=int(job.get("num_step", 32)),
                    cfg_strength=float(job.get("guidance_scale", 2.0)),
                    sway_sampling_coef=-1.0,
                    seed=cur_seed,
                )
                mel = mel.to(torch.float32)
                w_out = f5.vocoder.decode(mel[0:1, ref_frames:d_eff].permute(0, 2, 1))
                w_np = w_out.squeeze().float().cpu().numpy()
                if rrms < 0.1:
                    w_np = w_np * rrms / 0.1
            wav_f32 = np.asarray(w_np, dtype=np.float32).reshape(-1)
            trimmed = W2.trim_generated_audio_f32(
                wav_f32,
                int(p0.F5_SR),
                max_internal_pause_ms=480.0,
                target_internal_pause_ms=340.0,
                soften_tail_cliff=True,
            )
            if isinstance(trimmed, tuple):
                trimmed = trimmed[0]
            vf = W3W._estimate_fast_voiced_frac(trimmed, int(p0.F5_SR)) if min_voiced_frac is not None else None
            if best_wav is None or (vf is not None and (best_vf is None or vf > best_vf)):
                best_wav = trimmed
                best_vf = vf
            if min_voiced_frac is None or (vf is not None and vf >= min_voiced_frac) or attempt >= max_retries:
                break
            attempt += 1
            n_retries_total += 1

        assert best_wav is not None
        W3W._write_wav_pcm16_atomic(wav_p, best_wav, int(p0.F5_SR))
        n_done += 1

    out_sum = {
        "status": "ok",
        "arm": "arm_b",
        "ckpt_path": str(args.ckpt_path),
        "n_jobs": len(jobs),
        "n_done": n_done,
        "n_retries_total": n_retries_total,
    }
    if args.summary_json:
        write_json_atomic(args.summary_json, out_sum)
    print(json.dumps(out_sum, indent=2))
    return 0


def cmd_summarize_step40(args: argparse.Namespace) -> int:
    arm_inputs: dict[str, dict[str, str | None]] = {}
    for arm_name, prefix in (
        ("arm0", "arm0"),
        ("arm_a", "arm_a"),
        ("arm_b", "arm_b"),
        ("vrpo_s300_ref", "ref32c"),
    ):
        ev = getattr(args, f"{prefix}_eval", None)
        cf = getattr(args, f"{prefix}_cf40", None)
        ac = getattr(args, f"{prefix}_accent", None)
        wd = getattr(args, f"{prefix}_wav_dir", None)
        if any(x is not None for x in (ev, cf, ac, wd)):
            arm_inputs[arm_name] = {
                "eval_json": ev,
                "cf40_json": cf,
                "accent_json": ac,
                "eval_wav_dir": wd,
            }
    if not arm_inputs:
        raise SystemExit("error: provide at least one arm's eval/cf40/accent inputs")
    summary = summarize_step40(
        arm_inputs=arm_inputs,
        out_dir=args.out_dir,
        ear_out_dir=args.ear_out_dir,
        require_all_7=not bool(args.allow_partial_ear_check),
    )
    print(json.dumps(summary["decision"], indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("prepare-atomic-init-ckpt", help="Register 3 atomic tokens, audit, resize & init Arm A ckpt")
    pi.add_argument("--base-repo", default=OMNIVOICE_BASE_REPO)
    pi.add_argument("--subfolder", default=OMNIVOICE_BASE_SUBFOLDER)
    pi.add_argument("--eval30-json", default=str(DEFAULT_EVAL30_PATH))
    pi.add_argument("--cf40-json", default=str(DEFAULT_CF40_PATH))
    pi.add_argument("--ref-text-file", default=None)
    pi.add_argument("--seed", type=int, default=42)
    pi.add_argument("--out-dir", required=True)

    pa = sub.add_parser("audit-tokenizer", help="Assert Arm A tokenizer invariants on Eval-30 + CF-40 + ref")
    pa.add_argument("--tokenizer-path", required=True)
    pa.add_argument("--subfolder", default=None)
    pa.add_argument("--register-if-missing", action="store_true")
    pa.add_argument("--eval30-json", default=str(DEFAULT_EVAL30_PATH))
    pa.add_argument("--cf40-json", default=str(DEFAULT_CF40_PATH))
    pa.add_argument("--ref-text-file", default=None)
    pa.add_argument("--out-json", default=None)

    pd = sub.add_parser("prepare-shared-data", help="Prepare 4-shard jw_twi 24kHz leak-excluded slice")
    pd.add_argument("--out-dir", required=True)
    pd.add_argument("--jw-parquet-files", nargs="*", default=None)
    pd.add_argument("--max-shards", type=int, default=4)
    pd.add_argument("--waxal-aka-test-file", default=None)
    pd.add_argument("--eval30-json", default=str(DEFAULT_EVAL30_PATH))
    pd.add_argument("--eval220-tsv", default=str(DEFAULT_EVAL220_PATH))
    pd.add_argument("--cf40-json", default=str(DEFAULT_CF40_PATH))
    pd.add_argument("--no-exclude-waxal-test", action="store_true")
    pd.add_argument("--min-sec", type=float, default=1.0)
    pd.add_argument("--max-sec", type=float, default=20.0)
    pd.add_argument("--limit", type=int, default=0)

    pr = sub.add_parser("rewrite-atomic-shards", help="Rewrite cached OmniVoice Higgs token shards to atomic notation")
    pr.add_argument("--tokens-dir", required=True)
    pr.add_argument("--v3-predictions-jsonl", default=None)
    pr.add_argument("--waxal-aka-test-file", default=None)
    pr.add_argument("--eval30-json", default=None)
    pr.add_argument("--eval220-tsv", default=None)
    pr.add_argument("--cf40-json", default=None)
    pr.add_argument("--no-exclude-waxal-test", action="store_true")
    pr.add_argument("--no-exclusions", action="store_true")
    pr.add_argument("--out-stats-json", default=None)

    pc = sub.add_parser("build-arm-a-config", help="Write Arm A Full-SFT train_config.json & 50/50 data_config.json")
    pc.add_argument("--init-ckpt", required=True)
    pc.add_argument("--train-out-dir", required=True)
    pc.add_argument("--waxal-train-lst", required=True)
    pc.add_argument("--jw-train-lst", required=True)
    pc.add_argument("--dev-lst", default=None)
    pc.add_argument("--config-out-dir", required=True)
    pc.add_argument("--steps", type=int, default=400)
    pc.add_argument("--save-steps", type=int, default=200)
    pc.add_argument("--eval-steps", type=int, default=200)
    pc.add_argument("--keep-last-n-checkpoints", type=int, default=2)
    pc.add_argument("--lr", type=float, default=1.5e-5)
    pc.add_argument("--warmup-ratio", type=float, default=0.08)
    pc.add_argument("--batch-tokens", type=int, default=8192)
    pc.add_argument("--grad-accum", type=int, default=1)
    pc.add_argument("--seed", type=int, default=42)
    pc.add_argument("--waxal-repeat", type=int, default=1)
    pc.add_argument("--jw-repeat", type=int, default=1)
    pc.add_argument("--jw-dataset-name", default="jw_twi_4shards_atomic_v3_2cl")
    pc.add_argument("--resume-from", default=None)

    pb = sub.add_parser("build-arm-b-commands", help="Emit Arm B F5-TTS Chao-toned prepare & train commands")
    pb.add_argument("--python-exe", default=sys.executable)
    pb.add_argument("--chao-folder", required=True)
    pb.add_argument("--f5-data-out", required=True)
    pb.add_argument("--f5-ckpt-out", required=True)
    pb.add_argument("--init-ckpt", required=True)
    pb.add_argument("--init-vocab", required=True)
    pb.add_argument("--backup-dir", default=None)
    pb.add_argument("--name", default="wave4_step40_arm_b_chao")
    pb.add_argument("--epochs", type=int, default=3)
    pb.add_argument("--lr", type=float, default=1e-5)
    pb.add_argument("--warmup", type=int, default=120)
    pb.add_argument("--batch-frames", type=int, default=8000)
    pb.add_argument("--grad-accum", type=int, default=2)
    pb.add_argument("--cu-cap", type=float, default=2.5)
    pb.add_argument("--cu-per-hour", type=float, default=9.6)
    pb.add_argument("--cu-reserve", type=float, default=0.5)
    pb.add_argument("--out-json", default=None)

    pso = sub.add_parser("synth-omnivoice-arm", help="Single-load OmniVoice eval synth for Arm 0 or Arm A")
    pso.add_argument("--arm", choices=("arm0", "arm_a"), required=True)
    pso.add_argument("--manifest", required=True)
    pso.add_argument("--ckpt-dir", required=True)
    pso.add_argument("--subfolder", default=None)
    pso.add_argument("--device", default="cuda")
    pso.add_argument("--summary-json", default=None)
    pso.add_argument("--force", action="store_true")

    psf = sub.add_parser("synth-f5-arm", help="Single-load F5-TTS eval synth for Arm B (Chao-toned)")
    psf.add_argument("--manifest", required=True)
    psf.add_argument("--ckpt-path", required=True)
    psf.add_argument("--vocab-path", required=True)
    psf.add_argument("--device", default="cuda")
    psf.add_argument("--summary-json", default=None)
    psf.add_argument("--force", action="store_true")

    ps = sub.add_parser("summarize-step40", help="Unified Step 4.0 comparison summarizer + 7 ear-check WAV export")
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--ear-out-dir", default=None)
    ps.add_argument("--allow-partial-ear-check", action="store_true")
    for prefix in ("arm0", "arm_a", "arm_b", "ref32c"):
        flag_pfx = prefix.replace("_", "-")
        ps.add_argument(f"--{flag_pfx}-eval", dest=f"{prefix}_eval", default=None)
        ps.add_argument(f"--{flag_pfx}-cf40", dest=f"{prefix}_cf40", default=None)
        ps.add_argument(f"--{flag_pfx}-accent", dest=f"{prefix}_accent", default=None)
        ps.add_argument(f"--{flag_pfx}-wav-dir", dest=f"{prefix}_wav_dir", default=None)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dispatch = {
        "prepare-atomic-init-ckpt": cmd_prepare_atomic_init_ckpt,
        "audit-tokenizer": cmd_audit_tokenizer,
        "prepare-shared-data": cmd_prepare_shared_data,
        "rewrite-atomic-shards": cmd_rewrite_atomic_shards,
        "build-arm-a-config": cmd_build_arm_a_config,
        "build-arm-b-commands": cmd_build_arm_b_commands,
        "synth-omnivoice-arm": cmd_synth_omnivoice_arm,
        "synth-f5-arm": cmd_synth_f5_arm,
        "summarize-step40": cmd_summarize_step40,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
