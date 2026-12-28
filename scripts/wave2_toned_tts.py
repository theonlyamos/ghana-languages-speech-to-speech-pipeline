#!/usr/bin/env python3
"""Stage 3 Wave 2 Step 2.3 — 100%-Toned Twi TTS Adaptation & Counterfactual Tone-Swap Evaluator.

Consumes Step 2.1's 100%-toned JSONL training manifest and Step 2.2's ByT5 diacritized
inference prompts to adapt and evaluate two TTS backbones under the strict 100%-consistency law:

  1. `omnivoice` (`ghananlpcommunity/omnivoice-ghana` checkpoint-45000 / `k2-fsa/OmniVoice`):
     Carries forward all Stage 3 Wave 1 verified fixes:
       - `mixed_precision="bf16"`, `allow_tf32=True`, `attn_implementation="sdpa"`
       - Py3.13 `torchaudio.load -> soundfile` `.pth` + `sitecustomize.py` hook
       - Primary ref `waxal_s4_twi_968` (`-20 dBFS`), `denoise=False`, `clean_trim=True`,
         `postprocess_output=False`, dynamic `LANG_IDS.add("twi-asante")`, and
         `torch.inference_mode()` around both `create_voice_clone_prompt()` and `generate()`.
       - LoRA (`r=16`, `alpha=32`, 1,500 steps) or Full SFT (`lr=1e-5`, 1,000 steps).
  2. `voxcpm2` (`ghananlpcommunity/VoxCPM2-Ghana` / `openbmb/VoxCPM2`):
     - Direct toned orthography (or ASCII-tag fallback) with `normalize=False` and strict
       prohibition against tone-stripping `africa-g2p` / `ghana-g2p`.
     - `-16.0 dBFS` matched loudness on reference & training audio.
     - LoRA (`r=64`, `alpha=128`, `enable_lm=True`, `enable_dit=True`, `enable_proj=True`)
       or Full SFT (`num_iters == max_steps`, `max_grad_norm=1.0`, `TORCHDYNAMO_DISABLE=1`).

Enforces:
  - **100%-Consistency Law:** Every training transcript, every inference prompt, and every
    cloning reference transcript must carry surface tone marks (`á/à/ɛ́/ɛ̀/ɔ́/ɔ̀/ꜜ` + syllabic
    nasals `ḿ/m̀/ń/ǹ`, or explicit ASCII tags `a:H/a:L/a:!H`). Fails fast on untoned text or
    tone-stripping G2P pipelines (`africa-g2p` / `ghana-g2p`).
  - **Tokenizer Tone-Coverage Gate:** Audits the backbone tokenizer for zero `<unk>` drops,
    zero silent accent-stripping, and distinct token IDs across Twi tonal minimal pairs;
    automatically falls back to lossless ASCII-tag notation (`a:H`, `a:L`, `a:!H`) if needed.
  - **Kill-Gate 2.3 (Counterfactual Tone-Swap Test + Eval v2 Combined Gate):**
    For each item in `results/stage3_eval_v2/minimal_pairs_40.json`, synthesizes the original
    toned sentence AND a counterfactual sentence with `H<->L` flipped on `target_word`,
    measures signed `ΔF0` (semitones) on the target word window (with carrier localization
    check), and combines with Eval v2 (`unit_r`, 2-class H/L `tone_bacc`, Tier-4 voice-quality
    guardrail, and Griot CER guardrail).

CLI subcommands:
  install-py313-patch          Install Py3.13 torchaudio.load -> soundfile hook into a venv
  validate-data                Enforce 100%-consistency law on Step 2.1 JSONL / Step 2.2 prompts
  check-tokenizer              Audit backbone tokenizer coverage of toned Twi characters
  prepare-data                 Validate & export toned training manifests for omnivoice / voxcpm2
  build-train-config           Emit validated OmniVoice JSON or VoxCPM2 YAML training config
  train                        Resume-safe training with 30-min Drive backups & CU watchdog
  build-counterfactual-prompts Build H<->L counterfactual tone-swap pairs from minimal_pairs_40.json
  eval-kill-gate               Run Kill-Gate 2.3 (`--phase {synth,score,all}`) & write report
  extract-oracle-tones         Extract oracle surface tones for Eval-30 real clips (+ optional ref WAV)
  synth-eval30                 Synthesize Eval-30 toned prompts as `{k:03d}.wav` (resume-safe)
  summarize-probe              Summarize Step 2.3 Capped Oracle-Tone Probe results & ear-test bundle
  split-ref-sentence           Split multi-sentence ref text at first sentence boundary
  extract-backup-ckpt          Extract weights/configs from a backup checkpoint tar (safe, atomic)
  summarize-cer-diag           Aggregate CER & truncation diagnostic outputs across arms
  export-shard-texts           Export untoned texts from cached OmniVoice Higgs token shard JSONLs
  rewrite-token-shards         Rewrite token shard JSONLs into pure 2-class oracle & v3 manifests
  summarize-exposure-v2        Aggregate Step 2.3 v2 Exposure-Bias TTS retrain arms & select winner
  merge-checkpoints            Merge two safetensors checkpoints via linear or SLERP weight soup

All heavy ML imports (`torch`, `torchaudio`, `transformers`, `accelerate`, `peft`, `omnivoice`,
`voxcpm`, `huggingface_hub`) are strictly lazy so CPU unit tests run without GPU packages.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Optional sibling modules from Wave 0 / Wave 1 branches (graceful fallback when absent)
try:
    import twi_tone_bootstrap as _TB  # type: ignore[import-not-found]
except ImportError:
    _TB = None

try:
    import stage3_eval_v2 as _EV2  # type: ignore[import-not-found]
except ImportError:
    _EV2 = None

try:
    import train_tts_omnivoice as _OV_TRAIN  # type: ignore[import-not-found]
except ImportError:
    _OV_TRAIN = None

try:
    import stage3_wave1_omnivoice_eval as _OV_EVAL  # type: ignore[import-not-found]
except ImportError:
    _OV_EVAL = None


# ---------------------------------------------------------------------------
# Constants: Tone Inventory, Backbones, Guardrails & Wave 1/2 Contracts
# ---------------------------------------------------------------------------
SUPPORTED_BACKBONES: tuple[str, str] = ("omnivoice", "voxcpm2")
TRAIN_MODES: tuple[str, str] = ("lora", "full_sft")
SYNTH_MODES: tuple[str, str, str] = ("lora", "full_sft", "zero_shot")
SUPPORTED_MODES: tuple[str, str] = TRAIN_MODES
SUPPORTED_TONE_STYLES: tuple[str, str] = ("unicode", "ascii")
SUPPORTED_DURATION_MODES: tuple[str, ...] = ("auto", "untoned_weight", "floor", "short_floor_only")
DEFAULT_SHORT_FLOOR_MIN_DURATION_S: float = 2.2
PRODUCTION_INFERENCE_DEFAULTS: dict[str, Any] = {
    "duration_mode": "short_floor_only",
    "min_duration_s": DEFAULT_SHORT_FLOOR_MIN_DURATION_S,
    "auto_split_ref": True,
    "preprocess_prompt": True,
    "speed": 1.0,
}

# Wave 3 Step 3.0 relaxed trimmer & tail-cliff softener opt-in defaults
WAVE3_MAX_INTERNAL_PAUSE_MS: float = 480.0
WAVE3_TARGET_INTERNAL_PAUSE_MS: float = 340.0
WAVE3_SOFTEN_TAIL_CLIFF: bool = True

# Default model IDs & upstream pins
OMNIVOICE_GHANA_REPO = "ghananlpcommunity/omnivoice-ghana"
OMNIVOICE_GHANA_SUBFOLDER = "checkpoint-45000"
OMNIVOICE_BASE_REPO = "k2-fsa/OmniVoice"
OMNIVOICE_UPSTREAM_PIN = "omnivoice[lora] @ git+https://github.com/k2-fsa/OmniVoice.git@e3c7218c3b"
HIGGS_TOKENIZER_PATH = "bosonai/higgs-audio-v2-tokenizer"
OMNIVOICE_LANG_ID = "twi-asante"
OMNIVOICE_PRIMARY_REF = "waxal_s4_twi_968"
OMNIVOICE_REF_TARGET_DBFS = -20.0
OMNIVOICE_SR = 24000

VOXCPM2_GHANA_REPO = "ghananlpcommunity/VoxCPM2-Ghana"
VOXCPM2_BASE_REPO = "openbmb/VoxCPM2"
VOXCPM2_TARGET_DBFS = -16.0
VOXCPM2_SR = 48000
VOXCPM2_LORA_R = 64
VOXCPM2_LORA_ALPHA = 128

DEFAULT_EXCLUDED_SPEAKER_UTT_IDS: tuple[str, ...] = ("twi_898", "twi_50", "twi_968")
DEFAULT_MINIMAL_PAIRS = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"
DEFAULT_EVAL_SENTENCES = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_DRIVE_SUBDIR = "ghana_sts/tts_stage3/wave2_tone/tts"

DEFAULT_CU_CAP = 45.0        # Step 2.3 budget band: 30-55 CU on A100
CU_CAP_MIN_RECOMMENDED = 30.0
CU_CAP_MAX_RECOMMENDED = 55.0
DEFAULT_CU_PER_HOUR = 9.6    # Colab A100-40GB rate
DEFAULT_BACKUP_INTERVAL_MINUTES = 30.0

# Forbidden tone-stripping G2P / phonemizer identifiers
FORBIDDEN_G2P_NAMES: tuple[str, ...] = (
    "africa-g2p",
    "africa_g2p",
    "africag2p",
    "ghana-g2p",
    "ghana_g2p",
    "ghanag2p",
)

# Akan Tone Notation Constants (aligned 1-to-1 with scripts/twi_tone_bootstrap.py)
COMBINING_GRAVE = "\u0300"
COMBINING_ACUTE = "\u0301"
COMBINING_CIRCUMFLEX = "\u0302"
COMBINING_MACRON = "\u0304"
COMBINING_DOUBLE_ACUTE = "\u030B"
COMBINING_CARON = "\u030C"
COMBINING_DOUBLE_GRAVE = "\u030F"
DOWNSTEP_SIGN = "\uA71C"  # ꜜ MODIFIER LETTER RAISED DOWN ARROW

TONE_COMBINING_MARKS: frozenset[str] = frozenset(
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
VALID_TONE_LABELS: frozenset[str] = frozenset({"H", "L", "!H"})
AKAN_VOWELS: frozenset[str] = frozenset("aAeEɛƐiIoOɔƆuU")
AKAN_NASALS: frozenset[str] = frozenset("mMnN")
AKAN_TBU_CHARS: frozenset[str] = AKAN_VOWELS | AKAN_NASALS

# Required toned Twi grapheme inventory for tokenizer coverage audit
REQUIRED_TONED_UNICODE_GRAPHEMES: tuple[str, ...] = (
    "á",
    "à",
    "é",
    "è",
    "ɛ\u0301",
    "ɛ\u0300",
    "í",
    "ì",
    "ó",
    "ò",
    "ɔ\u0301",
    "ɔ\u0300",
    "ú",
    "ù",
    "ḿ",
    "m\u0300",
    "ń",
    "ǹ",
    DOWNSTEP_SIGN,
    "á" + DOWNSTEP_SIGN,
    "ɛ\u0301" + DOWNSTEP_SIGN,
    "ɔ\u0301" + DOWNSTEP_SIGN,
)

# Minimal-pair distinction probes for tokenizer audit
TOKENIZER_MINIMAL_PAIR_PROBES_UNICODE: tuple[tuple[str, str], ...] = (
    ("pápá", "pàpà"),
    ("pàpá", "pápá"),
    ("tɔ\u0301", "tɔ\u0300"),
    ("hyɛ\u0301", "hyɛ\u0300"),
    ("dá", "dà"),
    ("dán", "dá" + DOWNSTEP_SIGN + "n"),
    ("ɔ\u0300ǹkɔ\u0301", "ɔ\u0300ńkɔ\u0300"),
)

TOKENIZER_MINIMAL_PAIR_PROBES_ASCII: tuple[tuple[str, str], ...] = (
    ("pa:Hpa:H", "pa:Lpa:L"),
    ("pa:Lpa:H", "pa:Hpa:H"),
    ("tɔ:H", "tɔ:L"),
    ("hyɛ:H", "hyɛ:L"),
    ("da:H", "da:L"),
    ("da:Hn", "da:!Hn"),
    ("ɔ:Ln:Lkɔ:H", "ɔ:Ln:Hkɔ:L"),
)

# Kill-Gate 2.3 Default Thresholds
KILL_GATE_DEFAULTS: dict[str, Any] = {
    "min_signed_delta_f0_st": 1.5,       # Target word counterfactual signed ΔF0 >= +1.5 st
    "min_flip_accuracy": 0.75,           # >= 75% of pairs flip F0 in the commanded direction
    "max_p_value": 0.05,                 # One-sided Wilcoxon/sign test p < 0.05
    "max_abs_carrier_delta_st": 1.5,     # Localization sanity: carrier outside target stays stable
    "min_eval_v2_unit_r": 0.45,          # Clear improvement over Wave 1 untoned OmniVoice (0.4004)
    "min_eval_v2_tone_bacc_2class": 0.72,  # Clear improvement over Wave 1 untoned OmniVoice (0.6818)
    "max_cer_pct": 15.0,                 # Locked Griot CER intelligibility guardrail
    "min_tier4_hnr_db": 13.0,            # Tier-4 voice quality HNR floor
    "max_tier4_pitch_glitch_rate": 0.004,  # Tier-4 pitch glitch ceiling
    "min_tier4_on_means_pass": 4,        # At least 4/6 Tier-4 on-means axes in target corridor
}

# Tier-4 targets (mirrored from stage3_eval_v2.py)
TIER4_TARGETS: dict[str, Any] = (
    dict(_EV2.TIER4_TARGETS)
    if _EV2 is not None and hasattr(_EV2, "TIER4_TARGETS")
    else {
        "artic_rate_nuclei_s": (4.3, 5.5),
        "rf_range_st": (11.0, 15.0),
        "rf_resid_sd": (3.2, 4.3),
        "hnr_db_min": 13.0,
        "pitch_glitch_rate_max": 0.004,
        "spectral_slope_db_khz": (-7.5, -5.0),
    }
)

# Common field aliases accepted from Step 2.1 / Step 2.2 manifests
TONED_TEXT_KEYS: tuple[str, ...] = (
    "toned_text",
    "toned_unicode",
    "toned_ascii",
    "text_toned",
    "diacritized_text",
    "twi_text_toned",
    "text",
)
AUDIO_PATH_KEYS: tuple[str, ...] = (
    "audio_path",
    "audio",
    "wav_path",
    "path",
)
UNTONED_TEXT_KEYS: tuple[str, ...] = (
    "untoned_text",
    "text_untoned",
    "raw_text",
    "twi_text",
)

_ASCII_TONE_TAG_RE = re.compile(r"(?<=[AaEeƐɛIiOoƆɔUuMmNn]):(?:!H|H|L)")
_ASCII_TONE_TOKEN_RE = re.compile(r"([AaEeƐɛIiOoƆɔUuMmNn]):(!H|H|L)")
_WORD_CHAR_RE = re.compile(r"[A-Za-zƐɛƆɔ]")
_CKPT_STEP_RE = re.compile(r"(?:checkpoint[-_]|step[-_])(\d+)$")

# Wave 1 OmniVoice training defaults (carried forward verbatim)
OMNIVOICE_COMMON_TRAIN_CONFIG: dict[str, Any] = {
    "llm_name_or_path": "Qwen/Qwen3-0.6B",
    "audio_vocab_size": 1025,
    "audio_mask_id": 1024,
    "num_audio_codebook": 8,
    "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2],
    "drop_cond_ratio": 0.1,
    "prompt_ratio_range": [0.0, 0.3],
    "mask_ratio_range": [0.0, 1.0],
    "language_ratio": 0.8,
    "use_pinyin_ratio": 0.0,
    "instruct_ratio": 0.0,
    "only_instruct_ratio": 0.0,
    "resume_from_checkpoint": None,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "lr_scheduler_type": "cosine",
    "warmup_type": "ratio",
    "warmup_ratio": 0.05,
    "batch_tokens": 8192,
    "gradient_accumulation_steps": 1,
    "num_workers": 4,
    "mixed_precision": "bf16",
    "allow_tf32": True,
    "use_deepspeed": False,
    "deepspeed_config": None,
    "attn_implementation": "sdpa",
    "min_sample_tokens": 35,
    "max_sample_tokens": 2000,
    "max_batch_size": 64,
    "logging_steps": 25,
    "seed": 42,
}

OMNIVOICE_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "lora": {
        "use_lora": True,
        "learning_rate": 5e-5,
        "steps": 1500,
        "eval_steps": 250,
        "save_steps": 250,
        "keep_last_n_checkpoints": 2,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
    },
    "full_sft": {
        "use_lora": False,
        "learning_rate": 1e-5,
        "steps": 1000,
        "eval_steps": 200,
        "save_steps": 200,
        "keep_last_n_checkpoints": 1,
    },
}

# VoxCPM2 Step 2.3 defaults (-16 dBFS, r=64, enable_proj=True, NO africa-g2p)
VOXCPM2_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "lora": {
        "batch_size": 8,
        "grad_accum_steps": 2,
        "max_steps": 1500,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "log_interval": 25,
        "valid_interval": 100,
        "save_interval": 250,
        "max_grad_norm": 1.0,
        "max_batch_tokens": 8192,
        "sample_rate": VOXCPM2_SR,
        "out_sample_rate": VOXCPM2_SR,
        "num_workers": 2,
        "preprocessing_num_workers": 4,
        "lora": {
            "enable_lm": True,
            "enable_dit": True,
            "enable_proj": True,
            "r": VOXCPM2_LORA_R,
            "alpha": VOXCPM2_LORA_ALPHA,
            "dropout": 0.05,
        },
        "distribute": True,
    },
    "full_sft": {
        "batch_size": 8,
        "grad_accum_steps": 2,
        "max_steps": 800,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "warmup_steps": 50,
        "log_interval": 25,
        "valid_interval": 100,
        "save_interval": 200,
        "max_grad_norm": 1.0,
        "max_batch_tokens": 8192,
        "sample_rate": VOXCPM2_SR,
        "out_sample_rate": VOXCPM2_SR,
        "num_workers": 2,
        "preprocessing_num_workers": 4,
        "lora": None,
        "distribute": False,
    },
}

# Py3.13 torchaudio.load -> soundfile startup hook (carried forward from Wave 1)
PY313_PATCH_MARKER_START = "# >>> WAVE2_PY313_TORCHAUDIO_SOUNDFILE_PATCH >>>"
PY313_PATCH_MARKER_END = "# <<< WAVE2_PY313_TORCHAUDIO_SOUNDFILE_PATCH <<<"
PY313_PATCH_MODULE_NAME = "_wave2_py313_torchaudio_patch"
PY313_PATCH_PTH_LINE = f"import {PY313_PATCH_MODULE_NAME}\n"
PY313_SITECUSTOMIZE_BLOCK = f"""{PY313_PATCH_MARKER_START}
def _wave2_install_torchaudio_soundfile_patch():
    import os
    import sys
    import types

    def _patch_torchaudio_module(ta_mod):
        if ta_mod is None:
            return
        if not getattr(getattr(ta_mod, "load", None), "_wave2_sf_patched", False):
            def _sf_torchaudio_load(
                uri,
                frame_offset=0,
                num_frames=-1,
                normalize=True,
                channels_first=True,
                format=None,
                buffer_size=4096,
                backend=None,
                *args,
                **kwargs,
            ):
                import numpy as np
                import soundfile as sf
                import torch

                start = max(0, int(frame_offset or 0))
                stop = (
                    (start + int(num_frames))
                    if (num_frames is not None and int(num_frames) > 0)
                    else None
                )
                src = os.fspath(uri) if isinstance(uri, (str, os.PathLike)) else uri
                data, sr = sf.read(
                    src, start=start, stop=stop, dtype="float32", always_2d=True
                )
                tensor = torch.from_numpy(data.T.copy() if channels_first else data.copy())
                return tensor, int(sr)

            _sf_torchaudio_load._wave2_sf_patched = True
            ta_mod.load = _sf_torchaudio_load

        if not getattr(getattr(ta_mod, "save", None), "_wave2_sf_patched", False):
            def _sf_torchaudio_save(
                uri,
                src,
                sample_rate,
                channels_first=True,
                format=None,
                encoding=None,
                bits_per_sample=None,
                buffer_size=4096,
                backend=None,
                compression=None,
                *args,
                **kwargs,
            ):
                import numpy as np
                import soundfile as sf

                arr = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
                arr = np.asarray(arr, dtype=np.float32)
                if channels_first and arr.ndim == 2:
                    arr = arr.T
                dst = os.fspath(uri) if isinstance(uri, (str, os.PathLike)) else uri
                sf_kwargs = {{}}
                if format is not None:
                    sf_kwargs["format"] = format
                sf.write(dst, arr, int(sample_rate), **sf_kwargs)

            _sf_torchaudio_save._wave2_sf_patched = True
            ta_mod.save = _sf_torchaudio_save

        if not hasattr(ta_mod, "info"):
            def _sf_torchaudio_info(uri, format=None, buffer_size=4096, backend=None):
                import soundfile as sf

                src = os.fspath(uri) if isinstance(uri, (str, os.PathLike)) else uri
                info = sf.info(src)
                return types.SimpleNamespace(
                    sample_rate=int(info.samplerate),
                    num_frames=int(info.frames),
                    num_channels=int(info.channels),
                    bits_per_sample=0,
                    encoding=str(getattr(info, "subtype", "")),
                )

            _sf_torchaudio_info._wave2_sf_patched = True
            ta_mod.info = _sf_torchaudio_info

    existing = sys.modules.get("torchaudio")
    if existing is not None:
        _patch_torchaudio_module(existing)

    if any(getattr(f, "_wave2_ta_finder", False) for f in sys.meta_path):
        return

    class _Wave2TorchaudioLoader:
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            _patch_torchaudio_module(module)

        def load_module(self, fullname):
            mod = self._orig.load_module(fullname)
            _patch_torchaudio_module(mod)
            return mod

        def __getattr__(self, name):
            return getattr(self._orig, name)

    class _Wave2TorchaudioFinder:
        _wave2_ta_finder = True

        def __init__(self):
            self._in_find = False

        def find_spec(self, fullname, path, target=None):
            if fullname != "torchaudio" or self._in_find:
                return None
            self._in_find = True
            try:
                for finder in list(sys.meta_path):
                    if finder is self or getattr(finder, "_wave2_ta_finder", False):
                        continue
                    find_spec = getattr(finder, "find_spec", None)
                    if find_spec is None:
                        continue
                    spec = find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _Wave2TorchaudioLoader(spec.loader)
                        return spec
            finally:
                self._in_find = False
            return None

    sys.meta_path.insert(0, _Wave2TorchaudioFinder())


_wave2_install_torchaudio_soundfile_patch()
{PY313_PATCH_MARKER_END}
"""


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class ToneConsistencyError(ValueError):
    """Raised when the 100%-consistency law is violated (untoned text or tone-stripping G2P)."""


class TokenizerToneCoverageError(RuntimeError):
    """Raised when a tokenizer drops toned Twi characters to <unk> or strips tone contrasts."""


# ---------------------------------------------------------------------------
# Atomic I/O & JSON/JSONL Helpers
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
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


def write_text_atomic(path: Path | str, text: str) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def write_json_atomic(path: Path | str, obj: Any) -> Path:
    text = json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return write_text_atomic(path, text)


def write_jsonl_atomic(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> Path:
    lines = [
        json.dumps(_json_safe(dict(r)), ensure_ascii=False, allow_nan=False)
        for r in rows
    ]
    return write_text_atomic(path, "\n".join(lines) + ("\n" if lines else ""))


def copy_file_atomic(src: Path | str, dst: Path | str) -> Path:
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f"{dst_p.name}.tmp.{os.getpid()}")
    shutil.copy2(src_p, tmp)
    try:
        os.replace(tmp, dst_p)
    except OSError:
        dst_p.unlink(missing_ok=True)
        os.replace(tmp, dst_p)
    return dst_p


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on line {lineno} of {p}, got {type(obj).__name__}")
        rows.append(obj)
    return rows


def load_prompts_file(path: Path | str) -> list[dict[str, Any]]:
    """Load inference prompts from either JSONL or JSON (list or dict with 'prompts'/'sentences')."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if p.suffix.lower() == ".jsonl":
        return load_jsonl(p)
    data = json.loads(raw)
    if isinstance(data, list):
        return [dict(item) if isinstance(item, Mapping) else {"text": str(item)} for item in data]
    if isinstance(data, dict):
        for key in ("prompts", "sentences", "items", "records"):
            if isinstance(data.get(key), list):
                return [
                    dict(item) if isinstance(item, Mapping) else {"text": str(item)}
                    for item in data[key]
                ]
        # id -> text mapping
        return [{"id": str(k), "toned_text": str(v)} for k, v in data.items()]
    raise ValueError(f"Unsupported prompt file structure in {p}")


# ---------------------------------------------------------------------------
# 1. Akan TBU Detection, Tone Extraction, Conversion & Round-Trip Safety
# ---------------------------------------------------------------------------
def find_akan_tbu_positions(text: str) -> list[int]:
    """Return character indices of Akan tone-bearing units (TBUs) in untoned `text`.

    Mirrors `twi_tone_bootstrap.find_akan_tbu_positions`: all Akan vowels (`a,e,ɛ,i,o,ɔ,u`)
    plus syllabic nasals (`m,n` not preceding a vowel and not part of onset `ny`/`nw` + vowel).
    """
    if _TB is not None and hasattr(_TB, "find_akan_tbu_positions"):
        return list(_TB.find_akan_tbu_positions(text))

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


def strip_surface_tones(toned_text: str, *, style: str = "auto") -> str:
    """Deterministically strip Unicode and/or ASCII Akan surface tone marks."""
    if _TB is not None and hasattr(_TB, "strip_surface_tones"):
        return str(_TB.strip_surface_tones(toned_text, style=style))

    if style not in ("auto", "unicode", "ascii"):
        raise ValueError(f"Unsupported strip style: {style!r}")
    text = toned_text
    if style in ("auto", "ascii"):
        text = _ASCII_TONE_TAG_RE.sub("", text)
    if style in ("auto", "unicode"):
        text = text.replace(DOWNSTEP_SIGN, "")
        nfd = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in nfd if ch not in TONE_COMBINING_MARKS)
        text = unicodedata.normalize("NFC", stripped)
    return text


def strip_downstep_markers(text: str) -> str:
    """Strip downstep sign (ꜜ, U+A71C) and map `:!H` -> `:H` while keeping all H/L valid."""
    text = text.replace(DOWNSTEP_SIGN, "")
    text = text.replace(":!H", ":H")
    return text


def normalize_toned_text(text: str, *, strip_downstep: bool = False, unicode_form: str = "preserve") -> str:
    """Apply optional downstep stripping and Unicode normalization to toned text."""
    if strip_downstep:
        text = strip_downstep_markers(text)
    if unicode_form == "nfc":
        text = unicodedata.normalize("NFC", text)
    elif unicode_form == "nfd":
        text = unicodedata.normalize("NFD", text)
    elif unicode_form != "preserve":
        raise ValueError(f"Unsupported unicode_form: {unicode_form!r}")
    return text


def apply_surface_tones(
    text: str,
    tones: Sequence[str | None],
    *,
    style: str = "unicode",
    strict: bool = False,
) -> str:
    """Apply surface tone labels (`H`, `L`, `!H`) to Akan TBUs in `text`."""
    if _TB is not None and hasattr(_TB, "apply_surface_tones"):
        return str(_TB.apply_surface_tones(text, tones, style=style, strict=strict))

    if style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported tone style: {style!r}")
    tbu_positions = find_akan_tbu_positions(text)
    if strict and len(tones) != len(tbu_positions):
        raise ValueError(
            f"Tone count ({len(tones)}) != Akan TBU count ({len(tbu_positions)}) in {text!r}"
        )
    pos_to_tone: dict[int, str] = {}
    for pos, tone in zip(tbu_positions, tones):
        if tone is None:
            continue
        if tone not in VALID_TONE_LABELS:
            raise ValueError(f"Invalid Akan tone label {tone!r}")
        pos_to_tone[pos] = tone

    out: list[str] = []
    for idx, ch in enumerate(text):
        tone = pos_to_tone.get(idx)
        if tone is None:
            out.append(ch)
            continue
        if style == "ascii":
            out.append(f"{ch}:{tone}")
        elif tone == "H":
            out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE))
        elif tone == "L":
            out.append(unicodedata.normalize("NFC", ch + COMBINING_GRAVE))
        else:  # "!H"
            out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE) + DOWNSTEP_SIGN)
    return "".join(out)


def _split_nfd_clusters(nfd_text: str) -> list[tuple[str, list[str]]]:
    clusters: list[tuple[str, list[str]]] = []
    for ch in nfd_text:
        if unicodedata.category(ch).startswith("M"):
            if clusters:
                clusters[-1][1].append(ch)
        else:
            clusters.append((ch, []))
    return clusters


def extract_surface_tones(toned_text: str) -> dict[str, Any]:
    """Parse a toned Akan string (Unicode or ASCII) into base text, detected style, and TBU tones.

    Returns:
      {
        "base_text": str,
        "detected_style": "unicode" | "ascii" | "mixed" | "none",
        "tbu_positions": list[int],
        "tbu_tones": list[str | None],      # aligned 1-to-1 with tbu_positions
        "marked_tbu_count": int,
        "total_tbu_count": int,
        "tbu_coverage": float,              # 1.0 if all TBUs toned (or 0 TBUs)
        "unicode_mark_count": int,
        "ascii_tag_count": int,
      }
    """
    ascii_matches = list(_ASCII_TONE_TOKEN_RE.finditer(toned_text))
    ascii_count = len(ascii_matches)

    nfd = unicodedata.normalize("NFD", toned_text)
    unicode_count = sum(1 for ch in nfd if ch in TONE_COMBINING_MARKS) + toned_text.count(DOWNSTEP_SIGN)

    if ascii_count > 0 and unicode_count > 0:
        detected_style = "mixed"
    elif ascii_count > 0:
        detected_style = "ascii"
    elif unicode_count > 0:
        detected_style = "unicode"
    else:
        detected_style = "none"

    # Build character-level (base_char, tone_label | None) stream so every base character index
    # maps deterministically to its attached tone mark.
    base_chars: list[str] = []
    char_tones: list[str | None] = []

    i = 0
    n = len(toned_text)
    pending_pre_downstep = False
    while i < n:
        ch = toned_text[i]
        # Check for pre-posed downstep sign `ꜜ` before a toned vowel
        if ch == DOWNSTEP_SIGN:
            # Post-posed downstep immediately following an already-emitted H vowel (`áꜜ`)
            if char_tones and char_tones[-1] == "H":
                char_tones[-1] = "!H"
            else:
                pending_pre_downstep = True
            i += 1
            continue

        # Check for ASCII tag `x:H`, `x:L`, `x:!H`
        if ch in AKAN_TBU_CHARS and i + 1 < n and toned_text[i + 1] == ":":
            if toned_text.startswith(":!H", i + 1):
                base_chars.append(ch)
                char_tones.append("!H")
                pending_pre_downstep = False
                i += 4
                continue
            if toned_text.startswith(":H", i + 1):
                base_chars.append(ch)
                char_tones.append("!H" if pending_pre_downstep else "H")
                pending_pre_downstep = False
                i += 3
                continue
            if toned_text.startswith(":L", i + 1):
                base_chars.append(ch)
                char_tones.append("L")
                pending_pre_downstep = False
                i += 3
                continue

        # Collect one base char + any following combining marks
        j = i + 1
        while j < n and unicodedata.category(toned_text[j]).startswith("M"):
            j += 1
        seg = toned_text[i:j]
        seg_nfd = unicodedata.normalize("NFD", seg)
        seg_clusters = _split_nfd_clusters(seg_nfd)
        for base, marks in seg_clusters:
            tone_lbl: str | None = None
            non_tone_marks: list[str] = []
            for m in marks:
                if m in (COMBINING_ACUTE, COMBINING_DOUBLE_ACUTE):
                    tone_lbl = "!H" if pending_pre_downstep else "H"
                    pending_pre_downstep = False
                elif m in (COMBINING_GRAVE, COMBINING_DOUBLE_GRAVE):
                    tone_lbl = "L"
                    pending_pre_downstep = False
                elif m == COMBINING_MACRON:
                    tone_lbl = "!H"
                    pending_pre_downstep = False
                elif m in TONE_COMBINING_MARKS:
                    tone_lbl = "H"
                    pending_pre_downstep = False
                else:
                    non_tone_marks.append(m)
            recomposed = unicodedata.normalize("NFC", base + "".join(non_tone_marks))
            base_chars.append(recomposed)
            char_tones.append(tone_lbl)
        i = j

    base_text = "".join(base_chars)
    tbu_positions = find_akan_tbu_positions(base_text)
    tbu_tones = [char_tones[pos] for pos in tbu_positions]
    marked_tbu = sum(1 for t in tbu_tones if t is not None)
    total_tbu = len(tbu_positions)
    coverage = (marked_tbu / total_tbu) if total_tbu > 0 else 1.0

    return {
        "base_text": base_text,
        "detected_style": detected_style,
        "tbu_positions": tbu_positions,
        "tbu_tones": tbu_tones,
        "marked_tbu_count": marked_tbu,
        "total_tbu_count": total_tbu,
        "tbu_coverage": float(coverage),
        "unicode_mark_count": int(unicode_count),
        "ascii_tag_count": int(ascii_count),
    }


def convert_tone_notation(toned_text: str, target_style: str) -> str:
    """Losslessly convert a toned Akan string between `'unicode'` and `'ascii'` notation."""
    if target_style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported target_style {target_style!r}; expected 'unicode' or 'ascii'")
    parsed = extract_surface_tones(toned_text)
    return apply_surface_tones(parsed["base_text"], parsed["tbu_tones"], style=target_style)


# ---------------------------------------------------------------------------
# 2. 100%-Consistency Law Validator & Tone-Stripping G2P Guard
# ---------------------------------------------------------------------------
def assert_no_tone_stripping_g2p(
    *,
    use_g2p: bool = False,
    g2p_backend: str | None = None,
    text_preprocessor: Callable[[str], str] | None = None,
) -> None:
    """Fail fast if a config or preprocessor routes toned Twi through `africa-g2p`/`ghana-g2p`
    or strips surface tone diacritics."""
    if use_g2p:
        raise ToneConsistencyError(
            "100%-consistency violation: tone-stripping G2P (`use_g2p=True`) is forbidden in "
            "Wave 2 Step 2.3. Feed toned Twi orthography (or ASCII-tag notation) directly."
        )
    if g2p_backend:
        norm = str(g2p_backend).strip().lower()
        if any(bad in norm for bad in FORBIDDEN_G2P_NAMES) or norm not in ("none", "off", "false", ""):
            raise ToneConsistencyError(
                f"100%-consistency violation: G2P backend {g2p_backend!r} strips Akan surface tones "
                f"(forbidden backends: {', '.join(FORBIDDEN_G2P_NAMES)})."
            )
    if text_preprocessor is not None:
        probe_a = "pápá tɔ\u0301 hyɛ\u0301"
        probe_b = "pàpà tɔ\u0300 hyɛ\u0300"
        out_a = str(text_preprocessor(probe_a))
        out_b = str(text_preprocessor(probe_b))
        info_a = extract_surface_tones(out_a)
        info_b = extract_surface_tones(out_b)
        if out_a == out_b or info_a["marked_tbu_count"] == 0 or info_b["marked_tbu_count"] == 0:
            raise ToneConsistencyError(
                "100%-consistency violation: text_preprocessor stripped surface tone diacritics "
                f"(probe {probe_a!r} -> {out_a!r}, {probe_b!r} -> {out_b!r})."
            )


def _extract_record_toned_text(
    record: Mapping[str, Any],
    *,
    preferred_style: str = "auto",
) -> tuple[str, str]:
    keys: tuple[str, ...]
    if preferred_style == "ascii":
        keys = ("toned_ascii", *TONED_TEXT_KEYS)
    elif preferred_style == "unicode":
        keys = ("toned_unicode", *TONED_TEXT_KEYS)
    else:
        keys = TONED_TEXT_KEYS
    for key in keys:
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip(), key
    return "", ""


def _extract_record_audio_path(record: Mapping[str, Any]) -> str:
    for key in AUDIO_PATH_KEYS:
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def validate_toned_text(
    text: str,
    *,
    expected_style: str = "auto",
    min_tbu_coverage: float = 0.85,
    require_all_tbus: bool = False,
    label: str = "text",
) -> dict[str, Any]:
    """Validate that a single transcript or prompt obeys the 100%-consistency tone law.

    - Raises `ToneConsistencyError` if `text` is empty, completely untoned, uses mixed
      Unicode+ASCII notation, mismatches `expected_style`, or falls below `min_tbu_coverage`.
    - Note: `min_tbu_coverage` defaults to 0.85 per utterance to allow rare non-Twi loanwords
      or unvoiced syllabic-nasal edge cases while strictly rejecting untoned utterances (`0.0`);
      set `require_all_tbus=True` (or `min_tbu_coverage=1.0`) for strict 100% TBU marking.
    """
    if expected_style not in ("auto", "unicode", "ascii"):
        raise ValueError(f"Unsupported expected_style: {expected_style!r}")

    cleaned = str(text or "").strip()
    if not cleaned:
        raise ToneConsistencyError(f"{label}: empty text violates 100%-consistency law")

    parsed = extract_surface_tones(cleaned)
    total_tbu = parsed["total_tbu_count"]
    marked_tbu = parsed["marked_tbu_count"]
    style = parsed["detected_style"]
    cov = parsed["tbu_coverage"]

    if total_tbu == 0:
        raise ToneConsistencyError(f"{label}: contains no Akan TBUs ({cleaned!r})")
    if style == "none" or marked_tbu == 0:
        raise ToneConsistencyError(
            f"{label}: untoned text violates 100%-consistency law ({cleaned!r})"
        )
    if style == "mixed":
        raise ToneConsistencyError(
            f"{label}: mixes Unicode diacritics and ASCII tone tags ({cleaned!r})"
        )
    if expected_style != "auto" and style != expected_style:
        raise ToneConsistencyError(
            f"{label}: detected tone style {style!r} does not match expected {expected_style!r} ({cleaned!r})"
        )

    eff_min = 1.0 if require_all_tbus else float(min_tbu_coverage)
    if cov + 1e-9 < eff_min:
        raise ToneConsistencyError(
            f"{label}: partial tone marking ({marked_tbu}/{total_tbu} TBUs = {cov:.1%} < {eff_min:.1%}) "
            f"violates 100%-consistency law ({cleaned!r})"
        )
    return parsed


def validate_toned_records(
    records: Sequence[Mapping[str, Any]],
    *,
    kind: str = "manifest",
    expected_style: str = "auto",
    min_tbu_coverage: float = 0.85,
    require_all_tbus: bool = False,
    require_consistent_style: bool = True,
    use_g2p: bool = False,
    g2p_backend: str | None = None,
    text_preprocessor: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Enforce the 100%-consistency law across 100% of training records or inference prompts.

    Fails fast on ANY untoned record, mixed notation, or tone-stripping G2P setting.
    """
    assert_no_tone_stripping_g2p(
        use_g2p=use_g2p,
        g2p_backend=g2p_backend,
        text_preprocessor=text_preprocessor,
    )
    if not records:
        raise ToneConsistencyError(f"{kind}: empty record set violates 100%-consistency law")

    styles_seen: set[str] = set()
    coverages: list[float] = []
    total_tbus = 0
    marked_tbus = 0
    violations: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("id") or rec.get("k") or f"row_{idx}")
        text, field_used = _extract_record_toned_text(rec, preferred_style=expected_style)
        if not text:
            violations.append({"index": idx, "id": rec_id, "reason": "missing_text"})
            continue
        try:
            info = validate_toned_text(
                text,
                expected_style=expected_style,
                min_tbu_coverage=min_tbu_coverage,
                require_all_tbus=require_all_tbus,
                label=f"{kind}[{idx}:{rec_id}]",
            )
        except ToneConsistencyError as exc:
            violations.append(
                {
                    "index": idx,
                    "id": rec_id,
                    "field": field_used,
                    "reason": str(exc),
                }
            )
            continue
        styles_seen.add(info["detected_style"])
        coverages.append(info["tbu_coverage"])
        total_tbus += info["total_tbu_count"]
        marked_tbus += info["marked_tbu_count"]

    if violations:
        preview = "; ".join(v["reason"] for v in violations[:3])
        raise ToneConsistencyError(
            f"100%-consistency law FAILED for {kind}: {len(violations)}/{len(records)} records "
            f"untoned or invalid. First errors: {preview}"
        )

    if require_consistent_style and len(styles_seen) > 1:
        raise ToneConsistencyError(
            f"100%-consistency law FAILED for {kind}: mixed tone notations across records "
            f"({sorted(styles_seen)}). Normalize entire set to one style ('unicode' or 'ascii')."
        )

    detected = next(iter(styles_seen)) if len(styles_seen) == 1 else "mixed"
    return {
        "ok": True,
        "kind": kind,
        "n_records": len(records),
        "n_toned_records": len(records),
        "toned_record_fraction": 1.0,
        "detected_style": detected,
        "mean_tbu_coverage": float(np.mean(coverages)) if coverages else 1.0,
        "min_tbu_coverage": float(np.min(coverages)) if coverages else 1.0,
        "total_tbus": int(total_tbus),
        "marked_tbus": int(marked_tbus),
    }


# ---------------------------------------------------------------------------
# 3. Tokenizer Coverage Audit & Auto ASCII-Tag Fallback
# ---------------------------------------------------------------------------
def _encode_with_tokenizer(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            out = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            out = tokenizer.encode(text)
        if hasattr(out, "ids"):
            return [int(x) for x in out.ids]
        return [int(x) for x in out]
    if callable(tokenizer):
        out = tokenizer(text, add_special_tokens=False)
        if isinstance(out, Mapping) and "input_ids" in out:
            ids = out["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]
        return [int(x) for x in out]
    raise TypeError(f"Unsupported tokenizer object: {type(tokenizer).__name__}")


def _decode_with_tokenizer(tokenizer: Any, ids: Sequence[int]) -> str | None:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(list(ids), skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(list(ids)))
    return None


def _get_unk_token_id(tokenizer: Any) -> int | None:
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None:
        return int(unk_id)
    unk_tok = getattr(tokenizer, "unk_token", None)
    if unk_tok and hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            val = tokenizer.convert_tokens_to_ids(unk_tok)
            if val is not None:
                return int(val)
        except Exception:
            pass
    if hasattr(tokenizer, "token_to_id"):
        for cand in ("<unk>", "[UNK]", "<|unk|>"):
            val = tokenizer.token_to_id(cand)
            if val is not None:
                return int(val)
    return None


def check_tokenizer_tone_coverage(
    tokenizer: Any,
    *,
    style: str = "unicode",
    required_graphemes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit whether `tokenizer` preserves toned Twi characters with zero `<unk>` drops
    and zero tone-stripping collisions across minimal pairs."""
    if style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported style {style!r}; expected 'unicode' or 'ascii'")

    unk_id = _get_unk_token_id(tokenizer)
    if required_graphemes is None:
        if style == "unicode":
            graphemes = list(REQUIRED_TONED_UNICODE_GRAPHEMES)
        else:
            graphemes = [
                f"{base}:{tone}"
                for base in ("a", "e", "ɛ", "i", "o", "ɔ", "u", "m", "n")
                for tone in ("H", "L", "!H")
            ]
    else:
        graphemes = list(required_graphemes)

    unk_dropped: list[str] = []
    empty_encoded: list[str] = []
    roundtrip_stripped: list[dict[str, str]] = []

    for g in graphemes:
        ids = _encode_with_tokenizer(tokenizer, g)
        if not ids:
            empty_encoded.append(g)
            continue
        if unk_id is not None and unk_id in ids:
            unk_dropped.append(g)
            continue
        dec = _decode_with_tokenizer(tokenizer, ids)
        if dec is not None:
            norm_in = unicodedata.normalize("NFC", g)
            norm_out = unicodedata.normalize("NFC", dec.strip())
            if norm_out != norm_in:
                # Check if tone marks specifically vanished during encode->decode
                in_info = extract_surface_tones(norm_in)
                out_info = extract_surface_tones(norm_out)
                if (
                    in_info["tbu_tones"] != out_info["tbu_tones"]
                    or (DOWNSTEP_SIGN in norm_in and DOWNSTEP_SIGN not in norm_out)
                ):
                    roundtrip_stripped.append({"input": g, "decoded": dec})

    probes = (
        TOKENIZER_MINIMAL_PAIR_PROBES_UNICODE
        if style == "unicode"
        else TOKENIZER_MINIMAL_PAIR_PROBES_ASCII
    )
    pair_collisions: list[dict[str, Any]] = []
    for a, b in probes:
        ids_a = _encode_with_tokenizer(tokenizer, a)
        ids_b = _encode_with_tokenizer(tokenizer, b)
        if ids_a == ids_b:
            pair_collisions.append({"a": a, "b": b, "ids": ids_a})
        if unk_id is not None and (unk_id in ids_a or unk_id in ids_b):
            if a not in unk_dropped and unk_id in ids_a:
                unk_dropped.append(a)
            if b not in unk_dropped and unk_id in ids_b:
                unk_dropped.append(b)

    ok = (
        len(unk_dropped) == 0
        and len(empty_encoded) == 0
        and len(roundtrip_stripped) == 0
        and len(pair_collisions) == 0
    )
    return {
        "ok": ok,
        "style": style,
        "unk_token_id": unk_id,
        "n_graphemes_checked": len(graphemes),
        "n_minimal_pairs_checked": len(probes),
        "unk_dropped": unk_dropped,
        "empty_encoded": empty_encoded,
        "roundtrip_stripped": roundtrip_stripped,
        "minimal_pair_collisions": pair_collisions,
    }


def resolve_tone_notation_mode(
    tokenizer: Any,
    *,
    preferred_style: str = "auto",
) -> dict[str, Any]:
    """Select `'unicode'` or `'ascii'` fallback mode guaranteed free of `<unk>` and tone stripping.

    - `preferred_style="auto"`: prefers `'unicode'`; automatically falls back to `'ascii'` if
      Unicode diacritics hit `<unk>` or tone-stripping collisions; raises
      `TokenizerToneCoverageError` if neither passes.
    - `preferred_style="unicode" | "ascii"`: requires that exact style to pass.
    """
    if preferred_style not in ("auto", "unicode", "ascii"):
        raise ValueError(f"Unsupported preferred_style: {preferred_style!r}")

    if preferred_style in ("unicode", "ascii"):
        rep = check_tokenizer_tone_coverage(tokenizer, style=preferred_style)
        if not rep["ok"]:
            raise TokenizerToneCoverageError(
                f"Tokenizer failed {preferred_style!r} tone coverage check: "
                f"unk={rep['unk_dropped']}, stripped={rep['roundtrip_stripped']}, "
                f"collisions={rep['minimal_pair_collisions']}"
            )
        return {
            "selected_style": preferred_style,
            "used_fallback": False,
            "checks": {preferred_style: rep},
        }

    uni = check_tokenizer_tone_coverage(tokenizer, style="unicode")
    if uni["ok"]:
        return {
            "selected_style": "unicode",
            "used_fallback": False,
            "checks": {"unicode": uni},
        }

    asc = check_tokenizer_tone_coverage(tokenizer, style="ascii")
    if asc["ok"]:
        return {
            "selected_style": "ascii",
            "used_fallback": True,
            "fallback_reason": (
                f"unicode failed (unk={len(uni['unk_dropped'])}, "
                f"stripped={len(uni['roundtrip_stripped'])}, "
                f"collisions={len(uni['minimal_pair_collisions'])})"
            ),
            "checks": {"unicode": uni, "ascii": asc},
        }

    raise TokenizerToneCoverageError(
        "Tokenizer failed BOTH unicode and ascii tone coverage checks: "
        f"unicode={uni}; ascii={asc}"
    )


def load_hf_tokenizer(model_or_path: str | Path, *, subfolder: str | None = None) -> Any:
    """Lazy-load a HuggingFace tokenizer for coverage auditing."""
    from transformers import AutoTokenizer

    kw: dict[str, Any] = {"trust_remote_code": True}
    if subfolder:
        kw["subfolder"] = str(subfolder)
    return AutoTokenizer.from_pretrained(str(model_or_path), **kw)


# ---------------------------------------------------------------------------
# 4. Audio Utilities: Active-RMS Loudness Matching (-16 / -20 dBFS),
#    Wave 1 Float32 Silence Trimmer, & Py3.13 Patch Installer
# ---------------------------------------------------------------------------
def active_rms_dbfs(wav: np.ndarray, sr: int, *, top_db: float = 25.0) -> float:
    """Compute active (non-pause) RMS loudness in dBFS (10 ms frame grid)."""
    y = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(y) == 0:
        return -120.0
    frame_len = max(1, int(round(sr * 0.025)))
    hop = max(1, int(round(sr * 0.010)))
    if len(y) < frame_len:
        rms = float(np.sqrt(np.mean(y * y)))
        return float(20.0 * math.log10(max(rms, 1e-12)))
    n_frames = 1 + (len(y) - frame_len) // hop
    sq = np.empty(n_frames, dtype=np.float64)
    for idx in range(n_frames):
        seg = y[idx * hop : idx * hop + frame_len]
        sq[idx] = float(np.mean(seg * seg))
    rms_frames = np.sqrt(np.maximum(sq, 1e-24))
    db_frames = 20.0 * np.log10(np.maximum(rms_frames, 1e-12))
    peak_db = float(np.max(db_frames))
    active = db_frames >= (peak_db - float(top_db))
    if np.any(active):
        act_rms = float(np.sqrt(np.mean(sq[active])))
    else:
        act_rms = float(np.sqrt(np.mean(y * y)))
    return float(20.0 * math.log10(max(act_rms, 1e-12)))


def match_loudness_dbfs(
    wav: np.ndarray,
    sr: int,
    *,
    target_rms_dbfs: float = VOXCPM2_TARGET_DBFS,
    peak_ceiling: float = 0.98,
) -> tuple[np.ndarray, dict[str, float]]:
    """Scale mono float32 waveform so active RMS matches `target_rms_dbfs` without clipping."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[0] >= y.shape[1] else y.mean(axis=0)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    before_db = active_rms_dbfs(y, sr)
    if len(y) == 0 or before_db <= -100.0:
        return y.copy(), {
            "before_dbfs": before_db,
            "after_dbfs": before_db,
            "gain_db": 0.0,
            "clipped_limited": False,
        }
    gain_db = float(target_rms_dbfs) - before_db
    gain_lin = 10.0 ** (gain_db / 20.0)
    scaled = y * np.float32(gain_lin)
    peak = float(np.max(np.abs(scaled)))
    clipped_limited = False
    if peak > float(peak_ceiling) and peak > 0.0:
        scaled = scaled * np.float32(float(peak_ceiling) / peak)
        clipped_limited = True
    after_db = active_rms_dbfs(scaled, sr)
    return np.ascontiguousarray(scaled, dtype=np.float32), {
        "before_dbfs": round(before_db, 3),
        "after_dbfs": round(after_db, 3),
        "target_dbfs": float(target_rms_dbfs),
        "gain_db": round(after_db - before_db, 3),
        "clipped_limited": clipped_limited,
    }


def write_loudness_matched_wav(
    src_wav: Path | str,
    dst_wav: Path | str,
    *,
    target_rms_dbfs: float = VOXCPM2_TARGET_DBFS,
    target_sr: int | None = None,
) -> dict[str, Any]:
    """Read `src_wav`, optionally resample to `target_sr`, match active RMS to `target_rms_dbfs`,
    and write atomically to `dst_wav`."""
    data, sr = sf.read(str(src_wav), dtype="float32")
    y = np.asarray(data, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if target_sr is not None and int(target_sr) != int(sr):
        y = _resample_linear_or_scipy(y, int(sr), int(target_sr))
        sr = int(target_sr)
    matched, info = match_loudness_dbfs(y, int(sr), target_rms_dbfs=target_rms_dbfs)
    dst_p = Path(dst_wav)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f"{dst_p.stem}.tmp.{os.getpid()}{dst_p.suffix}")
    sf.write(str(tmp), matched, int(sr), subtype="PCM_16")
    os.replace(tmp, dst_p)
    return {
        **info,
        "src_wav": str(src_wav),
        "dst_wav": str(dst_p),
        "sr": int(sr),
        "duration_s": round(len(matched) / float(sr), 4) if sr > 0 else 0.0,
    }


def _resample_linear_or_scipy(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(y) == 0:
        return np.asarray(y, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        return np.asarray(resample_poly(y.astype(np.float64), up, down), dtype=np.float32)
    except Exception:
        n_out = max(1, int(round(len(y) * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, len(y), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, y).astype(np.float32)


def _vad_highpass_f64(y: np.ndarray, sr_f: float, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass filter (pure NumPy, VAD-only)."""
    n = len(y)
    if cutoff_hz <= 0.0 or n < 4 or cutoff_hz >= 0.5 * sr_f:
        return y.astype(np.float64)
    x = y.astype(np.float64) - float(np.mean(y, dtype=np.float64))
    pad = min(n - 1, max(1, int(round(sr_f * 0.05))))
    xp = np.pad(x, (pad, pad), mode="reflect")
    freqs = np.fft.rfftfreq(len(xp), d=1.0 / sr_f)
    r4 = (freqs / cutoff_hz) ** 4
    gain = r4 / (1.0 + r4)
    out = np.fft.irfft(np.fft.rfft(xp) * gain, n=len(xp))
    return out[pad : pad + n]


def _analyze_tail_cliff_f32(
    wav: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 10.0,
    drop_threshold_db: float = 25.0,
    active_db_thresh: float = -28.0,
    post_drop_silence_db: float = -75.0,
    edge_active_db: float = -46.0,
) -> dict[str, Any]:
    """Internal pure-NumPy tail-cliff analyzer returning public metrics plus frame index."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[0] >= y.shape[1] else y.mean(axis=0)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    n_samples = len(y)
    if n_samples == 0 or int(sr) <= 0:
        return {
            "tail_max_20ms_drop_db": 0.0,
            "tail_last_active_db": -100.0,
            "tail_post_drop_db": -100.0,
            "is_hard_tail_cliff": False,
            "cliff_end_frame": 0,
        }
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    sr_f = float(sr)
    frame_len = max(1, int(round(sr_f * float(frame_ms) / 1000.0)))
    n_full = n_samples // frame_len
    rem = n_samples - n_full * frame_len
    n_frames = n_full + (1 if rem > 0 else 0)
    if n_frames == 0:
        return {
            "tail_max_20ms_drop_db": 0.0,
            "tail_last_active_db": -100.0,
            "tail_post_drop_db": -100.0,
            "is_hard_tail_cliff": False,
            "cliff_end_frame": 0,
        }

    y64 = y.astype(np.float64)
    frm = np.empty(n_frames, dtype=np.float64)
    if n_full > 0:
        blocks = y64[: n_full * frame_len].reshape(n_full, frame_len)
        frm[:n_full] = np.sqrt(np.mean(blocks * blocks, axis=1))
    if rem > 0:
        tail_seg = y64[n_full * frame_len :]
        frm[n_full] = float(np.sqrt(np.mean(tail_seg * tail_seg)))
    rms_db = 20.0 * np.log10(np.maximum(frm, 1e-5))  # floor at -100.0 dBFS

    active_idx = np.flatnonzero(rms_db >= float(edge_active_db))
    if len(active_idx) == 0:
        return {
            "tail_max_20ms_drop_db": 0.0,
            "tail_last_active_db": round(float(np.max(rms_db)), 3),
            "tail_post_drop_db": round(float(rms_db[-1]), 3),
            "is_hard_tail_cliff": False,
            "cliff_end_frame": 0,
        }

    i_end = int(active_idx[-1])
    win_start = max(0, i_end - 15)

    # Interior 20 ms drops within the tail of active speech (10 ms frame step -> i to i+2),
    # including the final straddling 20 ms drop (i_end - 1 -> i_end + 1) when present.
    max_drop = 0.0
    upper_i = min(n_frames - 2, i_end) if i_end + 1 < n_frames else max(win_start, i_end - 1)
    for i in range(win_start, max(win_start, upper_i)):
        d20 = float(rms_db[i] - rms_db[i + 2])
        if d20 > max_drop:
            max_drop = d20

    if i_end + 1 < n_frames:
        post_slice = rms_db[i_end + 1 : min(n_frames, i_end + 8)]
        tail_post_drop_db = float(np.min(post_slice))
    else:
        tail_post_drop_db = float(rms_db[i_end])

    # Boundary cliff check: active speech (> -28 dBFS) plunging directly into digital silence (< -75 dBFS)
    boundary_triggered = False
    boundary_drop = 0.0
    last_active_db = float(rms_db[i_end])
    cliff_end_frame = i_end

    if i_end + 1 < n_frames:
        if float(rms_db[i_end]) > float(active_db_thresh):
            # Brick-wall cutoff: last active 10 ms frame is still full speech (> -28 dBFS)
            j_post = min(n_frames - 1, i_end + 2)
            boundary_drop = float(rms_db[i_end] - rms_db[j_post])
            last_active_db = float(rms_db[i_end])
            boundary_triggered = True
            cliff_end_frame = i_end
        elif i_end >= 1 and float(rms_db[i_end - 1]) > float(active_db_thresh):
            # Rapid 20 ms cliff across an intermediate frame: e.g. -22 -> -33 -> -65 -> -100 dBFS
            j_post = min(n_frames - 1, i_end + 1)
            cand_drop = float(rms_db[i_end - 1] - rms_db[j_post])
            if cand_drop > float(drop_threshold_db):
                boundary_drop = cand_drop
                last_active_db = float(rms_db[i_end - 1])
                boundary_triggered = True
                cliff_end_frame = i_end - 1

    tail_max_20ms_drop_db = max(max_drop, boundary_drop)
    is_hard_tail_cliff = bool(
        boundary_triggered
        and last_active_db > float(active_db_thresh)
        and boundary_drop > float(drop_threshold_db)
        and tail_post_drop_db < float(post_drop_silence_db)
    )

    return {
        "tail_max_20ms_drop_db": round(float(tail_max_20ms_drop_db), 3),
        "tail_last_active_db": round(float(last_active_db), 3),
        "tail_post_drop_db": round(float(tail_post_drop_db), 3),
        "is_hard_tail_cliff": is_hard_tail_cliff,
        "cliff_end_frame": int(cliff_end_frame),
    }


def measure_tail_cliff_db(
    wav: np.ndarray,
    sr: int,
    *,
    drop_threshold_db: float = 25.0,
    active_db_thresh: float = -28.0,
    post_drop_silence_db: float = -75.0,
) -> dict[str, Any]:
    """Pure-NumPy detector for abrupt digital-zero tail cliffs (like Arm D `k124`).

    Returns:
      {
        "tail_max_20ms_drop_db": float,
        "tail_last_active_db": float,
        "tail_post_drop_db": float,
        "is_hard_tail_cliff": bool,
      }
    """
    info = _analyze_tail_cliff_f32(
        wav,
        sr,
        drop_threshold_db=drop_threshold_db,
        active_db_thresh=active_db_thresh,
        post_drop_silence_db=post_drop_silence_db,
    )
    return {
        "tail_max_20ms_drop_db": info["tail_max_20ms_drop_db"],
        "tail_last_active_db": info["tail_last_active_db"],
        "tail_post_drop_db": info["tail_post_drop_db"],
        "is_hard_tail_cliff": info["is_hard_tail_cliff"],
    }


def trim_generated_audio_f32(
    wav: np.ndarray,
    sr: int,
    *,
    edge_thresh_db: float = -40.0,
    lead_pad_ms: float = 40.0,
    trail_pad_ms: float = 60.0,
    max_internal_pause_ms: float = 280.0,
    target_internal_pause_ms: float = 200.0,
    frame_ms: float = 10.0,
    min_edge_speech_ms: float = 50.0,
    vad_highpass_hz: float = 60.0,
    max_internal_click_ms: float = 30.0,
    min_internal_click_gap_ms: float = 120.0,
    soften_tail_cliff: bool = False,
    tail_cliff_drop_db: float = 25.0,
    tail_cliff_fade_ms: float = 25.0,
) -> np.ndarray:
    """Pure-float32 RMS-frame silence trimmer, isolated-click stripper & pause compressor.

    Always runs locally (never delegates to `_OV_EVAL.trim_generated_audio_f32`) so Wave 2
    always strips isolated Higgs-codec impulse clicks (leading, trailing, and inside long
    internal pauses) and ignores subsonic/DC tail drift during boundary detection.
    """
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[0] >= y.shape[1] else y.mean(axis=0)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    n_samples = len(y)
    if n_samples == 0 or int(sr) <= 0:
        return y.copy()
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    sr_f = float(sr)
    frame_len = max(1, int(round(sr_f * float(frame_ms) / 1000.0)))
    n_full = n_samples // frame_len
    rem = n_samples - n_full * frame_len
    n_frames = n_full + (1 if rem > 0 else 0)

    def _frame_active(sig: np.ndarray) -> np.ndarray:
        frm = np.empty(n_frames, dtype=np.float64)
        if n_full > 0:
            blocks = sig[: n_full * frame_len].reshape(n_full, frame_len)
            frm[:n_full] = np.sqrt(np.mean(blocks * blocks, axis=1))
        if rem > 0:
            tail = sig[n_full * frame_len :]
            frm[n_full] = float(np.sqrt(np.mean(tail * tail)))
        return (20.0 * np.log10(np.maximum(frm, 1e-12))) >= float(edge_thresh_db)

    def _collect_runs(mask: np.ndarray) -> list[tuple[bool, int, int]]:
        out_runs: list[tuple[bool, int, int]] = []
        r_idx = 0
        while r_idx < n_frames:
            is_act = bool(mask[r_idx])
            r_end = r_idx + 1
            while r_end < n_frames and bool(mask[r_end]) == is_act:
                r_end += 1
            out_runs.append((is_act, r_idx, r_end))
            r_idx = r_end
        return out_runs

    active = _frame_active(y.astype(np.float64))
    active_idx = np.flatnonzero(active)
    if len(active_idx) == 0:
        return y.copy()

    # High-pass VAD for speech boundary detection ignores subsonic (~15-25 Hz) codec tail drift
    if float(vad_highpass_hz) > 0.0 and n_samples >= 4 and float(vad_highpass_hz) < 0.5 * sr_f:
        edge_active = _frame_active(_vad_highpass_f64(y, sr_f, float(vad_highpass_hz)))
    else:
        edge_active = active

    min_edge_frames = (
        max(1, int(math.ceil(float(min_edge_speech_ms) / float(frame_ms))))
        if float(min_edge_speech_ms) > 0.0
        else 1
    )
    edge_runs = _collect_runs(edge_active)
    long_edge_runs = [(s, e) for (is_act, s, e) in edge_runs if is_act and (e - s) >= min_edge_frames]
    if long_edge_runs:
        first_frame = int(long_edge_runs[0][0])
        last_frame = int(long_edge_runs[-1][1] - 1)
    else:
        raw_runs_fallback = _collect_runs(active)
        long_raw_runs = [(s, e) for (is_act, s, e) in raw_runs_fallback if is_act and (e - s) >= min_edge_frames]
        if long_raw_runs:
            first_frame = int(long_raw_runs[0][0])
            last_frame = int(long_raw_runs[-1][1] - 1)
        else:
            # Safe fallback for ultra-short synthetic audio (< min_edge_speech_ms)
            first_frame = int(active_idx[0])
            last_frame = int(active_idx[-1])

    speech_start = first_frame * frame_len
    speech_end = min(n_samples, (last_frame + 1) * frame_len)

    # Suppress isolated short AC impulse clicks inside long internal pauses without touching speech
    y_work = y
    if float(max_internal_click_ms) > 0.0 and float(min_internal_click_gap_ms) > 0.0:
        max_click_frames = max(1, int(math.floor(float(max_internal_click_ms) / float(frame_ms))))
        min_gap_frames = max(1, int(math.ceil(float(min_internal_click_gap_ms) / float(frame_ms))))
        raw_runs = _collect_runs(active)
        active_clean = active.copy()
        suppressed: list[tuple[int, int]] = []
        for k, (is_act, s, e) in enumerate(raw_runs):
            if not is_act:
                continue
            if s <= first_frame or (e - 1) >= last_frame:
                continue
            if (e - s) > max_click_frames:
                continue
            if not bool(np.any(edge_active[s:e])):
                continue
            prev_sil = (raw_runs[k - 1][2] - raw_runs[k - 1][1]) if (k > 0 and not raw_runs[k - 1][0]) else 0
            next_sil = (raw_runs[k + 1][2] - raw_runs[k + 1][1]) if (k + 1 < len(raw_runs) and not raw_runs[k + 1][0]) else 0
            if prev_sil >= min_gap_frames and next_sil >= min_gap_frames:
                active_clean[s:e] = False
                suppressed.append((s, e))
        if suppressed:
            active = active_clean
            y_work = y.copy()
            mute_pad = frame_len
            ramp_len = max(2, frame_len // 2)
            for s, e in suppressed:
                m0 = max(speech_start, s * frame_len - mute_pad)
                m1 = min(speech_end, e * frame_len + mute_pad)
                y_work[m0:m1] = 0.0
                r0 = min(ramp_len, m0 - speech_start)
                if r0 >= 2:
                    fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, r0, dtype=np.float32)))
                    y_work[m0 - r0 : m0] *= fade_out
                r1 = min(ramp_len, speech_end - m1)
                if r1 >= 2:
                    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, r1, dtype=np.float32)))
                    y_work[m1 : m1 + r1] *= fade_in

    lead_pad = max(0, int(round(sr_f * float(lead_pad_ms) / 1000.0)))
    trail_pad = max(0, int(round(sr_f * float(trail_pad_ms) / 1000.0)))
    trim_start = max(0, speech_start - lead_pad)
    trim_end = min(n_samples, speech_end + trail_pad)

    # Opt-in Wave 3 tail-cliff softener: detect abrupt digital-zero cliffs before trail pad
    # and apply a smooth cosine release ramp so clips like k124 never end in a brick-wall drop.
    if bool(soften_tail_cliff) and float(tail_cliff_fade_ms) > 0.0 and speech_end > speech_start:
        probe_end = min(n_samples, speech_end + max(trail_pad, int(round(sr_f * 0.080))))
        cliff_info = _analyze_tail_cliff_f32(
            y_work[speech_start:probe_end],
            int(sr),
            frame_ms=float(frame_ms),
            drop_threshold_db=float(tail_cliff_drop_db),
        )
        if cliff_info["is_hard_tail_cliff"]:
            if y_work is y:
                y_work = y.copy()
            cliff_end_samp = min(
                speech_end,
                speech_start + (int(cliff_info["cliff_end_frame"]) + 1) * frame_len,
            )
            last_db = float(cliff_info["tail_last_active_db"])
            min_smooth_ms = max(
                75.0,
                20.0 * max(2.5, (last_db - (-65.0)) / max(10.0, 0.40 * float(tail_cliff_drop_db))),
            )
            eff_fade_ms = max(float(tail_cliff_fade_ms), min_smooth_ms)
            fade_samps = max(2, int(round(sr_f * eff_fade_ms / 1000.0)))
            fade_samps = min(fade_samps, cliff_end_samp - speech_start)
            if fade_samps >= 2:
                u = np.linspace(0.0, 1.0, fade_samps, dtype=np.float32)
                release_ramp = (np.exp(-1.2 * u) * (0.5 * (1.0 + np.cos(np.pi * u)))).astype(np.float32)
                y_work[cliff_end_samp - fade_samps : cliff_end_samp] *= release_ramp
                if cliff_end_samp < trim_end:
                    y_work[cliff_end_samp:trim_end] = 0.0

    max_pause_samps = max(0, int(round(sr_f * float(max_internal_pause_ms) / 1000.0)))
    target_pause_samps = max(0, int(round(sr_f * float(target_internal_pause_ms) / 1000.0)))
    default_xfade = max(0, int(round(sr_f * 0.010)))

    pieces: list[np.ndarray] = []
    if speech_start > trim_start:
        pieces.append(y_work[trim_start:speech_start])

    inner_active = active[first_frame : last_frame + 1]
    n_inner = len(inner_active)
    idx = 0
    while idx < n_inner:
        is_act = bool(inner_active[idx])
        j = idx + 1
        while j < n_inner and bool(inner_active[j]) == is_act:
            j += 1
        seg_start = (first_frame + idx) * frame_len
        seg_end = min(speech_end, (first_frame + j) * frame_len)
        seg = y_work[seg_start:seg_end]
        if is_act or len(seg) <= max_pause_samps or target_pause_samps >= len(seg):
            pieces.append(seg)
        elif target_pause_samps > 0:
            L = len(seg)
            tgt = target_pause_samps
            half_a = tgt // 2
            half_b = tgt - half_a
            xfade = min(default_xfade, half_a, half_b, L - tgt)
            if xfade >= 2:
                x1 = xfade // 2
                x2 = xfade - x1
                a = seg[: half_a + x1]
                b = seg[L - (half_b + x2) :]
                phase = np.linspace(0.0, np.pi, xfade, dtype=np.float32)
                mid = a[-xfade:] * (0.5 * (1.0 + np.cos(phase))) + b[:xfade] * (0.5 * (1.0 - np.cos(phase)))
                pieces.append(np.concatenate([a[:-xfade], mid, b[xfade:]]))
            else:
                pieces.append(np.concatenate([seg[:half_a], seg[L - half_b :]]))
        idx = j

    if trim_end > speech_end:
        pieces.append(y_work[speech_end:trim_end])

    out = np.concatenate(pieces).astype(np.float32) if pieces else y_work[trim_start:trim_end].copy()
    fade_n = min(int(round(sr_f * 0.010)), len(out) // 2)
    if fade_n >= 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]
    return np.ascontiguousarray(out, dtype=np.float32)


def install_py313_patch(
    venv_python: Path | str | None = None,
    *,
    site_packages_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Idempotently install the Py3.13 `torchaudio.load -> soundfile` `.pth` + `sitecustomize.py` hook."""
    if _OV_TRAIN is not None and hasattr(_OV_TRAIN, "install_py313_patch"):
        return _OV_TRAIN.install_py313_patch(
            venv_python=venv_python,
            site_packages_dir=site_packages_dir,
        )

    if site_packages_dir is not None:
        sp = Path(site_packages_dir).resolve()
        sp.mkdir(parents=True, exist_ok=True)
    elif venv_python is not None:
        code = (
            "import site, sysconfig; "
            "p = sysconfig.get_paths().get('purelib') or (site.getsitepackages()[0] if site.getsitepackages() else ''); "
            "print(p)"
        )
        proc = subprocess.run([str(venv_python), "-c", code], capture_output=True, text=True, check=True)
        sp = Path(proc.stdout.strip().splitlines()[-1].strip()).resolve()
    else:
        raise ValueError("Either venv_python or site_packages_dir must be provided")

    sc_path = sp / "sitecustomize.py"
    mod_path = sp / f"{PY313_PATCH_MODULE_NAME}.py"
    pth_path = sp / f"{PY313_PATCH_MODULE_NAME}.pth"

    existing = sc_path.read_text(encoding="utf-8") if sc_path.is_file() else ""
    had_any = (
        (PY313_PATCH_MARKER_START in existing and PY313_PATCH_MARKER_END in existing)
        or mod_path.is_file()
        or pth_path.is_file()
    )
    changed = False

    if PY313_PATCH_MARKER_START in existing and PY313_PATCH_MARKER_END in existing:
        pattern = re.compile(
            re.escape(PY313_PATCH_MARKER_START) + r".*?" + re.escape(PY313_PATCH_MARKER_END) + r"\n?",
            flags=re.DOTALL,
        )
        new_sc = pattern.sub(PY313_SITECUSTOMIZE_BLOCK, existing, count=1)
        if new_sc != existing:
            write_text_atomic(sc_path, new_sc)
            changed = True
    elif existing:
        sep = "\n\n" if not existing.endswith("\n") else ("\n" if not existing.endswith("\n\n") else "")
        write_text_atomic(sc_path, existing + sep + PY313_SITECUSTOMIZE_BLOCK)
        changed = True
    else:
        write_text_atomic(sc_path, PY313_SITECUSTOMIZE_BLOCK)
        changed = True

    if (not mod_path.is_file()) or (mod_path.read_text(encoding="utf-8") != PY313_SITECUSTOMIZE_BLOCK):
        write_text_atomic(mod_path, PY313_SITECUSTOMIZE_BLOCK)
        changed = True

    if (not pth_path.is_file()) or (pth_path.read_text(encoding="utf-8") != PY313_PATCH_PTH_LINE):
        write_text_atomic(pth_path, PY313_PATCH_PTH_LINE)
        changed = True

    status = "already_installed" if not changed else ("updated" if had_any else "installed")
    return {
        "status": status,
        "venv_python": str(venv_python) if venv_python is not None else None,
        "site_packages": str(sp),
        "sitecustomize_path": str(sc_path),
        "module_path": str(mod_path),
        "pth_path": str(pth_path),
    }


# ---------------------------------------------------------------------------
# 5. Backbone Config Builders & 100%-Toned Manifest Prep (OmniVoice & VoxCPM2)
# ---------------------------------------------------------------------------
def build_omnivoice_train_config(
    *,
    init_from_checkpoint: str | Path,
    mode: str = "lora",
    tone_style: str = "unicode",
    steps: int | None = None,
    learning_rate: float | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    batch_tokens: int | None = None,
    grad_accum: int | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
    seed: int = 42,
    resume_from_checkpoint: str | Path | None = None,
    keep_last_n: int | None = None,
) -> dict[str, Any]:
    """Build Wave 2 Step 2.3 OmniVoice training config carrying forward all Wave 1 fixes."""
    mode_norm = str(mode).strip().lower()
    if mode_norm not in OMNIVOICE_MODE_DEFAULTS:
        raise ValueError(f"Unsupported OmniVoice mode {mode!r}; expected {TRAIN_MODES}")
    if tone_style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported tone_style {tone_style!r}")

    cfg = dict(OMNIVOICE_COMMON_TRAIN_CONFIG)
    cfg.update(OMNIVOICE_MODE_DEFAULTS[mode_norm])
    cfg["init_from_checkpoint"] = str(init_from_checkpoint)
    cfg["seed"] = int(seed)
    cfg["resume_from_checkpoint"] = str(resume_from_checkpoint) if resume_from_checkpoint else None

    if steps is not None:
        cfg["steps"] = int(steps)
    if learning_rate is not None:
        cfg["learning_rate"] = float(learning_rate)
    if eval_steps is not None:
        cfg["eval_steps"] = int(eval_steps)
    if save_steps is not None:
        cfg["save_steps"] = int(save_steps)
    if keep_last_n is not None:
        cfg["keep_last_n_checkpoints"] = int(keep_last_n)
    if batch_tokens is not None:
        cfg["batch_tokens"] = int(batch_tokens)
    if grad_accum is not None:
        cfg["gradient_accumulation_steps"] = int(grad_accum)
    if mode_norm == "lora":
        if lora_r is not None:
            cfg["lora_r"] = int(lora_r)
        if lora_alpha is not None:
            cfg["lora_alpha"] = int(lora_alpha)
        if lora_dropout is not None:
            cfg["lora_dropout"] = float(lora_dropout)

    # Wave 2 Step 2.3 metadata & invariants
    cfg["wave2_metadata"] = {
        "backbone": "omnivoice",
        "mode": mode_norm,
        "language_id": OMNIVOICE_LANG_ID,
        "tone_style": tone_style,
        "require_100pct_toned": True,
        "use_g2p": False,
        "primary_eval_ref": OMNIVOICE_PRIMARY_REF,
        "eval_ref_target_dbfs": OMNIVOICE_REF_TARGET_DBFS,
        "eval_denoise": False,
        "eval_clean_trim": True,
    }
    assert cfg["mixed_precision"] == "bf16"
    assert cfg["attn_implementation"] == "sdpa"
    return cfg


def sanitize_omnivoice_train_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of `cfg` without the `wave2_metadata` key.

    OmniVoice's `train_config.json` schema does not recognise `wave2_metadata`;
    this keeps the metadata for Step 2.3 bookkeeping while writing a clean
    config the upstream trainer can consume.
    """
    out = dict(cfg)
    out.pop("wave2_metadata", None)
    return out


def build_voxcpm2_train_config(
    *,
    pretrained_path: str | Path,
    train_manifest: str | Path,
    save_path: str | Path,
    val_manifest: str | Path | None = None,
    tensorboard: str | Path | None = None,
    mode: str = "lora",
    hf_model_id: str = VOXCPM2_GHANA_REPO,
    tone_style: str = "unicode",
    max_steps: int | None = None,
    learning_rate: float | None = None,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    sample_rate: int = VOXCPM2_SR,
    lora_r: int = VOXCPM2_LORA_R,
    lora_alpha: int | None = None,
    lora_dropout: float = 0.05,
    lora_enable_proj: bool = True,
    target_rms_dbfs: float = VOXCPM2_TARGET_DBFS,
    use_g2p: bool = False,
    g2p_backend: str | None = None,
) -> dict[str, Any]:
    """Build validated VoxCPM2 (`VoxCPM2-Ghana` / `openbmb/VoxCPM2`) Step 2.3 training config.

    Enforces:
      - NO tone-stripping `africa-g2p` / `ghana-g2p` (`use_g2p=False`, `normalize=False`).
      - `-16.0 dBFS` matched loudness contract.
      - `r=64, enable_proj=True` LoRA defaults (or Full SFT omitting `lora`).
      - Upstream `num_iters == max_steps`, `max_grad_norm: 1.0`, `lambdas: {loss/diff, loss/stop}`.
    """
    assert_no_tone_stripping_g2p(use_g2p=use_g2p, g2p_backend=g2p_backend)
    mode_norm = str(mode).strip().lower()
    if mode_norm not in VOXCPM2_MODE_DEFAULTS:
        raise ValueError(f"Unsupported VoxCPM2 mode {mode!r}; expected {TRAIN_MODES}")
    if tone_style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported tone_style {tone_style!r}")

    defaults = VOXCPM2_MODE_DEFAULTS[mode_norm]
    steps_val = int(max_steps if max_steps is not None else defaults["max_steps"])
    if steps_val <= 0:
        raise ValueError(f"max_steps must be > 0, got {steps_val}")

    tb_path = Path(tensorboard) if tensorboard else (Path(save_path) / "tensorboard")
    val_str = str(Path(val_manifest).resolve()) if (val_manifest and str(val_manifest).strip()) else ""

    cfg: dict[str, Any] = {
        "pretrained_path": (
            str(Path(pretrained_path).resolve())
            if Path(pretrained_path).exists()
            else str(pretrained_path)
        ),
        "train_manifest": str(Path(train_manifest).resolve()),
        "val_manifest": val_str,
        "sample_rate": int(sample_rate),
        "out_sample_rate": int(sample_rate),
        "batch_size": int(batch_size if batch_size is not None else defaults["batch_size"]),
        "grad_accum_steps": int(
            grad_accum_steps if grad_accum_steps is not None else defaults["grad_accum_steps"]
        ),
        "num_workers": int(defaults["num_workers"]),
        "preprocessing_num_workers": int(defaults["preprocessing_num_workers"]),
        "num_iters": steps_val,
        "max_steps": steps_val,
        "learning_rate": float(learning_rate if learning_rate is not None else defaults["learning_rate"]),
        "weight_decay": float(defaults["weight_decay"]),
        "warmup_steps": int(defaults["warmup_steps"]),
        "max_grad_norm": float(defaults["max_grad_norm"]),
        "max_batch_tokens": int(defaults["max_batch_tokens"]),
        "log_interval": int(defaults["log_interval"]),
        "valid_interval": int(defaults["valid_interval"]),
        "save_interval": int(defaults["save_interval"]),
        "save_path": str(Path(save_path).resolve()),
        "tensorboard": str(tb_path.resolve()),
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "normalize": False,
        "use_g2p": False,
        "target_rms_dbfs": float(target_rms_dbfs),
        "tone_style": tone_style,
        "require_100pct_toned": True,
    }

    if mode_norm == "lora":
        alpha_val = int(lora_alpha if lora_alpha is not None else (2 * int(lora_r)))
        cfg["lora"] = {
            "enable_lm": True,
            "enable_dit": True,
            "enable_proj": bool(lora_enable_proj),
            "r": int(lora_r),
            "alpha": alpha_val,
            "dropout": float(lora_dropout),
        }
        cfg["hf_model_id"] = str(hf_model_id)
        cfg["distribute"] = True

    assert cfg["num_iters"] == cfg["max_steps"]
    assert cfg["use_g2p"] is False
    assert cfg["normalize"] is False
    return cfg


def _normalize_for_match(text: str) -> str:
    """Normalize text for fuzzy matching (lowercase, strip, collapse whitespace)."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _find_audio_key(rec: Mapping[str, Any]) -> str | None:
    """Return the first audio-path key present in `rec`."""
    for key in AUDIO_PATH_KEYS:
        if key in rec:
            return key
    return None


def prepare_toned_training_manifests(
    *,
    train_jsonl: Path | str,
    out_dir: Path | str,
    backbone: str,
    val_jsonl: Path | str | None = None,
    target_tone_style: str = "unicode",
    min_tbu_coverage: float = 0.85,
    require_all_tbus: bool = False,
    excluded_ids: Sequence[str] = DEFAULT_EXCLUDED_SPEAKER_UTT_IDS,
    val_fraction: float = 0.05,
    seed: int = 42,
    normalize_audio_loudness: bool = False,
    target_sr: int | None = None,
    target_rms_dbfs: float | None = None,
    use_g2p: bool = False,
    g2p_backend: str | None = None,
    sources_filter: Sequence[str] | None = None,
    rehydrate_waxal_dir: Path | str | None = None,
    require_existing_audio: bool = False,
    waxal_rehydrate_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Consume Step 2.1's 100%-toned JSONL, enforce 100%-consistency law, exclude held-out
    reference utterances (`twi_898`, `twi_50`, `twi_968`), normalize notation/loudness, and
    export backbone-native `train.jsonl` + `val.jsonl` (+ `prep_manifest_stats.json`)."""
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone {backbone!r}; expected {SUPPORTED_BACKBONES}")
    if target_tone_style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported target_tone_style {target_tone_style!r}")

    assert_no_tone_stripping_g2p(use_g2p=use_g2p, g2p_backend=g2p_backend)

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    excl_set = {str(x).strip() for x in excluded_ids if str(x).strip()}

    raw_train = load_jsonl(train_jsonl)
    raw_val = load_jsonl(val_jsonl) if val_jsonl else []

    # Filter by source if requested
    sources_set: set[str] | None = None
    if sources_filter:
        sources_set = {str(s).strip() for s in sources_filter if str(s).strip()}
        if sources_set:
            raw_train = [r for r in raw_train if str(r.get("source") or "") in sources_set]
            raw_val = [r for r in raw_val if str(r.get("source") or "") in sources_set]

    # Rehydrate missing or stale waxal_twi audio paths if requested
    n_rehydrated = 0
    if rehydrate_waxal_dir:
        needs_rehydrate = any(
            str(r.get("source") or "") == "waxal_twi"
            and not ((ap := _extract_record_audio_path(r)) and Path(ap).is_file())
            for r in raw_train + raw_val
        )
        if needs_rehydrate:
            rehydrate_fn = waxal_rehydrate_fn
            if rehydrate_fn is None:
                # Lazy import of sibling module
                import wave2_tone_extractor as _WTE

                def _default_rehydrate(rd, **kw):
                    return _WTE.ingest_waxal_twi_parquets(
                        None,
                        Path(rd),
                        excl=_WTE.build_wave2_exclusions(load_waxal_test=True),
                        min_sec=1.0,
                        max_sec=20.0,
                        drop_fante=True,
                    )

                rehydrate_fn = _default_rehydrate

            cands, _stats = rehydrate_fn(rehydrate_waxal_dir)
            # Build lookup by id and normalized untoned_text
            by_id: dict[str, str] = {}
            by_text: dict[str, str] = {}
            for c in cands:
                cid = str(getattr(c, "id", c.get("id", "")) if isinstance(c, dict) else getattr(c, "id", ""))
                cpath = str(getattr(c, "audio_path", c.get("audio_path", "")) if isinstance(c, dict) else getattr(c, "audio_path", ""))
                ctext = str(getattr(c, "untoned_text", c.get("untoned_text", "")) if isinstance(c, dict) else getattr(c, "untoned_text", ""))
                if cid:
                    by_id[cid] = cpath
                if ctext:
                    by_text[_normalize_for_match(ctext)] = cpath

            for rec in raw_train + raw_val:
                if str(rec.get("source") or "") != "waxal_twi":
                    continue
                ap = _extract_record_audio_path(rec)
                if ap and Path(ap).is_file():
                    continue
                rid = str(rec.get("id") or "")
                if rid in by_id and by_id[rid]:
                    rec_key = _find_audio_key(rec)
                    rec[rec_key or "audio_path"] = by_id[rid]
                    n_rehydrated += 1
                    continue
                utext = str(rec.get("untoned_text") or "")
                if not utext:
                    raw_t, _ = _extract_record_toned_text(rec)
                    if raw_t:
                        utext = strip_surface_tones(raw_t)
                if utext:
                    norm = _normalize_for_match(utext)
                    if norm in by_text and by_text[norm]:
                        rec_key = _find_audio_key(rec)
                        rec[rec_key or "audio_path"] = by_text[norm]
                        n_rehydrated += 1

    # Validate 100% tone consistency BEFORE any filtering or export
    train_val_report = validate_toned_records(
        raw_train,
        kind="step21_train_jsonl",
        expected_style="auto",
        min_tbu_coverage=min_tbu_coverage,
        require_all_tbus=require_all_tbus,
    )
    val_val_report = (
        validate_toned_records(
            raw_val,
            kind="step21_val_jsonl",
            expected_style="auto",
            min_tbu_coverage=min_tbu_coverage,
            require_all_tbus=require_all_tbus,
        )
        if raw_val
        else None
    )

    eff_sr = int(target_sr) if target_sr is not None else (OMNIVOICE_SR if backbone == "omnivoice" else VOXCPM2_SR)
    eff_dbfs = (
        float(target_rms_dbfs)
        if target_rms_dbfs is not None
        else (VOXCPM2_TARGET_DBFS if backbone == "voxcpm2" else OMNIVOICE_REF_TARGET_DBFS)
    )
    audio_norm_dir = out_root / f"audio_norm_{eff_sr}hz"

    def _transform_records(rows: list[dict[str, Any]], split_name: str) -> tuple[list[dict[str, Any]], int]:
        exported: list[dict[str, Any]] = []
        skipped_excl = 0
        for idx, rec in enumerate(rows):
            rec_id = str(rec.get("id") or rec.get("utt_id") or f"{split_name}_{idx:06d}")
            orig_id = str(rec.get("orig_id") or "")
            if rec_id in excl_set or orig_id in excl_set or any(rec_id.startswith(f"{e}_") for e in excl_set):
                skipped_excl += 1
                continue

            audio_path = _extract_record_audio_path(rec)
            if not audio_path:
                raise ValueError(f"{split_name}[{idx}:{rec_id}] missing audio path (expected one of {AUDIO_PATH_KEYS})")

            raw_toned, _ = _extract_record_toned_text(rec, preferred_style=target_tone_style)
            parsed = extract_surface_tones(raw_toned)
            if parsed["detected_style"] != target_tone_style:
                toned_out = convert_tone_notation(raw_toned, target_tone_style)
            else:
                toned_out = raw_toned

            # Re-verify converted text maintains 100%-consistency
            validate_toned_text(
                toned_out,
                expected_style=target_tone_style,
                min_tbu_coverage=min_tbu_coverage,
                require_all_tbus=require_all_tbus,
                label=f"{split_name}_out[{rec_id}]",
            )

            out_audio = audio_path
            duration = rec.get("duration")
            if normalize_audio_loudness:
                src_p = Path(audio_path)
                if not src_p.is_file():
                    raise FileNotFoundError(f"Audio file missing during loudness prep: {src_p}")
                dst_p = audio_norm_dir / f"{rec_id}.wav"
                norm_info = write_loudness_matched_wav(
                    src_p,
                    dst_p,
                    target_rms_dbfs=eff_dbfs,
                    target_sr=eff_sr,
                )
                out_audio = str(dst_p)
                duration = norm_info["duration_s"]

            if backbone == "omnivoice":
                item: dict[str, Any] = {
                    "id": rec_id,
                    "audio_path": out_audio,
                    "text": toned_out,
                    "language_id": str(rec.get("language_id") or OMNIVOICE_LANG_ID),
                    "tone_style": target_tone_style,
                }
            else:  # voxcpm2
                item = {
                    "id": rec_id,
                    "audio": out_audio,
                    "text": toned_out,
                    "tone_style": target_tone_style,
                }
            if duration is not None:
                item["duration"] = float(duration)
            if rec.get("speaker") is not None:
                item["speaker"] = str(rec["speaker"])
            elif rec.get("speaker_id") is not None:
                item["speaker"] = str(rec["speaker_id"])
            if rec.get("orig_id") is not None:
                item["orig_id"] = str(rec["orig_id"])
            exported.append(item)
        return exported, skipped_excl

    train_out, excl_train = _transform_records(raw_train, "train")
    val_out, excl_val = _transform_records(raw_val, "val")

    # Fail fast if any exported row is missing its audio file
    if require_existing_audio:
        missing: list[str] = []
        for row in train_out + val_out:
            ap = str(row.get("audio_path") or row.get("audio") or "")
            if not ap or not Path(ap).is_file():
                missing.append(ap or f"<missing:{row.get('id', '')}>")
        if missing:
            raise FileNotFoundError(
                f"require_existing_audio: {len(missing)} audio files missing (showing up to 5): {missing[:5]}"
            )

    # Deterministic speaker/orig_id-grouped split if no explicit val_jsonl was provided
    if not val_out and len(train_out) >= 2 and val_fraction > 0:
        rng = random.Random(int(seed))
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in train_out:
            gkey = str(row.get("orig_id") or row["id"])
            groups.setdefault(gkey, []).append(row)
        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        n_val_groups = max(1, int(round(len(group_keys) * float(val_fraction))))
        if n_val_groups >= len(group_keys):
            n_val_groups = max(1, len(group_keys) - 1)
        val_keys = set(group_keys[:n_val_groups])
        new_train: list[dict[str, Any]] = []
        new_val: list[dict[str, Any]] = []
        for gkey in sorted(groups.keys()):
            if gkey in val_keys:
                new_val.extend(groups[gkey])
            else:
                new_train.extend(groups[gkey])
        train_out, val_out = new_train, new_val

    train_out_path = out_root / f"{backbone}_train_toned.jsonl"
    val_out_path = out_root / f"{backbone}_val_toned.jsonl"
    write_jsonl_atomic(train_out_path, train_out)
    write_jsonl_atomic(val_out_path, val_out)

    # Final post-export 100%-consistency verification
    validate_toned_records(
        train_out,
        kind=f"{backbone}_train_exported",
        expected_style=target_tone_style,
        min_tbu_coverage=min_tbu_coverage,
        require_all_tbus=require_all_tbus,
    )
    if val_out:
        validate_toned_records(
            val_out,
            kind=f"{backbone}_val_exported",
            expected_style=target_tone_style,
            min_tbu_coverage=min_tbu_coverage,
            require_all_tbus=require_all_tbus,
        )

    summary = {
        "backbone": backbone,
        "target_tone_style": target_tone_style,
        "target_sr": eff_sr,
        "target_rms_dbfs": eff_dbfs,
        "normalize_audio_loudness": bool(normalize_audio_loudness),
        "train_jsonl": str(train_out_path),
        "val_jsonl": str(val_out_path),
        "n_train": len(train_out),
        "n_val": len(val_out),
        "n_excluded_holdout": int(excl_train + excl_val),
        "excluded_ids": sorted(excl_set),
        "n_rehydrated": int(n_rehydrated),
        "sources_filter": sorted(sources_set) if sources_set else None,
        "input_validation": {
            "train": train_val_report,
            "val": val_val_report,
        },
        "created_utc": _utc_now(),
    }
    write_json_atomic(out_root / "prep_manifest_stats.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 6. Counterfactual Tone-Swap Generator (Kill-Gate 2.3)
# ---------------------------------------------------------------------------
def parse_tone_pattern(pattern: str) -> list[str]:
    """Parse dot-delimited Akan tone pattern like `'H.H'`, `'L.L.H'`, `'H.H.!H'`."""
    tokens = [tok.strip() for tok in str(pattern or "").split(".") if tok.strip()]
    out: list[str] = []
    for tok in tokens:
        up = tok.upper()
        if up not in VALID_TONE_LABELS:
            raise ValueError(f"Unsupported tone token {tok!r} in pattern {pattern!r}")
        out.append(up)
    return out


def flip_akan_tone(tone: str) -> tuple[str, int]:
    """Flip an Akan surface tone (`H <-> L`, `!H -> L`), returning `(flipped_tone, flip_dir)`.

    `flip_dir` is `+1` when pitch is commanded to RISE (`L -> H`) and `-1` when pitch is
    commanded to FALL (`H -> L` or `!H -> L`).
    """
    t = str(tone).strip().upper()
    if t == "L":
        return "H", +1
    if t in ("H", "!H"):
        return "L", -1
    raise ValueError(f"Cannot flip unsupported tone {tone!r}")


def _locate_target_span(base_text: str, target_word: str) -> tuple[int, int]:
    """Locate `target_word` (single or multi-word) inside untoned `base_text` on word boundaries."""
    target_clean = strip_surface_tones(str(target_word).strip())
    if not target_clean:
        raise ValueError("Empty target_word")
    # Word-boundary regex tolerant of Akan extended Latin characters (ɛ/ɔ)
    escaped = re.escape(target_clean)
    pat = re.compile(
        rf"(?<![A-Za-zƐɛƆɔ]){escaped}(?![A-Za-zƐɛƆɔ])",
        flags=re.IGNORECASE,
    )
    m = pat.search(base_text)
    if m is not None:
        return int(m.start()), int(m.end())
    # Case-insensitive substring fallback
    idx = base_text.lower().find(target_clean.lower())
    if idx >= 0:
        return idx, idx + len(target_clean)
    raise ValueError(f"target_word {target_clean!r} not found in sentence {base_text!r}")


def build_counterfactual_pair(
    item: Mapping[str, Any],
    *,
    toned_sentence: str | None = None,
    style: str = "unicode",
    require_full_sentence_tones: bool = True,
    min_tbu_coverage: float = 0.85,
) -> dict[str, Any]:
    """Build one `(original_toned, counterfactual_toned)` pair for Kill-Gate 2.3.

    - Enforces 100%-consistency law on the original sentence (carrier + target).
    - Keeps every carrier TBU 100% identical between `original_text` and `counterfactual_text`.
    - Flips `H <-> L` (`!H -> L`) strictly on the TBUs inside `target_word`, aligning with
      `expected_tone_pattern` when present.
    - Returns exact target character/TBU spans and per-TBU `flip_dirs` (`+1` for `L->H`, `-1`
      for `H->L`) for localized signed `ΔF0` scoring.
    """
    if style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported tone style {style!r}")

    item_id = str(item.get("id") or "mp_unknown")
    target_word = str(item.get("target_word") or "").strip()
    if not target_word:
        raise ValueError(f"minimal pair item {item_id!r} missing target_word")

    src_toned = toned_sentence
    if not src_toned:
        pref_keys = (
            ("toned_ascii", "toned_text", "toned_unicode", "text_toned", "diacritized_text", "twi_text_toned")
            if style == "ascii"
            else ("toned_unicode", "toned_text", "toned_ascii", "text_toned", "diacritized_text", "twi_text_toned")
        )
        for key in pref_keys:
            val = item.get(key)
            if val is not None and str(val).strip():
                src_toned = str(val).strip()
                break
    if not src_toned:
        cand = str(item.get("twi_text") or item.get("text") or "").strip()
        if require_full_sentence_tones:
            # Will fail fast via validate_toned_text if untoned!
            src_toned = cand
        else:
            src_toned = cand

    parsed = validate_toned_text(
        src_toned,
        expected_style="auto",
        min_tbu_coverage=min_tbu_coverage,
        require_all_tbus=False,
        label=f"minimal_pair[{item_id}]",
    )

    base_text = parsed["base_text"]
    tbu_positions = parsed["tbu_positions"]
    orig_tbu_tones = list(parsed["tbu_tones"])

    span_start, span_end = _locate_target_span(base_text, target_word)
    target_tbu_indices = [
        idx for idx, pos in enumerate(tbu_positions) if span_start <= pos < span_end
    ]
    if not target_tbu_indices:
        raise ValueError(
            f"target_word {target_word!r} in {item_id!r} has 0 Akan TBUs inside span "
            f"[{span_start}:{span_end}] ({base_text[span_start:span_end]!r})"
        )

    # Use explicit expected_tone_pattern when length matches all target TBUs (e.g. ɔnkɔ = L.L.H)
    # or all target vowels (e.g. pam = L, Kofi dan = H.H.!H); else use existing diacritized tones.
    expected_pat_str = str(item.get("expected_tone_pattern") or "").strip()
    expected_pat = parse_tone_pattern(expected_pat_str) if expected_pat_str else []
    target_vowel_indices = [
        idx for idx in target_tbu_indices if base_text[tbu_positions[idx]] in AKAN_VOWELS
    ]

    active_target_indices: list[int] = []
    orig_target_tones: list[str] = []
    if expected_pat and len(expected_pat) == len(target_tbu_indices):
        for t_idx, pat_t in zip(target_tbu_indices, expected_pat):
            orig_tbu_tones[t_idx] = pat_t
            active_target_indices.append(t_idx)
            orig_target_tones.append(pat_t)
    elif expected_pat and len(expected_pat) == len(target_vowel_indices):
        for t_idx, pat_t in zip(target_vowel_indices, expected_pat):
            orig_tbu_tones[t_idx] = pat_t
            active_target_indices.append(t_idx)
            orig_target_tones.append(pat_t)
    else:
        for t_idx in target_tbu_indices:
            t_lbl = orig_tbu_tones[t_idx]
            if t_lbl is not None:
                active_target_indices.append(t_idx)
                orig_target_tones.append(t_lbl)
        if not active_target_indices:
            if not expected_pat:
                raise ToneConsistencyError(
                    f"minimal_pair[{item_id}]: target_word {target_word!r} has no tone marks"
                )
            for k_i, t_idx in enumerate(target_tbu_indices):
                t_lbl = expected_pat[min(k_i, len(expected_pat) - 1)]
                orig_tbu_tones[t_idx] = t_lbl
                active_target_indices.append(t_idx)
                orig_target_tones.append(t_lbl)

    cf_tbu_tones = list(orig_tbu_tones)
    cf_target_tones: list[str] = []
    flip_dirs: list[int] = []
    for t_idx, orig_t in zip(active_target_indices, orig_target_tones):
        flipped_t, fdir = flip_akan_tone(orig_t)
        cf_tbu_tones[t_idx] = flipped_t
        cf_target_tones.append(flipped_t)
        flip_dirs.append(fdir)

    original_text = apply_surface_tones(base_text, orig_tbu_tones, style=style)
    counterfactual_text = apply_surface_tones(base_text, cf_tbu_tones, style=style)

    # Sanity invariants: base text preserved, carrier identical, target strictly flipped
    assert strip_surface_tones(original_text) == base_text
    assert strip_surface_tones(counterfactual_text) == base_text
    assert original_text != counterfactual_text

    n_chars = max(1, len(base_text))
    n_tbus = max(1, len(tbu_positions))
    tbu_start_frac = target_tbu_indices[0] / float(n_tbus)
    tbu_end_frac = (target_tbu_indices[-1] + 1) / float(n_tbus)
    char_start_frac = span_start / float(n_chars)
    char_end_frac = span_end / float(n_chars)

    net_dir_sum = sum(flip_dirs)
    net_expected_sign = +1 if net_dir_sum > 0 else (-1 if net_dir_sum < 0 else 0)

    return {
        "id": item_id,
        "pair_group": str(item.get("pair_group") or ""),
        "category": str(item.get("category") or "unknown"),
        "target_word": target_word,
        "base_text": base_text,
        "tone_style": style,
        "original_text": original_text,
        "counterfactual_text": counterfactual_text,
        "original_target_tones": orig_target_tones,
        "counterfactual_target_tones": cf_target_tones,
        "flip_dirs": flip_dirs,
        "net_expected_sign": int(net_expected_sign),
        "target_char_span": [int(span_start), int(span_end)],
        "target_tbu_indices": [int(x) for x in target_tbu_indices],
        "total_tbus": int(n_tbus),
        "target_frac_window": [
            round(0.5 * (tbu_start_frac + char_start_frac), 5),
            round(0.5 * (tbu_end_frac + char_end_frac), 5),
        ],
        "expected_tone_pattern": expected_pat_str,
    }


def build_counterfactual_suite(
    minimal_pairs: Sequence[Mapping[str, Any]],
    *,
    diacritized_prompts: Mapping[str, str] | Sequence[Mapping[str, Any]] | None = None,
    style: str = "unicode",
    min_tbu_coverage: float = 0.85,
) -> list[dict[str, Any]]:
    """Build the full 40-pair counterfactual tone-swap suite enforcing 100%-consistency."""
    prompt_map: dict[str, str] = {}
    if isinstance(diacritized_prompts, Mapping):
        for k, v in diacritized_prompts.items():
            prompt_map[str(k)] = str(v)
    elif diacritized_prompts is not None:
        for row in diacritized_prompts:
            rid = str(row.get("id") or row.get("k") or "")
            txt, _ = _extract_record_toned_text(row)
            if rid and txt:
                prompt_map[rid] = txt

    pairs: list[dict[str, Any]] = []
    for item in minimal_pairs:
        iid = str(item.get("id") or "")
        toned = prompt_map.get(iid)
        pairs.append(
            build_counterfactual_pair(
                item,
                toned_sentence=toned,
                style=style,
                require_full_sentence_tones=True,
                min_tbu_coverage=min_tbu_coverage,
            )
        )
    return pairs


# ---------------------------------------------------------------------------
# 7. F0 Extraction & Counterfactual Tone-Swap Acoustic Scorer
# ---------------------------------------------------------------------------
def _extract_f0_hz_autocorr(
    y: np.ndarray,
    sr: int,
    *,
    hop_s: float = 0.010,
    win_s: float = 0.040,
    pitch_floor: float = 65.0,
    pitch_ceiling: float = 400.0,
    voicing_thresh: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy normalized-autocorrelation F0 tracker (fallback when parselmouth unavailable)."""
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    hop = max(1, int(round(sr * hop_s)))
    win = max(64, int(round(sr * win_s)))
    if len(y64) < win:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    n_frames = 1 + (len(y64) - win) // hop
    times = (np.arange(n_frames, dtype=float) * hop + 0.5 * win) / float(sr)
    f0 = np.full(n_frames, np.nan, dtype=float)

    min_lag = max(1, int(math.floor(sr / float(pitch_ceiling))))
    max_lag = min(win - 2, int(math.ceil(sr / float(pitch_floor))))
    if max_lag <= min_lag:
        return times, f0

    hann = np.hanning(win)
    global_rms = float(np.sqrt(np.mean(y64 * y64)))
    energy_floor = max(1e-6, 0.05 * global_rms)

    for idx in range(n_frames):
        seg = y64[idx * hop : idx * hop + win]
        seg = seg - float(np.mean(seg))
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < energy_floor:
            continue
        wseg = seg * hann
        nfft = 1 << int(math.ceil(math.log2(2 * win)))
        spec = np.fft.rfft(wseg, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        if ac[0] <= 1e-12:
            continue
        nac = ac / ac[0]
        region = nac[min_lag : max_lag + 1]
        best_off = int(np.argmax(region))
        peak_val = float(region[best_off])
        if peak_val < voicing_thresh:
            continue
        lag = float(min_lag + best_off)
        # Parabolic interpolation around peak for sub-sample F0 accuracy
        if 0 < best_off < len(region) - 1:
            y0 = float(region[best_off - 1])
            y1 = float(region[best_off])
            y2 = float(region[best_off + 1])
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                lag += float(np.clip(delta, -0.5, 0.5))
        if lag > 0:
            f0[idx] = float(sr) / lag
    return times, f0


def extract_f0_hz_aligned(
    wav: np.ndarray,
    sr: int,
    *,
    hop_s: float = 0.010,
    adaptive: bool = True,
    pitch_floor: float = 65.0,
    pitch_ceiling: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frame-aligned `(times_s, f0_hz)` using Praat/Parselmouth 2-pass adaptive
    bounds (matching `stage3_eval_v2.f0_hz_v2`), falling back to pure-NumPy autocorr if needed."""
    y64 = np.asarray(wav, dtype=np.float64)
    if y64.ndim > 1:
        y64 = y64.mean(axis=1) if y64.shape[0] >= y64.shape[1] else y64.mean(axis=0)
    y64 = y64.reshape(-1)
    if len(y64) == 0 or int(sr) <= 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    try:
        import parselmouth

        min_samples = int(math.ceil(3.2 * float(sr) / max(float(pitch_floor), 1.0)))
        if len(y64) >= min_samples and np.any(np.abs(y64) > 0):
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
                    med = float(np.median(f1[v1]))
                    fl2 = max(float(pitch_floor), 0.55 * med)
                    ce2 = min(float(pitch_ceiling), 2.0 * med)
                    if ce2 > fl2 + 10.0:
                        try:
                            p = snd.to_pitch_ac(
                                time_step=float(hop_s),
                                pitch_floor=fl2,
                                pitch_ceiling=ce2,
                            )
                        except Exception:
                            pass
            freqs = np.asarray(p.selected_array["frequency"], dtype=float)
            xs = np.asarray(p.xs(), dtype=float)
            out = np.where(freqs > 0, freqs, np.nan)
            return xs, out
    except Exception:
        pass

    return _extract_f0_hz_autocorr(
        y64,
        int(sr),
        hop_s=hop_s,
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
    )


def _active_speech_bounds_s(wav: np.ndarray, sr: int, *, thresh_db: float = -35.0) -> tuple[float, float]:
    y = np.asarray(wav, dtype=np.float64).reshape(-1)
    dur = len(y) / float(sr) if sr > 0 else 0.0
    if len(y) == 0 or sr <= 0:
        return 0.0, 0.0
    frame_len = max(1, int(round(sr * 0.010)))
    n_full = len(y) // frame_len
    if n_full == 0:
        return 0.0, dur
    blocks = y[: n_full * frame_len].reshape(n_full, frame_len)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    peak = float(np.max(db))
    active = db >= max(float(thresh_db), peak - 30.0)
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return 0.0, dur
    t0 = float(idx[0] * frame_len) / float(sr)
    t1 = float(min(len(y), (idx[-1] + 1) * frame_len)) / float(sr)
    return t0, max(t0 + 1e-3, t1)


def _window_median(times: np.ndarray, vals: np.ndarray, t0: float, t1: float) -> float:
    mask = (times >= t0) & (times <= t1) & np.isfinite(vals)
    if np.any(mask):
        return float(np.median(vals[mask]))
    # Slight +/- 15 ms tolerance for narrow monosyllables
    mask_pad = (times >= t0 - 0.015) & (times <= t1 + 0.015) & np.isfinite(vals)
    if np.any(mask_pad):
        return float(np.median(vals[mask_pad]))
    return float("nan")


def score_counterfactual_pair(
    orig_wav: np.ndarray,
    cf_wav: np.ndarray,
    sr: int,
    *,
    flip_dirs: Sequence[int],
    target_frac_window: tuple[float, float] | Sequence[float] | None = None,
    orig_target_window_s: tuple[float, float] | None = None,
    cf_target_window_s: tuple[float, float] | None = None,
    min_signed_delta_st: float = KILL_GATE_DEFAULTS["min_signed_delta_f0_st"],
    adaptive: bool = True,
) -> dict[str, Any]:
    """Measure signed `ΔF0` (semitones) between original and H<->L counterfactual audio
    on the target word window, with carrier-baseline normalization and per-TBU sub-windows.

    Sign convention:
      - Each target TBU `k` has `flip_dirs[k] in {+1, -1}` (`+1` for `L->H`, `-1` for `H->L`).
      - `sub_delta_k = f0_st(cf, subwin_k) - f0_st(orig, subwin_k)` (carrier-referenced).
      - `signed_sub_delta_k = flip_dirs[k] * sub_delta_k`.
      - Positive `signed_delta_f0_st` ALWAYS means the TTS moved F0 in the commanded direction
        (even for mixed-melody words like `pàpá [L.H] -> pápà [H.L]`).
    """
    dirs = [int(d) for d in flip_dirs if int(d) in (-1, +1)]
    if not dirs:
        raise ValueError("flip_dirs must contain at least one +1 or -1 entry")

    t_orig, hz_orig = extract_f0_hz_aligned(orig_wav, sr, adaptive=adaptive)
    t_cf, hz_cf = extract_f0_hz_aligned(cf_wav, sr, adaptive=adaptive)

    act_o0, act_o1 = _active_speech_bounds_s(orig_wav, sr)
    act_c0, act_c1 = _active_speech_bounds_s(cf_wav, sr)

    if orig_target_window_s is not None:
        wo0, wo1 = float(orig_target_window_s[0]), float(orig_target_window_s[1])
    elif target_frac_window is not None:
        f0_frac, f1_frac = float(target_frac_window[0]), float(target_frac_window[1])
        wo0 = act_o0 + f0_frac * (act_o1 - act_o0)
        wo1 = act_o0 + f1_frac * (act_o1 - act_o0)
    else:
        wo0, wo1 = act_o0, act_o1

    if cf_target_window_s is not None:
        wc0, wc1 = float(cf_target_window_s[0]), float(cf_target_window_s[1])
    elif target_frac_window is not None:
        f0_frac, f1_frac = float(target_frac_window[0]), float(target_frac_window[1])
        wc0 = act_c0 + f0_frac * (act_c1 - act_c0)
        wc1 = act_c0 + f1_frac * (act_c1 - act_c0)
    else:
        wc0, wc1 = act_c0, act_c1

    # Carrier reference F0 (outside target window) removes global pitch drift between takes
    carrier_mask_o = ((t_orig < wo0) | (t_orig > wo1)) & np.isfinite(hz_orig) & (hz_orig > 0)
    carrier_mask_c = ((t_cf < wc0) | (t_cf > wc1)) & np.isfinite(hz_cf) & (hz_cf > 0)
    voiced_o = np.isfinite(hz_orig) & (hz_orig > 0)
    voiced_c = np.isfinite(hz_cf) & (hz_cf > 0)

    if not np.any(voiced_o) or not np.any(voiced_c):
        return {
            "valid": False,
            "reason": "no_voiced_f0",
            "signed_delta_f0_st": float("nan"),
            "raw_delta_f0_st": float("nan"),
            "carrier_delta_f0_st": float("nan"),
            "subwindow_signed_deltas_st": [],
            "flip_direction_correct": False,
            "exceeds_threshold": False,
            "orig_target_window_s": [round(wo0, 4), round(wo1, 4)],
            "cf_target_window_s": [round(wc0, 4), round(wc1, 4)],
        }

    # Global reference Hz for measuring raw carrier shift
    global_ref_hz = float(np.median(hz_orig[carrier_mask_o])) if int(np.sum(carrier_mask_o)) >= 3 else float(np.median(hz_orig[voiced_o]))
    ref_o_hz = float(np.median(hz_orig[carrier_mask_o])) if int(np.sum(carrier_mask_o)) >= 3 else float(np.median(hz_orig[voiced_o]))
    ref_c_hz = float(np.median(hz_cf[carrier_mask_c])) if int(np.sum(carrier_mask_c)) >= 3 else float(np.median(hz_cf[voiced_c]))

    carrier_delta_st = (
        float(12.0 * math.log2(ref_c_hz / ref_o_hz))
        if (int(np.sum(carrier_mask_o)) >= 3 and int(np.sum(carrier_mask_c)) >= 3)
        else 0.0
    )

    # Carrier-referenced semitone tracks (isolates target-word F0 shift from global utterance offset)
    st_orig = np.where(voiced_o, 12.0 * np.log2(np.maximum(hz_orig, 1e-6) / ref_o_hz), np.nan)
    st_cf = np.where(voiced_c, 12.0 * np.log2(np.maximum(hz_cf, 1e-6) / ref_c_hz), np.nan)

    # Whole-window raw ΔF0 (carrier-referenced)
    med_o_win = _window_median(t_orig, st_orig, wo0, wo1)
    med_c_win = _window_median(t_cf, st_cf, wc0, wc1)
    raw_delta_st = float(med_c_win - med_o_win) if (math.isfinite(med_o_win) and math.isfinite(med_c_win)) else float("nan")

    # Per-TBU sub-window signed ΔF0 (handles both pure H.H/L.L and mixed L.H/L.L.H melodies!)
    n_sub = len(dirs)
    sub_signed: list[float] = []
    sub_raw: list[float] = []
    for k in range(n_sub):
        frac_a = k / float(n_sub)
        frac_b = (k + 1) / float(n_sub)
        so0 = wo0 + frac_a * (wo1 - wo0)
        so1 = wo0 + frac_b * (wo1 - wo0)
        sc0 = wc0 + frac_a * (wc1 - wc0)
        sc1 = wc0 + frac_b * (wc1 - wc0)
        mo = _window_median(t_orig, st_orig, so0, so1)
        mc = _window_median(t_cf, st_cf, sc0, sc1)
        if math.isfinite(mo) and math.isfinite(mc):
            d_raw = float(mc - mo)
            sub_raw.append(d_raw)
            sub_signed.append(float(dirs[k]) * d_raw)

    if sub_signed:
        signed_delta_st = float(np.mean(sub_signed))
    elif math.isfinite(raw_delta_st) and sum(dirs) != 0:
        sign_net = 1.0 if sum(dirs) > 0 else -1.0
        signed_delta_st = float(sign_net * raw_delta_st)
    else:
        signed_delta_st = float("nan")

    valid = math.isfinite(signed_delta_st)
    return {
        "valid": valid,
        "signed_delta_f0_st": round(signed_delta_st, 4) if valid else float("nan"),
        "raw_delta_f0_st": round(raw_delta_st, 4) if math.isfinite(raw_delta_st) else float("nan"),
        "carrier_delta_f0_st": round(carrier_delta_st, 4),
        "global_ref_hz": round(global_ref_hz, 2),
        "n_subwindows_scored": len(sub_signed),
        "n_subwindows_expected": n_sub,
        "subwindow_raw_deltas_st": [round(x, 4) for x in sub_raw],
        "subwindow_signed_deltas_st": [round(x, 4) for x in sub_signed],
        "flip_direction_correct": bool(valid and signed_delta_st > 0.0),
        "exceeds_threshold": bool(valid and signed_delta_st >= float(min_signed_delta_st)),
        "orig_target_window_s": [round(wo0, 4), round(wo1, 4)],
        "cf_target_window_s": [round(wc0, 4), round(wc1, 4)],
    }


def _one_sided_positive_p_value(values: Sequence[float]) -> tuple[float | None, str]:
    """One-sided test for median(values) > 0 via Wilcoxon signed-rank (or exact sign test)."""
    arr = np.array([float(v) for v in values if math.isfinite(float(v))], dtype=float)
    n = len(arr)
    if n == 0:
        return None, "none"
    nonzero = arr[np.abs(arr) > 1e-9]
    if len(nonzero) == 0:
        return 1.0, "all_zero"
    try:
        from scipy.stats import wilcoxon

        if len(nonzero) >= 5:
            res = wilcoxon(nonzero, alternative="greater")
            return float(res.pvalue), "wilcoxon_greater"
    except Exception:
        pass
    # Exact binomial sign test P(X >= k | p=0.5)
    k_pos = int(np.sum(nonzero > 0.0))
    m = len(nonzero)
    p_val = sum(math.comb(m, j) for j in range(k_pos, m + 1)) / float(2**m)
    return float(p_val), "exact_sign_test"


def aggregate_counterfactual_scores(
    pair_rows: Sequence[Mapping[str, Any]],
    *,
    min_signed_delta_st: float = KILL_GATE_DEFAULTS["min_signed_delta_f0_st"],
    min_flip_accuracy: float = KILL_GATE_DEFAULTS["min_flip_accuracy"],
    max_p_value: float = KILL_GATE_DEFAULTS["max_p_value"],
    max_abs_carrier_delta_st: float = KILL_GATE_DEFAULTS["max_abs_carrier_delta_st"],
) -> dict[str, Any]:
    """Aggregate per-pair counterfactual tone-swap scores & evaluate Counterfactual Gate."""
    valid_rows = [
        r for r in pair_rows if r.get("valid") and r.get("signed_delta_f0_st") is not None and math.isfinite(float(r["signed_delta_f0_st"]))
    ]
    deltas = [float(r["signed_delta_f0_st"]) for r in valid_rows]
    carrier_abs = [abs(float(r.get("carrier_delta_f0_st", 0.0))) for r in valid_rows]

    n_total = len(pair_rows)
    n_valid = len(valid_rows)
    mean_delta = float(np.mean(deltas)) if deltas else float("nan")
    median_delta = float(np.median(deltas)) if deltas else float("nan")
    std_delta = float(np.std(deltas, ddof=1)) if len(deltas) >= 2 else 0.0
    flip_acc = float(np.mean([d > 0.0 for d in deltas])) if deltas else 0.0
    strong_rate = float(np.mean([d >= float(min_signed_delta_st) for d in deltas])) if deltas else 0.0
    mean_abs_carrier = float(np.mean(carrier_abs)) if carrier_abs else float("nan")
    p_val, p_method = _one_sided_positive_p_value(deltas)

    # Per-category summary
    by_cat: dict[str, list[Mapping[str, Any]]] = {}
    for r in valid_rows:
        by_cat.setdefault(str(r.get("category") or "unknown"), []).append(r)
    categories: dict[str, Any] = {}
    for cat, crows in sorted(by_cat.items()):
        cd = [float(x["signed_delta_f0_st"]) for x in crows]
        categories[cat] = {
            "n": len(cd),
            "mean_signed_delta_f0_st": round(float(np.mean(cd)), 4),
            "median_signed_delta_f0_st": round(float(np.median(cd)), 4),
            "flip_accuracy": round(float(np.mean([d > 0.0 for d in cd])), 4),
            "strong_flip_rate": round(float(np.mean([d >= float(min_signed_delta_st) for d in cd])), 4),
        }

    checks = {
        "pass_mean_signed_delta": bool(math.isfinite(mean_delta) and mean_delta >= float(min_signed_delta_st)),
        "pass_flip_accuracy": bool(n_valid > 0 and flip_acc >= float(min_flip_accuracy)),
        "pass_p_value": bool(p_val is not None and p_val <= float(max_p_value)),
        "pass_carrier_localization": bool(
            math.isfinite(mean_abs_carrier) and mean_abs_carrier <= float(max_abs_carrier_delta_st)
        ),
    }
    counterfactual_pass = all(checks.values()) and n_valid > 0

    return {
        "n_pairs_total": n_total,
        "n_pairs_valid": n_valid,
        "mean_signed_delta_f0_st": round(mean_delta, 4) if math.isfinite(mean_delta) else None,
        "median_signed_delta_f0_st": round(median_delta, 4) if math.isfinite(median_delta) else None,
        "std_signed_delta_f0_st": round(std_delta, 4) if math.isfinite(std_delta) else None,
        "flip_accuracy": round(flip_acc, 4),
        "strong_flip_rate": round(strong_rate, 4),
        "mean_abs_carrier_delta_st": round(mean_abs_carrier, 4) if math.isfinite(mean_abs_carrier) else None,
        "p_value": round(p_val, 6) if p_val is not None else None,
        "p_value_method": p_method,
        "by_category": categories,
        "checks": checks,
        "counterfactual_pass": counterfactual_pass,
    }


def evaluate_kill_gate_23(
    counterfactual_summary: Mapping[str, Any],
    *,
    eval_v2_summary: Mapping[str, Any] | None = None,
    cer_pct: float | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine Counterfactual Tone-Swap Test + Eval v2 (`unit_r`, 2-class H/L `tone_bacc`,
    Tier-4 voice-quality guardrail) + CER guardrail into the formal Kill-Gate 2.3 verdict."""
    th = dict(KILL_GATE_DEFAULTS)
    if thresholds:
        th.update(thresholds)

    # Extract Eval v2 metrics from either `stage3_eval_v2.py` summary schema or flat dict
    unit_r: float | None = None
    tone_bacc_2cl: float | None = None
    tier4_hnr_db: float | None = None
    tier4_glitch: float | None = None
    tier4_on_means_pass: int | None = None
    tier4_all_pass_rate: float | None = None

    if eval_v2_summary:
        overall = eval_v2_summary.get("overall") if isinstance(eval_v2_summary.get("overall"), Mapping) else eval_v2_summary
        _u = _first_not_none(overall.get("unit_r_mean"), overall.get("unit_r"))
        if _u is not None:
            unit_r = float(_u)
        _t = _first_not_none(overall.get("tone_bacc_2class_mean"), overall.get("tone_bacc_2class"), overall.get("tone_bacc"))
        if _t is not None:
            tone_bacc_2cl = float(_t)

        _h = _first_not_none(overall.get("hnr_db_mean"), overall.get("hnr_db"))
        if _h is not None:
            tier4_hnr_db = float(_h)
        _g = _first_not_none(overall.get("pitch_glitch_rate_mean"), overall.get("pitch_glitch_rate"))
        if _g is not None:
            tier4_glitch = float(_g)

        t4 = eval_v2_summary.get("tier4_guardrail") if isinstance(eval_v2_summary.get("tier4_guardrail"), Mapping) else {}
        on_means = t4.get("on_means") if isinstance(t4.get("on_means"), Mapping) else (
            overall.get("tier4_on_means") if isinstance(overall.get("tier4_on_means"), Mapping) else {}
        )
        _omp = _first_not_none(on_means.get("tier4_pass_count"))
        if _omp is not None:
            tier4_on_means_pass = int(_omp)
        _apr = _first_not_none(t4.get("clip_all_pass_rate"))
        if _apr is not None:
            tier4_all_pass_rate = float(_apr)
        if cer_pct is None:
            _c = _first_not_none(overall.get("cer_pct"), eval_v2_summary.get("cer_pct") if isinstance(eval_v2_summary, Mapping) else None)
            if _c is not None:
                cer_pct = float(_c)

    cf_pass = bool(counterfactual_summary.get("counterfactual_pass", False))
    pass_unit_r = (
        bool(unit_r is not None and math.isfinite(unit_r) and unit_r >= float(th["min_eval_v2_unit_r"]))
        if eval_v2_summary is not None
        else None
    )
    pass_bacc_2cl = (
        bool(
            tone_bacc_2cl is not None
            and math.isfinite(tone_bacc_2cl)
            and tone_bacc_2cl >= float(th["min_eval_v2_tone_bacc_2class"])
        )
        if eval_v2_summary is not None
        else None
    )

    tier4_checks: dict[str, bool | None] = {
        "pass_hnr_db": (
            bool(tier4_hnr_db >= float(th["min_tier4_hnr_db"]))
            if (tier4_hnr_db is not None and math.isfinite(tier4_hnr_db))
            else None
        ),
        "pass_pitch_glitch_rate": (
            bool(tier4_glitch <= float(th["max_tier4_pitch_glitch_rate"]))
            if (tier4_glitch is not None and math.isfinite(tier4_glitch))
            else None
        ),
        "pass_on_means_count": (
            bool(tier4_on_means_pass >= int(th["min_tier4_on_means_pass"]))
            if tier4_on_means_pass is not None
            else None
        ),
    }
    evaluated_t4 = [v for v in tier4_checks.values() if v is not None]
    pass_tier4 = all(evaluated_t4) if evaluated_t4 else None
    pass_cer = (
        bool(math.isfinite(float(cer_pct)) and float(cer_pct) <= float(th["max_cer_pct"]))
        if cer_pct is not None
        else None
    )

    required_gates: dict[str, bool | None] = {
        "counterfactual_tone_swap": cf_pass,
        "eval_v2_unit_r": pass_unit_r,
        "eval_v2_tone_bacc_2class": pass_bacc_2cl,
        "tier4_voice_quality_guardrail": pass_tier4,
        "cer_guardrail": pass_cer,
    }
    # Every gate that was evaluated must pass; counterfactual_tone_swap is always mandatory.
    all_pass = cf_pass and all(v is not False for v in required_gates.values())
    if eval_v2_summary is not None:
        all_pass = all_pass and bool(pass_unit_r) and bool(pass_bacc_2cl) and (pass_tier4 is not False)

    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "pass": bool(all_pass),
        "thresholds": th,
        "gates": required_gates,
        "counterfactual": dict(counterfactual_summary),
        "eval_v2": {
            "present": eval_v2_summary is not None,
            "unit_r": unit_r,
            "tone_bacc_2class": tone_bacc_2cl,
            "cer_pct": float(cer_pct) if cer_pct is not None else None,
            "tier4": {
                "hnr_db": tier4_hnr_db,
                "pitch_glitch_rate": tier4_glitch,
                "on_means_pass_count": tier4_on_means_pass,
                "clip_all_pass_rate": tier4_all_pass_rate,
                "checks": tier4_checks,
            },
        },
        "evaluated_utc": _utc_now(),
    }


def format_kill_gate_markdown(report: Mapping[str, Any]) -> str:
    """Format Kill-Gate 2.3 report as concise, readable Markdown."""
    cf = report.get("counterfactual") or {}
    ev2 = report.get("eval_v2") or {}
    t4 = ev2.get("tier4") or {}
    gates = report.get("gates") or {}
    th = report.get("thresholds") or KILL_GATE_DEFAULTS

    def _fmt(v: Any, fmt: str = ".4f", suffix: str = "") -> str:
        if v is None:
            return "—"
        try:
            fv = float(v)
            if not math.isfinite(fv):
                return "—"
            return f"{fv:{fmt}}{suffix}"
        except (TypeError, ValueError):
            return str(v)

    def _badge(val: bool | None) -> str:
        if val is True:
            return "PASS"
        if val is False:
            return "FAIL"
        return "SKIP"

    lines = [
        f"# Stage 3 Wave 2 Step 2.3 — Kill-Gate 2.3 Report: **{report.get('verdict', 'FAIL')}**",
        "",
        "| Gate | Metric | Measured | Target | Status |",
        "|---|---|---:|---:|:---:|",
        (
            f"| Counterfactual Tone-Swap | Mean signed ΔF0 | "
            f"{_fmt(cf.get('mean_signed_delta_f0_st'), '+.2f', ' st')} | "
            f">= +{_fmt(th.get('min_signed_delta_f0_st'), '.2f', ' st')} | "
            f"**{_badge(gates.get('counterfactual_tone_swap'))}** |"
        ),
        (
            f"| Counterfactual Tone-Swap | Flip accuracy / p-val | "
            f"{_fmt((cf.get('flip_accuracy') or 0.0) * 100.0, '.1f', '%')} (p={_fmt(cf.get('p_value'), '.4g')}) | "
            f">= {_fmt(float(th.get('min_flip_accuracy', 0.75)) * 100.0, '.0f', '%')} / p<={th.get('max_p_value')} | "
            f"**{_badge((cf.get('checks') or {}).get('pass_flip_accuracy'))}** |"
        ),
        (
            f"| Counterfactual Localization | Mean \\|carrier ΔF0\\| | "
            f"{_fmt(cf.get('mean_abs_carrier_delta_st'), '.2f', ' st')} | "
            f"<= {_fmt(th.get('max_abs_carrier_delta_st'), '.2f', ' st')} | "
            f"**{_badge((cf.get('checks') or {}).get('pass_carrier_localization'))}** |"
        ),
        (
            f"| Eval v2 Tone | `unit_r` | {_fmt(ev2.get('unit_r'), '.4f')} | "
            f">= {_fmt(th.get('min_eval_v2_unit_r'), '.2f')} | "
            f"**{_badge(gates.get('eval_v2_unit_r'))}** |"
        ),
        (
            f"| Eval v2 Tone | 2-class H/L `tone_bacc` | {_fmt(ev2.get('tone_bacc_2class'), '.4f')} | "
            f">= {_fmt(th.get('min_eval_v2_tone_bacc_2class'), '.2f')} | "
            f"**{_badge(gates.get('eval_v2_tone_bacc_2class'))}** |"
        ),
        (
            f"| Tier-4 Voice Quality | HNR / glitch / on-means | "
            f"{_fmt(t4.get('hnr_db'), '.2f', ' dB')} / {_fmt(t4.get('pitch_glitch_rate'), '.4f')} / {t4.get('on_means_pass_count') or '—'}/6 | "
            f">= {th.get('min_tier4_hnr_db')} dB / <= {th.get('max_tier4_pitch_glitch_rate')} / >= {th.get('min_tier4_on_means_pass')}/6 | "
            f"**{_badge(gates.get('tier4_voice_quality_guardrail'))}** |"
        ),
        (
            f"| Intelligibility | Griot CER | {_fmt(ev2.get('cer_pct'), '.2f', '%')} | "
            f"<= {_fmt(th.get('max_cer_pct'), '.1f', '%')} | "
            f"**{_badge(gates.get('cer_guardrail'))}** |"
        ),
        "",
    ]

    by_cat = cf.get("by_category") or {}
    if by_cat:
        lines.extend(
            [
                "## Counterfactual Tone-Swap Breakdown by Category",
                "",
                "| Category | Pairs | Mean signed ΔF0 (st) | Median (st) | Flip Acc | Strong Flip Rate |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for cat, stats in sorted(by_cat.items()):
            lines.append(
                f"| `{cat}` | {stats['n']} | {_fmt(stats['mean_signed_delta_f0_st'], '+.2f')} | "
                f"{_fmt(stats['median_signed_delta_f0_st'], '+.2f')} | "
                f"{_fmt(stats['flip_accuracy'] * 100.0, '.1f', '%')} | "
                f"{_fmt(stats['strong_flip_rate'] * 100.0, '.1f', '%')} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Backbone Synthesis Drivers (OmniVoice & VoxCPM2) & Kill-Gate Runner
# ---------------------------------------------------------------------------
def _to_f32_mono(audio_out: Any) -> np.ndarray:
    wav = audio_out
    if isinstance(wav, (list, tuple)):
        if not wav:
            return np.zeros(0, dtype=np.float32)
        wav = wav[0]
    if hasattr(wav, "detach"):
        wav = wav.detach()
    if hasattr(wav, "float"):
        wav = wav.float()
    if hasattr(wav, "cpu"):
        wav = wav.cpu()
    if hasattr(wav, "numpy"):
        wav = wav.numpy()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0) if arr.shape[0] < arr.shape[-1] else arr.mean(axis=-1)
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


def _create_backbone_synthesizer(
    *,
    backbone: str,
    ckpt_dir: str | Path,
    mode: str = "full_sft",
    base_ckpt_dir: str | Path | None = None,
    ref_wav: str | Path | None = None,
    ref_text: str | None = None,
    device: str = "cuda",
    seed: int = 42,
    tone_style: str = "unicode",
    work_dir: Path | None = None,
    speed: float = 1.0,
    preprocess_prompt: bool = True,
    strip_downstep: bool = False,
    unicode_form: str = "preserve",
    skip_trim: bool = False,
    duration_mode: str = "auto",
    min_duration_s: float | None = None,
    telemetry_out: list[dict[str, Any]] | None = None,
) -> tuple[Callable[[str, int], tuple[np.ndarray, int]], Callable[[], None]]:
    """Build a lazy-loaded synthesizer `fn(toned_text, seed) -> (wav_f32, sr)` for
    `omnivoice` or `voxcpm2`, enforcing 100%-consistency on `ref_text` and every prompt."""
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone!r}")
    if duration_mode not in SUPPORTED_DURATION_MODES:
        raise ValueError(
            f"Unsupported duration_mode: {duration_mode!r}; expected one of {SUPPORTED_DURATION_MODES}"
        )

    speed_f = float(speed)
    if not math.isfinite(speed_f) or speed_f <= 0.0:
        raise ValueError(f"speed must be finite and > 0, got {speed!r}")

    effective_min_dur: float | None = (
        (DEFAULT_SHORT_FLOOR_MIN_DURATION_S if min_duration_s is None else float(min_duration_s))
        if duration_mode == "short_floor_only"
        else (float(min_duration_s) if min_duration_s is not None else None)
    )
    if effective_min_dur is not None and (not math.isfinite(effective_min_dur) or effective_min_dur <= 0.0):
        raise ValueError(f"min_duration_s must be finite and > 0, got {min_duration_s!r}")

    # Apply downstep stripping / unicode normalization to ref_text before validation
    _ref_text = ref_text
    if _ref_text:
        _ref_text = normalize_toned_text(_ref_text, strip_downstep=strip_downstep, unicode_form=unicode_form)
    if ref_wav and _ref_text:
        validate_toned_text(
            _ref_text,
            expected_style=tone_style,
            label=f"{backbone}_ref_text",
        )

    import torch

    def _seed_all(s: int) -> None:
        random.seed(int(s))
        np.random.seed(int(s) % (2**32 - 1))
        torch.manual_seed(int(s))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(s))

    def _bpe_count(text: str, model_obj: Any) -> int | None:
        tok = (
            getattr(model_obj, "text_tokenizer", None)
            or getattr(model_obj, "tokenizer", None)
            or getattr(getattr(model_obj, "llm", None), "tokenizer", None)
            or getattr(getattr(model_obj, "tts_model", None), "text_tokenizer", None)
        )
        if tok is None:
            return None
        try:
            ids = tok.encode(text) if hasattr(tok, "encode") else tok(text)["input_ids"]
            return len(ids)
        except Exception:
            return None

    wdir = Path(work_dir) if work_dir else Path(".")
    wdir.mkdir(parents=True, exist_ok=True)

    if backbone == "omnivoice":
        from omnivoice import OmniVoice
        from omnivoice.utils import lang_map

        lang_map.LANG_IDS.add(OMNIVOICE_LANG_ID)
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        if mode == "lora":
            from omnivoice.utils.lora import load_lora_adapter

            if not base_ckpt_dir:
                raise ValueError("OmniVoice mode='lora' requires --base-model")
            base_m = OmniVoice.from_pretrained(str(base_ckpt_dir), device_map=device, dtype=dtype, load_asr=False)
            model = load_lora_adapter(base_m, str(ckpt_dir), merge=True)
        else:
            # full_sft and zero_shot both load directly from ckpt_dir
            model = OmniVoice.from_pretrained(str(ckpt_dir), device_map=device, dtype=dtype, load_asr=False)
        sr = int(getattr(model, "sampling_rate", OMNIVOICE_SR) or OMNIVOICE_SR)

        # Determine if create_voice_clone_prompt supports preprocess_prompt
        _vcp_sig = inspect.signature(model.create_voice_clone_prompt)
        _vcp_has_pp = "preprocess_prompt" in _vcp_sig.parameters

        vc_prompt = None
        if ref_wav:
            norm_ref = wdir / "ref_omnivoice_n20db.wav"
            write_loudness_matched_wav(ref_wav, norm_ref, target_rms_dbfs=OMNIVOICE_REF_TARGET_DBFS)
            vcp_kw: dict[str, Any] = {
                "ref_audio": str(norm_ref),
                "ref_text": str(_ref_text or ""),
            }
            if _vcp_has_pp:
                vcp_kw["preprocess_prompt"] = preprocess_prompt
            with torch.inference_mode():
                vc_prompt = model.create_voice_clone_prompt(**vcp_kw)

        # Check whether model.generate accepts "duration" kwarg
        _gen_sig = inspect.signature(model.generate)
        _gen_accepts_duration = (
            "duration" in _gen_sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _gen_sig.parameters.values())
        )

        # Pre-compute ref duration: prefer post-preprocess vc_prompt audio tokens, fall back to raw ref_wav
        _ref_dur_s: float | None = None
        if vc_prompt is not None:
            _vp = vc_prompt[0] if isinstance(vc_prompt, (list, tuple)) and len(vc_prompt) > 0 else vc_prompt
            if isinstance(_vp, Mapping):
                _tok_obj = _first_not_none(_vp.get("ref_audio_tokens"), _vp.get("audio_tokens"))
                _vp_fr = _vp.get("frame_rate")
            else:
                _tok_obj = _first_not_none(
                    getattr(_vp, "ref_audio_tokens", None),
                    getattr(_vp, "audio_tokens", None),
                )
                _vp_fr = getattr(_vp, "frame_rate", None)
            if _tok_obj is not None:
                _n_frames: int | None = None
                if hasattr(_tok_obj, "shape") and len(_tok_obj.shape) >= 1:
                    _n_frames = int(_tok_obj.shape[-1])
                elif isinstance(_tok_obj, (list, tuple)) and len(_tok_obj) > 0:
                    _inner: Any = _tok_obj
                    while isinstance(_inner, (list, tuple)) and len(_inner) > 0 and isinstance(_inner[0], (list, tuple)):
                        _inner = _inner[0]
                    _n_frames = len(_inner)
                _fr_val = _first_not_none(
                    _vp_fr,
                    getattr(model, "frame_rate", None),
                    getattr(getattr(model, "audio_tokenizer", None), "frame_rate", None),
                    25.0,
                )
                try:
                    _fr_f = float(_fr_val)
                    if _n_frames is not None and _n_frames > 0 and _fr_f > 0:
                        _ref_dur_s = float(_n_frames / _fr_f)
                except (TypeError, ValueError):
                    pass
        if _ref_dur_s is None and ref_wav:
            try:
                _ref_data, _ref_sr = sf.read(str(ref_wav), dtype="float32")
                if _ref_sr > 0:
                    _ref_dur_s = float(len(_ref_data) / _ref_sr)
            except Exception:
                _ref_dur_s = None

        def _synth_omnivoice(toned_text: str, s: int) -> tuple[np.ndarray, int]:
            _text = normalize_toned_text(toned_text, strip_downstep=strip_downstep, unicode_form=unicode_form)
            validate_toned_text(_text, expected_style=tone_style, label="omnivoice_prompt")
            lang_map.LANG_IDS.add(OMNIVOICE_LANG_ID)
            _seed_all(s)

            # Compute explicit target duration if needed
            est_s: float | None = None
            passed_duration: float | None = None
            if duration_mode == "untoned_weight" and _ref_dur_s is not None and _ref_text:
                ref_stripped = strip_surface_tones(_ref_text)
                prompt_stripped = strip_surface_tones(_text)
                if len(ref_stripped) > 0:
                    ratio = len(prompt_stripped) / len(ref_stripped)
                    est_s = ratio * _ref_dur_s
                    passed_duration = max(est_s, min_duration_s) if min_duration_s is not None else est_s
            elif duration_mode == "floor" and _ref_dur_s is not None and _ref_text:
                ref_stripped = strip_surface_tones(_ref_text)
                prompt_stripped = strip_surface_tones(_text)
                if len(ref_stripped) > 0:
                    ratio = len(prompt_stripped) / len(ref_stripped)
                    est_s = ratio * _ref_dur_s
                    if min_duration_s is not None and est_s < min_duration_s:
                        passed_duration = min_duration_s
            elif duration_mode == "short_floor_only" and _ref_dur_s is not None and _ref_text:
                ref_stripped = strip_surface_tones(_ref_text)
                prompt_stripped = strip_surface_tones(_text)
                if len(ref_stripped) > 0:
                    est_s = (len(prompt_stripped) / len(ref_stripped)) * _ref_dur_s / max(float(speed), 1e-6)
                    assert effective_min_dur is not None
                    passed_duration = effective_min_dur if est_s < effective_min_dur else None

            gen_kw: dict[str, Any] = {
                "text": _text,
                "language": OMNIVOICE_LANG_ID,
                "voice_clone_prompt": vc_prompt,
                "num_step": 32,
                "guidance_scale": 2.0,
                "t_shift": 0.1,
                "speed": float(speed),
                "denoise": False,             # Wave 1 verified fix
                "postprocess_output": False,  # Wave 1 clean_trim contract
                "pad_duration": 0.0,
                "fade_duration": 0.0,
            }
            actual_passed_duration: float | None = None
            if passed_duration is not None and _gen_accepts_duration:
                gen_kw["duration"] = float(passed_duration)
                actual_passed_duration = float(passed_duration)
            with torch.inference_mode():
                out = model.generate(**gen_kw)
            raw_wav = _to_f32_mono(out)
            raw_dur = float(len(raw_wav) / sr) if sr > 0 else 0.0
            if skip_trim:
                wav = raw_wav
            else:
                wav = trim_generated_audio_f32(raw_wav, sr)
            trimmed_dur = float(len(wav) / sr) if sr > 0 else 0.0

            if telemetry_out is not None:
                telemetry_out.append({
                    "raw_duration_s": round(raw_dur, 4),
                    "trimmed_duration_s": round(trimmed_dur, 4),
                    "passed_duration_s": round(actual_passed_duration, 4) if actual_passed_duration is not None else None,
                    "duration_mode": duration_mode,
                    "min_duration_s": round(effective_min_dur, 4) if effective_min_dur is not None else None,
                    "estimated_duration_s": round(est_s, 4) if est_s is not None else None,
                    "ref_duration_used_s": round(_ref_dur_s, 4) if _ref_dur_s is not None else None,
                    "speed": float(speed),
                    "strip_downstep": bool(strip_downstep),
                    "unicode_form": unicode_form,
                    "preprocess_prompt": bool(preprocess_prompt),
                    "skip_trim": bool(skip_trim),
                    "ref_text_chars": len(_ref_text) if _ref_text else 0,
                    "prompt_chars": len(_text),
                    "ref_bpe_tokens": _bpe_count(_ref_text, model) if _ref_text else None,
                    "prompt_bpe_tokens": _bpe_count(_text, model),
                })
            return wav, sr

        def _cleanup() -> None:
            nonlocal model
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return _synth_omnivoice, _cleanup

    # backbone == "voxcpm2"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    from voxcpm import VoxCPM

    init_kw: dict[str, Any] = {
        "voxcpm_model_path": str(base_ckpt_dir or ckpt_dir),
        "optimize": False,
        "device": device,
    }
    if mode == "lora" and base_ckpt_dir:
        init_kw["lora_weights_path"] = str(ckpt_dir)
    if "enable_denoiser" in inspect.signature(VoxCPM.__init__).parameters:
        init_kw["enable_denoiser"] = False
    model = VoxCPM(**init_kw)
    sr = int(getattr(getattr(model, "tts_model", model), "sample_rate", VOXCPM2_SR) or VOXCPM2_SR)

    norm_ref_str: str | None = None
    _vox_ref_dur_s: float | None = None
    if ref_wav:
        norm_ref = wdir / "ref_voxcpm2_n16db.wav"
        write_loudness_matched_wav(ref_wav, norm_ref, target_rms_dbfs=VOXCPM2_TARGET_DBFS)
        norm_ref_str = str(norm_ref)
        try:
            _vref_data, _vref_sr = sf.read(str(ref_wav), dtype="float32")
            if _vref_sr > 0:
                _vox_ref_dur_s = float(len(_vref_data) / _vref_sr)
        except Exception:
            _vox_ref_dur_s = None

    gen_fn = getattr(model, "_generate", None) or getattr(model, "generate", None)
    gen_params = inspect.signature(gen_fn).parameters if gen_fn is not None else {}

    def _synth_voxcpm2(toned_text: str, s: int) -> tuple[np.ndarray, int]:
        _text = normalize_toned_text(toned_text, strip_downstep=strip_downstep, unicode_form=unicode_form)
        validate_toned_text(_text, expected_style=tone_style, label="voxcpm2_prompt")
        _seed_all(s)
        kw: dict[str, Any] = {
            "text": _text,  # Direct toned text; NEVER pass through africa-g2p / ghana-g2p!
            "cfg_value": 2.0,
            "inference_timesteps": 10,
            "normalize": False,
        }
        if norm_ref_str:
            if "reference_wav_path" in gen_params:
                kw["reference_wav_path"] = norm_ref_str
            else:
                kw["prompt_wav_path"] = norm_ref_str
                if _ref_text:
                    kw["prompt_text"] = _ref_text
        if "seed" in gen_params:
            kw["seed"] = int(s)
        with torch.inference_mode():
            out = model.generate(**kw)
        raw_wav = _to_f32_mono(out)
        raw_dur = float(len(raw_wav) / sr) if sr > 0 else 0.0
        if skip_trim:
            wav = raw_wav
        else:
            wav = trim_generated_audio_f32(raw_wav, sr)
        trimmed_dur = float(len(wav) / sr) if sr > 0 else 0.0

        if telemetry_out is not None:
            telemetry_out.append({
                "raw_duration_s": round(raw_dur, 4),
                "trimmed_duration_s": round(trimmed_dur, 4),
                "passed_duration_s": None,
                "duration_mode": duration_mode,
                "min_duration_s": round(effective_min_dur, 4) if effective_min_dur is not None else None,
                "estimated_duration_s": None,
                "ref_duration_used_s": round(_vox_ref_dur_s, 4) if _vox_ref_dur_s is not None else None,
                "speed": float(speed),
                "strip_downstep": bool(strip_downstep),
                "unicode_form": unicode_form,
                "preprocess_prompt": bool(preprocess_prompt),
                "skip_trim": bool(skip_trim),
                "ref_text_chars": len(_ref_text) if _ref_text else 0,
                "prompt_chars": len(_text),
                "ref_bpe_tokens": _bpe_count(_ref_text, model) if _ref_text else None,
                "prompt_bpe_tokens": _bpe_count(_text, model),
            })
        return wav, sr

    def _cleanup() -> None:
        nonlocal model
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _synth_voxcpm2, _cleanup


def run_counterfactual_synth(
    pairs: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path | str,
    synth_fn: Callable[[str, int], tuple[np.ndarray, int]],
    seed: int = 42,
    tone_style: str = "auto",
    force: bool = False,
    telemetry_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize both `original_text` and `counterfactual_text` for every pair (resume-safe)."""
    out_root = Path(out_dir).resolve()
    wav_dir = out_root / "counterfactual_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Pre-validate 100%-consistency on every prompt BEFORE calling synth_fn
    all_prompt_rows: list[dict[str, Any]] = []
    for p in pairs:
        all_prompt_rows.append({"id": f"{p['id']}_orig", "toned_text": p["original_text"]})
        all_prompt_rows.append({"id": f"{p['id']}_cf", "toned_text": p["counterfactual_text"]})
    val_report = validate_toned_records(all_prompt_rows, kind="counterfactual_prompts", expected_style=tone_style)

    manifest_rows: list[dict[str, Any]] = []
    n_cached = 0
    n_synthesized = 0
    for idx, pair in enumerate(pairs):
        pid = str(pair["id"])
        orig_wav_path = wav_dir / f"{pid}_orig.wav"
        cf_wav_path = wav_dir / f"{pid}_cf.wav"

        if (not force) and orig_wav_path.is_file() and cf_wav_path.is_file():
            n_cached += 1
        else:
            # Use identical seed for orig & cf so speaker timbre/prosody variance stays minimal
            pair_seed = int(seed) + idx
            prev_orig = len(telemetry_out) if telemetry_out is not None else 0
            w_orig, sr_o = synth_fn(str(pair["original_text"]), pair_seed)
            if telemetry_out is not None:
                for entry in telemetry_out[prev_orig:]:
                    entry["pair_id"] = pid
                    entry["side"] = "orig"
                    entry["wav"] = str(orig_wav_path)
            prev_cf = len(telemetry_out) if telemetry_out is not None else 0
            w_cf, sr_c = synth_fn(str(pair["counterfactual_text"]), pair_seed)
            if telemetry_out is not None:
                for entry in telemetry_out[prev_cf:]:
                    entry["pair_id"] = pid
                    entry["side"] = "cf"
                    entry["wav"] = str(cf_wav_path)
            if sr_o != sr_c:
                w_cf = _resample_linear_or_scipy(w_cf, sr_c, sr_o)
            sf.write(str(orig_wav_path), np.asarray(w_orig, dtype=np.float32), int(sr_o), subtype="PCM_16")
            sf.write(str(cf_wav_path), np.asarray(w_cf, dtype=np.float32), int(sr_o), subtype="PCM_16")
            n_synthesized += 1

        manifest_rows.append(
            {
                **dict(pair),
                "orig_wav": str(orig_wav_path),
                "cf_wav": str(cf_wav_path),
            }
        )

    if telemetry_out is not None:
        telemetry_path = out_root / "synth_telemetry.json"
        if not force:
            existing_tel = _load_json_if_exists(telemetry_path)
            existing_entries = (existing_tel or {}).get("telemetry") or []
            if existing_entries:
                by_key: dict[tuple[str, str], dict[str, Any]] = {}
                key_order: list[tuple[str, str]] = []
                no_key: list[dict[str, Any]] = []
                for e in existing_entries:
                    if isinstance(e, Mapping) and e.get("pair_id") is not None and e.get("side") is not None:
                        k_pair = (str(e["pair_id"]), str(e["side"]))
                        if k_pair not in by_key:
                            key_order.append(k_pair)
                        by_key[k_pair] = dict(e)
                    elif isinstance(e, Mapping):
                        no_key.append(dict(e))
                for e in telemetry_out:
                    if isinstance(e, Mapping) and e.get("pair_id") is not None and e.get("side") is not None:
                        k_pair = (str(e["pair_id"]), str(e["side"]))
                        if k_pair not in by_key:
                            key_order.append(k_pair)
                        by_key[k_pair] = dict(e)
                    elif isinstance(e, Mapping):
                        no_key.append(dict(e))
                merged_telemetry = [by_key[k_pair] for k_pair in key_order] + no_key
            else:
                merged_telemetry = list(telemetry_out)
        else:
            merged_telemetry = list(telemetry_out)

        if merged_telemetry:
            write_json_atomic(telemetry_path, {
                "telemetry": merged_telemetry,
                "created_utc": _utc_now(),
            })

    synth_meta = {
        "n_pairs": len(pairs),
        "n_synthesized": n_synthesized,
        "n_cached": n_cached,
        "validation": val_report,
        "pairs": manifest_rows,
        "updated_utc": _utc_now(),
    }
    write_json_atomic(out_root / "counterfactual_synth_manifest.json", synth_meta)
    return synth_meta


def run_counterfactual_score(
    synth_manifest: Mapping[str, Any],
    *,
    out_dir: Path | str,
    eval_v2_summary: Mapping[str, Any] | None = None,
    cer_pct: float | None = None,
    thresholds: Mapping[str, Any] | None = None,
    adaptive: bool = True,
) -> dict[str, Any]:
    """Score synthesized `(orig_wav, cf_wav)` pairs, combine with Eval v2, and emit Kill-Gate 2.3 report."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    th = dict(KILL_GATE_DEFAULTS)
    if thresholds:
        th.update(thresholds)

    per_pair: list[dict[str, Any]] = []
    for pair in synth_manifest.get("pairs") or []:
        orig_wav, sr_o = sf.read(str(pair["orig_wav"]), dtype="float32")
        cf_wav, sr_c = sf.read(str(pair["cf_wav"]), dtype="float32")
        if sr_c != sr_o:
            cf_wav = _resample_linear_or_scipy(cf_wav, int(sr_c), int(sr_o))
        sc = score_counterfactual_pair(
            orig_wav,
            cf_wav,
            int(sr_o),
            flip_dirs=pair["flip_dirs"],
            target_frac_window=pair.get("target_frac_window"),
            orig_target_window_s=tuple(pair["orig_target_window_s"]) if pair.get("orig_target_window_s") else None,
            cf_target_window_s=tuple(pair["cf_target_window_s"]) if pair.get("cf_target_window_s") else None,
            min_signed_delta_st=float(th["min_signed_delta_f0_st"]),
            adaptive=adaptive,
        )
        per_pair.append(
            {
                "id": pair["id"],
                "pair_group": pair.get("pair_group", ""),
                "category": pair.get("category", "unknown"),
                "target_word": pair["target_word"],
                "original_target_tones": ".".join(pair.get("original_target_tones") or []),
                "counterfactual_target_tones": ".".join(pair.get("counterfactual_target_tones") or []),
                **sc,
            }
        )

    cf_summary = aggregate_counterfactual_scores(
        per_pair,
        min_signed_delta_st=float(th["min_signed_delta_f0_st"]),
        min_flip_accuracy=float(th["min_flip_accuracy"]),
        max_p_value=float(th["max_p_value"]),
        max_abs_carrier_delta_st=float(th["max_abs_carrier_delta_st"]),
    )
    report = evaluate_kill_gate_23(
        cf_summary,
        eval_v2_summary=eval_v2_summary,
        cer_pct=cer_pct,
        thresholds=th,
    )
    report["per_pair"] = per_pair

    # Write CSV + JSON + Markdown atomically
    csv_fields = [
        "id",
        "pair_group",
        "category",
        "target_word",
        "original_target_tones",
        "counterfactual_target_tones",
        "valid",
        "signed_delta_f0_st",
        "raw_delta_f0_st",
        "carrier_delta_f0_st",
        "flip_direction_correct",
        "exceeds_threshold",
    ]
    csv_path = out_root / "counterfactual_per_pair.csv"
    tmp_csv = csv_path.with_name(f"{csv_path.name}.tmp.{os.getpid()}")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in per_pair:
            writer.writerow(row)
    os.replace(tmp_csv, csv_path)

    write_json_atomic(out_root / "kill_gate_23_report.json", report)
    write_text_atomic(out_root / "kill_gate_23_report.md", format_kill_gate_markdown(report))
    return report


# ---------------------------------------------------------------------------
# 9. Resume-Safe Training Launcher with 30-min Drive Backups & CU Watchdog
# ---------------------------------------------------------------------------
def create_rotating_drive_backup(
    src_dir: Path | str,
    drive_backup_dir: Path | str,
    *,
    slot_index: int = 0,
    skip_patterns: Sequence[str] = ("*.tmp*", "__pycache__"),
) -> Path:
    """Atomically write rotating `ckpt_backup_{a,b}.tar` to Drive (30-min durability)."""
    src_root = Path(src_dir).resolve()
    dst_root = Path(drive_backup_dir).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    slot_name = "ckpt_backup_a.tar" if (int(slot_index) % 2 == 0) else "ckpt_backup_b.tar"
    dst_tar = dst_root / slot_name
    tmp_tar = dst_root / f"{slot_name}.tmp.{os.getpid()}"

    with tarfile.open(tmp_tar, "w") as tf:
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_root).as_posix()
            if any(Path(rel).match(pat) for pat in skip_patterns):
                continue
            tf.inodes.clear()
            tf.add(p, arcname=rel, recursive=False)
    os.replace(tmp_tar, dst_tar)
    return dst_tar


def _find_latest_checkpoint(output_dir: Path) -> tuple[Path | None, int]:
    if not output_dir.is_dir():
        return None, -1
    best_p: Path | None = None
    best_step = -1
    for child in output_dir.iterdir():
        if not child.is_dir():
            continue
        m = _CKPT_STEP_RE.match(child.name)
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step = step
                best_p = child
    return best_p, best_step


def run_supervised_training(
    *,
    backbone: str,
    mode: str,
    train_cmd: Sequence[str],
    output_dir: Path | str,
    drive_out_dir: Path | str | None = None,
    cu_cap: float = DEFAULT_CU_CAP,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    prior_cu: float = 0.0,
    backup_interval_minutes: float = DEFAULT_BACKUP_INTERVAL_MINUTES,
    env_overrides: Mapping[str, str] | None = None,
    sigterm_grace_secs: float = 30.0,
) -> dict[str, Any]:
    """Supervise training subprocess with 30-min rotating Drive backups and CU-cap watchdog."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "train.log"

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if backbone == "voxcpm2":
        env["TORCHDYNAMO_DISABLE"] = "1"
    if env_overrides:
        env.update(env_overrides)

    t_start = time.time()
    last_backup = t_start
    backup_slot = 0
    stop_reason = "completed"

    proc = subprocess.Popen(
        list(train_cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    with open(log_path, "a", encoding="utf-8") as log_f:
        while True:
            ret = proc.poll()
            if proc.stdout is not None:
                ready, _, _ = select.select([proc.stdout], [], [], 1.0)
                if ready:
                    line = proc.stdout.readline()
                    if line:
                        log_f.write(line)
                        log_f.flush()
                        sys.stdout.write(line)
                        sys.stdout.flush()

            now = time.time()
            elapsed_cu = (now - t_start) / 3600.0 * float(cu_per_hour)
            cum_cu = float(prior_cu) + elapsed_cu

            if drive_out_dir and (now - last_backup) >= float(backup_interval_minutes) * 60.0:
                try:
                    create_rotating_drive_backup(out_root, Path(drive_out_dir) / "backups", slot_index=backup_slot)
                    backup_slot += 1
                    last_backup = now
                except Exception as exc:
                    print(f"[wave2-train] backup warning: {exc}", flush=True)

            if cum_cu >= float(cu_cap) and ret is None:
                stop_reason = "cu_cap_reached"
                print(
                    f"[wave2-train] CU cap reached ({cum_cu:.3f} >= {cu_cap:.2f}); sending SIGTERM...",
                    flush=True,
                )
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=float(sigterm_grace_secs))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break

            if ret is not None:
                if ret != 0:
                    stop_reason = f"nonzero_exit_{ret}"
                break

    if drive_out_dir:
        try:
            create_rotating_drive_backup(out_root, Path(drive_out_dir) / "backups", slot_index=backup_slot)
            copy_file_atomic(log_path, Path(drive_out_dir) / "logs" / f"{backbone}_{mode}_train.log")
        except Exception as exc:
            print(f"[wave2-train] final backup warning: {exc}", flush=True)

    latest_ckpt, latest_step = _find_latest_checkpoint(out_root)
    summary = {
        "backbone": backbone,
        "mode": mode,
        "returncode": int(proc.returncode if proc.returncode is not None else -1),
        "stop_reason": stop_reason,
        "wall_secs": round(time.time() - t_start, 2),
        "session_cu": round((time.time() - t_start) / 3600.0 * float(cu_per_hour), 4),
        "latest_checkpoint": str(latest_ckpt) if latest_ckpt else None,
        "latest_step": int(latest_step),
        "finished_utc": _utc_now(),
    }
    write_json_atomic(out_root / "train_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint
# ---------------------------------------------------------------------------
def _cmd_install_py313_patch(args: argparse.Namespace) -> int:
    res = install_py313_patch(
        venv_python=args.venv_python,
        site_packages_dir=args.site_packages_dir,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


def _cmd_validate_data(args: argparse.Namespace) -> int:
    reports: dict[str, Any] = {}
    if args.train_jsonl:
        rows = load_jsonl(args.train_jsonl)
        reports["train"] = validate_toned_records(
            rows,
            kind="train_manifest",
            expected_style=args.tone_style,
            min_tbu_coverage=args.min_tbu_coverage,
            require_all_tbus=args.strict_all_tbus,
            use_g2p=args.use_g2p,
            g2p_backend=args.g2p_backend,
        )
    if args.prompts:
        prompts = load_prompts_file(args.prompts)
        reports["prompts"] = validate_toned_records(
            prompts,
            kind="inference_prompts",
            expected_style=args.tone_style,
            min_tbu_coverage=args.min_tbu_coverage,
            require_all_tbus=args.strict_all_tbus,
            use_g2p=args.use_g2p,
            g2p_backend=args.g2p_backend,
        )
    if not reports:
        raise SystemExit("error: provide --train-jsonl and/or --prompts")
    if args.out_json:
        write_json_atomic(args.out_json, reports)
    print(json.dumps(reports, indent=2), flush=True)
    return 0


def _cmd_check_tokenizer(args: argparse.Namespace) -> int:
    tok = load_hf_tokenizer(args.model, subfolder=args.subfolder)
    res = resolve_tone_notation_mode(tok, preferred_style=args.preferred_style)
    res["model"] = str(args.model)
    res["subfolder"] = args.subfolder
    res["backbone"] = args.backbone
    if args.out_json:
        write_json_atomic(args.out_json, res)
    print(json.dumps(res, indent=2), flush=True)
    return 0


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    excl = [x.strip() for x in str(args.exclude_ids).split(",") if x.strip()]
    res = prepare_toned_training_manifests(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        out_dir=args.out_dir,
        backbone=args.backbone,
        target_tone_style=args.tone_style,
        min_tbu_coverage=args.min_tbu_coverage,
        require_all_tbus=args.strict_all_tbus,
        excluded_ids=excl,
        val_fraction=args.val_fraction,
        seed=args.seed,
        normalize_audio_loudness=args.normalize_audio,
        target_sr=args.target_sr,
        target_rms_dbfs=args.target_rms_dbfs,
        use_g2p=args.use_g2p,
        g2p_backend=args.g2p_backend,
        sources_filter=args.sources.split(",") if args.sources else None,
        rehydrate_waxal_dir=args.rehydrate_waxal_dir,
        require_existing_audio=args.require_existing_audio,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


def _cmd_build_train_config(args: argparse.Namespace) -> int:
    if args.backbone == "omnivoice":
        cfg = build_omnivoice_train_config(
            init_from_checkpoint=args.init_model,
            mode=args.mode,
            tone_style=args.tone_style,
            steps=args.steps,
            learning_rate=args.lr,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            keep_last_n=args.keep_last_n,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            seed=args.seed,
            resume_from_checkpoint=args.resume_from,
        )
        out_p = Path(args.out)
        sanitized = sanitize_omnivoice_train_config(cfg)
        write_json_atomic(out_p, sanitized)
        meta_path = out_p.with_name(f"{out_p.name}.wave2_meta.json")
        write_json_atomic(meta_path, cfg.get("wave2_metadata", {}))
    else:
        if not args.train_manifest or not args.save_path:
            raise SystemExit("error: voxcpm2 build-train-config requires --train-manifest and --save-path")
        cfg = build_voxcpm2_train_config(
            pretrained_path=args.init_model,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            save_path=args.save_path,
            mode=args.mode,
            hf_model_id=args.hf_model_id or VOXCPM2_GHANA_REPO,
            tone_style=args.tone_style,
            max_steps=args.steps,
            learning_rate=args.lr,
            sample_rate=args.sample_rate or VOXCPM2_SR,
            lora_r=args.lora_r if args.lora_r is not None else VOXCPM2_LORA_R,
            lora_alpha=args.lora_alpha,
            lora_enable_proj=not bool(args.no_lora_proj),
            target_rms_dbfs=args.target_rms_dbfs if args.target_rms_dbfs is not None else VOXCPM2_TARGET_DBFS,
            use_g2p=args.use_g2p,
            g2p_backend=args.g2p_backend,
        )
        out_p = Path(args.out)
        if out_p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            write_text_atomic(out_p, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        else:
            write_json_atomic(out_p, cfg)
    print(json.dumps({"out": str(out_p), "backbone": args.backbone, "mode": args.mode}, indent=2), flush=True)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    # Enforce 100%-consistency preflight before launching any GPU training
    if args.train_jsonl:
        validate_toned_records(
            load_jsonl(args.train_jsonl),
            kind=f"{args.backbone}_preflight_train",
            expected_style=args.tone_style,
            use_g2p=args.use_g2p,
            g2p_backend=args.g2p_backend,
        )
    else:
        assert_no_tone_stripping_g2p(use_g2p=args.use_g2p, g2p_backend=args.g2p_backend)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py_bin = str(args.venv_python or sys.executable)

    if args.backbone == "omnivoice":
        if not args.train_config or not args.data_config:
            raise SystemExit("error: omnivoice train requires --train-config and --data-config")
        # If train_config carries wave2_metadata, write a sanitized copy for the
        # upstream trainer and pass that instead.
        raw_cfg_path = Path(args.train_config).resolve()
        raw_cfg = json.loads(raw_cfg_path.read_text(encoding="utf-8")) if raw_cfg_path.is_file() else {}
        if isinstance(raw_cfg, dict) and "wave2_metadata" in raw_cfg:
            sanitized_path = out_dir / "train_config_sanitized.json"
            sanitized = sanitize_omnivoice_train_config(raw_cfg)
            write_json_atomic(sanitized_path, sanitized)
            effective_train_config = str(sanitized_path)
        else:
            effective_train_config = str(raw_cfg_path)
        accel_bin = str(Path(py_bin).resolve().parent / "accelerate")
        if not Path(accel_bin).is_file():
            accel_cmd = [py_bin, "-m", "accelerate.commands.launch"]
        else:
            accel_cmd = [accel_bin, "launch"]
        train_cmd = [
            *accel_cmd,
            "--gpu_ids",
            "0",
            "--num_processes",
            "1",
            "-m",
            "omnivoice.cli.train",
            "--train_config",
            effective_train_config,
            "--data_config",
            str(Path(args.data_config).resolve()),
            "--output_dir",
            str(out_dir),
        ]
    else:
        if not args.train_config or not args.upstream_script:
            raise SystemExit("error: voxcpm2 train requires --train-config and --upstream-script")
        train_cmd = [
            py_bin,
            str(Path(args.upstream_script).resolve()),
            "--config_path",
            str(Path(args.train_config).resolve()),
        ]

    summary = run_supervised_training(
        backbone=args.backbone,
        mode=args.mode,
        train_cmd=train_cmd,
        output_dir=out_dir,
        drive_out_dir=args.drive_out_dir,
        cu_cap=args.cu_cap,
        cu_per_hour=args.cu_per_hour,
        prior_cu=args.prior_cu,
        backup_interval_minutes=args.backup_interval_minutes,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["returncode"] == 0 or summary["stop_reason"] == "cu_cap_reached" else 1


def _cmd_build_counterfactual_prompts(args: argparse.Namespace) -> int:
    minimal_pairs = json.loads(Path(args.minimal_pairs).read_text(encoding="utf-8"))
    diac_prompts = load_prompts_file(args.diacritized_prompts) if args.diacritized_prompts else None
    pairs = build_counterfactual_suite(
        minimal_pairs,
        diacritized_prompts=diac_prompts,
        style=args.tone_style,
        min_tbu_coverage=args.min_tbu_coverage,
    )
    payload = {
        "n_pairs": len(pairs),
        "tone_style": args.tone_style,
        "source_minimal_pairs": str(args.minimal_pairs),
        "source_diacritized_prompts": str(args.diacritized_prompts) if args.diacritized_prompts else None,
        "created_utc": _utc_now(),
        "pairs": pairs,
    }
    write_json_atomic(args.out, payload)
    print(json.dumps({"out": str(args.out), "n_pairs": len(pairs), "tone_style": args.tone_style}, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# 11. Oracle Tone Extraction for Eval-30 (Step 2.3)
# ---------------------------------------------------------------------------
def extract_oracle_tones_for_eval(
    *,
    calibration_bundle: Path | str,
    sentences: Path | str = DEFAULT_EVAL_SENTENCES,
    real_parquet: Path | str,
    out_json: Path | str,
    tone_style: str = "unicode",
    ref_wav: Path | str | None = None,
    ref_text: str | None = None,
    ref_text_file: Path | str | None = None,
    out_ref_txt: Path | str | None = None,
    aligner_backend: str = "mms",
    aligner_model: str = "MahmoudAshraf/mms-300m-1130-forced-aligner",
    afrihubert_model: str = "ajesujoba/AfriHuBERT",
    use_afrihubert_backbone: bool = False,
    wiktionary_json: Path | str | None = None,
    device: str = "cuda",
    extractor_override: Any = None,
) -> dict[str, Any]:
    """Extract oracle surface tones from the 30 real audio clips in `--real-parquet`.

    Loads `EnsembleToneExtractor.load_calibration(...)`, decodes the 30 real audio
    clips matching `id`/`row` in `--sentences`, calls `extractor.extract_utterance(...)`,
    validates 100% tone consistency, and writes `--out-json` preserving key fields.
    Optionally extracts oracle tones for a reference WAV and writes ref text atomically.
    """
    import wave2_tone_extractor as WTE

    # Load sentences
    sents_path = Path(sentences)
    sents_data = json.loads(sents_path.read_text(encoding="utf-8"))
    if not isinstance(sents_data, list):
        raise ValueError(f"Expected a list of sentence dicts in {sents_path}, got {type(sents_data).__name__}")

    # Load real audio from parquet
    import pyarrow.parquet as pq

    pq_path = Path(real_parquet)
    pf = pq.ParquetFile(str(pq_path))
    schema_cols = set(pf.schema_arrow.names)
    text_col = next((c for c in ("text", "transcription", "sentence") if c in schema_cols), None)
    audio_col = next((c for c in ("audio", "wav", "speech") if c in schema_cols), None)
    if audio_col is None:
        raise ValueError(f"No audio column found in {pq_path} (columns: {sorted(schema_cols)})")
    id_col = "id" if "id" in schema_cols else None
    row_col = "row" if "row" in schema_cols else None

    # Build lookup: id -> (audio, text) and 0-based global_row_idx -> (audio, text)
    real_by_id: dict[str, dict[str, Any]] = {}
    real_by_row: dict[int, dict[str, Any]] = {}
    global_row_idx = 0
    for rg in range(pf.num_row_groups):
        cols = [c for c in (id_col, row_col, text_col, audio_col) if c is not None]
        batch = pf.read_row_group(rg, columns=cols).to_pydict()
        audio_list = batch[audio_col]
        id_list = batch.get(id_col) if id_col else None
        row_list = batch.get(row_col) if row_col else None
        text_list = batch.get(text_col) if text_col else None
        for k in range(len(audio_list)):
            rid = str(id_list[k]) if (id_list is not None and id_list[k] is not None) else ""
            rrow = int(row_list[k]) if (row_list is not None and row_list[k] is not None) else global_row_idx
            entry = {
                "audio": audio_list[k],
                "text": str(text_list[k] or "") if text_list is not None else "",
            }
            if rid:
                real_by_id[rid] = entry
            real_by_row[rrow] = entry
            if rrow != global_row_idx:
                real_by_row.setdefault(global_row_idx, entry)
            global_row_idx += 1

    # Load extractor
    if extractor_override is not None:
        extractor = extractor_override
    else:
        wiktionary = (
            WTE.WiktionaryToneLexicon.from_json(wiktionary_json)
            if wiktionary_json and Path(wiktionary_json).is_file()
            else None
        )
        wte_aligner_backend = "fallback" if aligner_backend == "intensity" else aligner_backend
        aligner = WTE.TBUForcedAligner(
            backend=wte_aligner_backend,
            model_id=aligner_model,
            device=device,
        )
        extractor = WTE.EnsembleToneExtractor.load_calibration(
            calibration_bundle,
            aligner=aligner,
            wiktionary=wiktionary,
            use_afrihubert_backbone=use_afrihubert_backbone,
        )
        if getattr(extractor, "afrihubert", None) is not None:
            extractor.afrihubert.device = device
            extractor.afrihubert.requested_device = device
            extractor.afrihubert.model_id = afrihubert_model

    out_records: list[dict[str, Any]] = []
    for s in sents_data:
        k = int(s.get("k", 0))
        sid = str(s.get("id", ""))
        srow = int(s.get("row", -1))
        text = str(s.get("text", ""))

        # Find matching real audio
        entry = real_by_id.get(sid) if sid else None
        if entry is None and srow >= 0:
            entry = real_by_row.get(srow)
        if entry is None:
            raise FileNotFoundError(f"Real audio not found for sentence k={k} id={sid!r} row={srow}")

        audio = entry["audio"]
        if audio is None:
            raise ValueError(f"Real audio is None for sentence k={k} id={sid!r} row={srow}")
        untoned_text = str(entry.get("text") or text)

        rec = extractor.extract_utterance(
            utterance_id=sid,
            speaker_id="oracle",
            source="real_eval30",
            audio_path=str(audio) if isinstance(audio, (str, Path)) else "",
            untoned_text=untoned_text,
            split="eval",
            tone_style=tone_style,
            wav_override=audio if not isinstance(audio, (str, Path)) else None,
            sr_override=16000,
        )

        # Validate 100% tone consistency
        toned_field = f"toned_{tone_style}"
        toned_text = rec.get(toned_field, rec.get("toned_text", ""))
        validate_toned_text(toned_text, expected_style=tone_style, label=f"oracle_eval30[{k}:{sid}]")

        out_records.append({
            "k": k,
            "row": srow,
            "id": sid,
            "text": text,
            "untoned_text": rec.get("untoned_text", untoned_text),
            "toned_unicode": rec.get("toned_unicode", ""),
            "toned_ascii": rec.get("toned_ascii", ""),
            "toned_text": toned_text,
            "mean_confidence": rec.get("mean_confidence", 0.0),
            "tone_style": tone_style,
        })

    result = {
        "n_sentences": len(out_records),
        "tone_style": tone_style,
        "calibration_bundle": str(calibration_bundle),
        "real_parquet": str(real_parquet),
        "sentences_path": str(sentences),
        "created_utc": _utc_now(),
        "records": out_records,
    }
    write_json_atomic(out_json, result)

    # Optional ref WAV oracle tone extraction
    if ref_wav and (ref_text or ref_text_file) and out_ref_txt:
        ref_txt_content = ref_text
        if ref_text_file:
            ref_txt_content = Path(ref_text_file).read_text(encoding="utf-8").strip()
        if not ref_txt_content:
            raise ValueError("ref_text or ref_text_file provided but empty")
        ref_rec = extractor.extract_utterance(
            utterance_id="ref_wav",
            speaker_id="ref",
            source="ref",
            audio_path=str(ref_wav),
            untoned_text=ref_txt_content,
            split="ref",
            tone_style=tone_style,
        )
        ref_toned = ref_rec.get(f"toned_{tone_style}", ref_rec.get("toned_text", ""))
        validate_toned_text(ref_toned, expected_style=tone_style, label="ref_wav_oracle")
        write_text_atomic(out_ref_txt, ref_toned)
        result["ref_wav_toned_text"] = ref_toned

    return result


# ---------------------------------------------------------------------------
# 12. Eval-30 Synthesis (Step 2.3)
# ---------------------------------------------------------------------------
def run_eval30_synth(
    *,
    backbone: str,
    mode: str,
    ckpt_dir: Path | str,
    prompts_json: Path | str,
    out_dir: Path | str,
    base_model: Path | str | None = None,
    ref_wav: Path | str | None = None,
    ref_txt: Path | str | None = None,
    ref_text: str | None = None,
    tone_style: str = "unicode",
    device: str = "cuda",
    seed: int = 42,
    force: bool = False,
    use_g2p: bool = False,
    g2p_backend: str | None = None,
    only_ks: Sequence[int] | None = None,
    speed: float = 1.0,
    preprocess_prompt: bool = True,
    strip_downstep: bool = False,
    unicode_form: str = "preserve",
    skip_trim: bool = False,
    duration_mode: str = "auto",
    min_duration_s: float | None = None,
    auto_split_ref: bool = False,
) -> dict[str, Any]:
    """Synthesize 30 eval sentences as `{k:03d}.wav` (PCM_16, resume-safe, seed+idx).

    Converts prompts/ref to `--tone-style` if needed, enforces 100% tone consistency,
    and writes `synth_eval30_manifest.json` + `synth_telemetry.json`.
    """
    assert_no_tone_stripping_g2p(use_g2p=use_g2p, g2p_backend=g2p_backend)

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    prompts = load_prompts_file(prompts_json)
    if not prompts:
        raise ValueError(f"No prompts found in {prompts_json}")

    # Filter by only_ks if requested
    only_ks_set: set[int] | None = set(int(k) for k in only_ks) if only_ks else None

    # Resolve ref text
    ref_txt_content = ref_text
    if ref_txt:
        ref_txt_content = Path(ref_txt).read_text(encoding="utf-8").strip()
    if ref_txt_content and tone_style != "auto":
        ref_parsed = extract_surface_tones(ref_txt_content)
        if ref_parsed["detected_style"] in SUPPORTED_TONE_STYLES and ref_parsed["detected_style"] != tone_style:
            ref_txt_content = convert_tone_notation(ref_txt_content, tone_style)

    # Convert prompts to requested tone style if needed
    processed_prompts: list[dict[str, Any]] = []
    for p in prompts:
        k = int(p.get("k", 0))
        if only_ks_set is not None and k not in only_ks_set:
            continue
        text, _ = _extract_record_toned_text(p, preferred_style=tone_style if tone_style != "auto" else "auto")
        if not text:
            raise ValueError(f"Prompt k={k} missing toned text")
        parsed = extract_surface_tones(text)
        if tone_style != "auto" and parsed["detected_style"] != tone_style:
            text = convert_tone_notation(text, tone_style)
        validate_toned_text(text, expected_style=tone_style if tone_style != "auto" else "auto", label=f"eval30_prompt[{k}]")
        processed_prompts.append({"k": k, "id": str(p.get("id", "")), "text": text})

    # Optionally enforce 1-sentence cloning reference (Option A production guard)
    eff_ref_wav = ref_wav
    eff_ref_text = ref_txt_content
    ref_split_info: dict[str, Any] | None = None
    if auto_split_ref and eff_ref_wav and eff_ref_text:
        ref_target_dbfs = VOXCPM2_TARGET_DBFS if backbone == "voxcpm2" else OMNIVOICE_REF_TARGET_DBFS
        ref_split_info = ensure_single_sentence_ref(
            eff_ref_wav,
            eff_ref_text,
            out_root / "_ref_1sent",
            target_rms_dbfs=ref_target_dbfs,
        )
        eff_ref_wav = ref_split_info["ref_wav"]
        eff_ref_text = ref_split_info["ref_text"]

    # Build synthesizer with diagnostic controls
    telemetry: list[dict[str, Any]] = []
    synth_fn, cleanup = _create_backbone_synthesizer(
        backbone=backbone,
        ckpt_dir=ckpt_dir,
        mode=mode,
        base_ckpt_dir=base_model,
        ref_wav=eff_ref_wav,
        ref_text=eff_ref_text,
        device=device,
        seed=seed,
        tone_style=tone_style,
        work_dir=out_root / "refs",
        speed=speed,
        preprocess_prompt=preprocess_prompt,
        strip_downstep=strip_downstep,
        unicode_form=unicode_form,
        skip_trim=skip_trim,
        duration_mode=duration_mode,
        min_duration_s=min_duration_s,
        telemetry_out=telemetry,
    )

    manifest_rows: list[dict[str, Any]] = []
    n_synthesized = 0
    n_cached = 0
    try:
        for idx, p in enumerate(processed_prompts):
            k = p["k"]
            wav_path = wav_dir / f"{k:03d}.wav"
            if (not force) and wav_path.is_file():
                n_cached += 1
            else:
                prev_len = len(telemetry)
                w, sr = synth_fn(p["text"], seed + idx)
                sf.write(str(wav_path), np.asarray(w, dtype=np.float32), int(sr), subtype="PCM_16")
                for entry in telemetry[prev_len:]:
                    entry["k"] = k
                    entry["id"] = p["id"]
                    entry["wav"] = str(wav_path)
                n_synthesized += 1
            manifest_rows.append({
                "k": k,
                "id": p["id"],
                "text": p["text"],
                "wav": str(wav_path),
                "tone_style": tone_style,
            })
    finally:
        cleanup()

    telemetry_path = out_root / "synth_telemetry.json"
    if not force:
        existing_tel = _load_json_if_exists(telemetry_path)
        existing_entries = (existing_tel or {}).get("telemetry") or []
        if existing_entries:
            by_k: dict[int, dict[str, Any]] = {}
            no_k: list[dict[str, Any]] = []
            for e in existing_entries:
                if isinstance(e, Mapping) and e.get("k") is not None:
                    by_k[int(e["k"])] = dict(e)
                elif isinstance(e, Mapping):
                    no_k.append(dict(e))
            for e in telemetry:
                if isinstance(e, Mapping) and e.get("k") is not None:
                    by_k[int(e["k"])] = dict(e)
                elif isinstance(e, Mapping):
                    no_k.append(dict(e))
            merged_telemetry = [by_k[k_key] for k_key in sorted(by_k.keys())] + no_k
        else:
            merged_telemetry = list(telemetry)
    else:
        merged_telemetry = list(telemetry)

    if merged_telemetry:
        write_json_atomic(telemetry_path, {
            "telemetry": merged_telemetry,
            "created_utc": _utc_now(),
        })

    effective_min_duration_s: float | None = (
        (DEFAULT_SHORT_FLOOR_MIN_DURATION_S if min_duration_s is None else float(min_duration_s))
        if duration_mode == "short_floor_only"
        else (float(min_duration_s) if min_duration_s is not None else None)
    )
    manifest = {
        "backbone": backbone,
        "mode": mode,
        "ckpt_dir": str(ckpt_dir),
        "n_prompts": len(processed_prompts),
        "n_synthesized": n_synthesized,
        "n_cached": n_cached,
        "tone_style": tone_style,
        "seed": seed,
        "duration_mode": duration_mode,
        "min_duration_s": round(effective_min_duration_s, 4) if effective_min_duration_s is not None else None,
        "auto_split_ref": bool(auto_split_ref),
        "ref_was_split": bool(ref_split_info["was_split"]) if ref_split_info is not None else False,
        "rows": manifest_rows,
        "created_utc": _utc_now(),
    }
    write_json_atomic(out_root / "synth_eval30_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 13. Oracle Probe Summary (Step 2.3)
# ---------------------------------------------------------------------------
WAVE1_BASELINES: dict[str, dict[str, float]] = {
    "zs_s45000_twi968": {"tone_bacc": 0.6630, "unit_r": 0.3916, "frame_r": 0.5210, "cer_pct": 8.99},
    "sft_s200_twi968": {"tone_bacc": 0.6818, "unit_r": 0.4004, "frame_r": 0.5204, "cer_pct": 9.27},
}

EAR_TEST_MP_IDS: tuple[str, ...] = ("mp_01", "mp_02", "mp_05", "mp_06", "mp_17", "mp_21")
EAR_TEST_CLEAN_KS: tuple[int, ...] = (100, 102, 106, 172, 182, 189)


def _load_json_if_exists(path: Path | str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _first_not_none(*vals: Any) -> Any:
    """Return the first value that is not `None` (preserving `0.0`, `0`, `False`)."""
    for v in vals:
        if v is not None:
            return v
    return None


def _extract_cf_metrics(cf_report: dict[str, Any] | None) -> dict[str, Any]:
    """Extract counterfactual metrics from a CF report JSON."""
    if cf_report is None:
        return {}
    cf = cf_report.get("counterfactual") or cf_report
    return {
        "mean_signed_delta_f0_st": cf.get("mean_signed_delta_f0_st"),
        "flip_accuracy": cf.get("flip_accuracy"),
        "p_value": cf.get("p_value"),
        "counterfactual_pass": cf.get("counterfactual_pass"),
    }


def _extract_eval_v2_metrics(ev2: dict[str, Any] | None) -> dict[str, Any]:
    """Extract Eval v2 metrics from summary JSON."""
    if ev2 is None:
        return {}
    overall = ev2.get("overall") if isinstance(ev2.get("overall"), Mapping) else ev2
    return {
        "tone_bacc_2class": _first_not_none(overall.get("tone_bacc_2class_mean"), overall.get("tone_bacc_2class")),
        "unit_r": _first_not_none(overall.get("unit_r_mean"), overall.get("unit_r")),
        "frame_r": _first_not_none(overall.get("frame_r_mean"), overall.get("frame_r")),
        "locked_tone_bacc": _first_not_none(overall.get("locked_tone_bacc_mean"), overall.get("locked_tone_bacc")),
        "cer_pct": _first_not_none(overall.get("cer_pct"), ev2.get("cer_pct")),
    }


def _extract_legacy_gate_metrics(gate: dict[str, Any] | None) -> dict[str, Any]:
    """Extract legacy gate metrics from stage3_eval_gate summary."""
    if gate is None:
        return {}
    g = gate.get("gate") if isinstance(gate.get("gate"), Mapping) else gate
    cand = gate.get("candidate") if isinstance(gate.get("candidate"), Mapping) else {}
    asr_griot = gate.get("asr_griot") if isinstance(gate.get("asr_griot"), Mapping) else {}
    return {
        "tone_bacc_mean": _first_not_none(g.get("tone_bacc_mean"), cand.get("tone_bacc_mean")),
        "passed": g.get("passed"),
        "verdict": g.get("verdict"),
        "cer_pct": _first_not_none(asr_griot.get("cer_pct"), gate.get("cer_pct")),
    }


def summarize_oracle_probe(
    *,
    out_dir: Path | str,
    zs_cf_report: Path | str | None = None,
    sft_cf_report: Path | str | None = None,
    sft_mid_cf_report: Path | str | None = None,
    oracle_eval_v2: Path | str | None = None,
    oracle_legacy_gate: Path | str | None = None,
    byt5_eval_v2: Path | str | None = None,
    byt5_legacy_gate: Path | str | None = None,
    sft_cf_wav_dir: Path | str | None = None,
    oracle_wav_dir: Path | str | None = None,
    ear_test_out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Summarize the Step 2.3 Capped Oracle-Tone Probe results.

    Reads available JSONs, compares against Wave 1 baselines, sets a verdict,
    and writes `oracle_probe_summary.{json,md}`.
    """
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    zs_cf = _load_json_if_exists(zs_cf_report)
    sft_cf = _load_json_if_exists(sft_cf_report)
    sft_mid_cf = _load_json_if_exists(sft_mid_cf_report)
    ora_ev2 = _load_json_if_exists(oracle_eval_v2)
    ora_gate = _load_json_if_exists(oracle_legacy_gate)
    byt5_ev2 = _load_json_if_exists(byt5_eval_v2)
    byt5_gate = _load_json_if_exists(byt5_legacy_gate)

    zs_cf_m = _extract_cf_metrics(zs_cf)
    sft_cf_m = _extract_cf_metrics(sft_cf)
    sft_mid_cf_m = _extract_cf_metrics(sft_mid_cf)
    ora_ev2_m = _extract_eval_v2_metrics(ora_ev2)
    byt5_ev2_m = _extract_eval_v2_metrics(byt5_ev2)
    ora_gate_m = _extract_legacy_gate_metrics(ora_gate)
    byt5_gate_m = _extract_legacy_gate_metrics(byt5_gate)

    # Resolve Griot CER from Eval v2 or legacy gate (stage3_eval_gate.asr_griot.cer_pct)
    ora_cer = _first_not_none(ora_ev2_m.get("cer_pct"), ora_gate_m.get("cer_pct"))
    byt5_cer = _first_not_none(byt5_ev2_m.get("cer_pct"), byt5_gate_m.get("cer_pct"))
    if ora_ev2_m or ora_cer is not None:
        ora_ev2_m["cer_pct"] = ora_cer
    if byt5_ev2_m or byt5_cer is not None:
        byt5_ev2_m["cer_pct"] = byt5_cer

    # Determine verdict
    sft_d0 = sft_cf_m.get("mean_signed_delta_f0_st")
    sft_flip = sft_cf_m.get("flip_accuracy")
    sft_p = sft_cf_m.get("p_value")
    ora_bacc = ora_ev2_m.get("tone_bacc_2class")
    ora_unit_r = ora_ev2_m.get("unit_r")

    sft_cf_pass = (
        sft_d0 is not None and float(sft_d0) >= 1.5
        and sft_flip is not None and float(sft_flip) >= 0.75
        and sft_p is not None and float(sft_p) < 0.05
    )
    oracle_ev2_pass = (
        ora_bacc is not None and float(ora_bacc) >= 0.72
        and ora_unit_r is not None and float(ora_unit_r) >= 0.45
        and ora_cer is not None and float(ora_cer) <= 15.0
    )

    sft_partial = (
        sft_d0 is not None and float(sft_d0) >= 0.75
        and sft_flip is not None and float(sft_flip) >= 0.60
    )

    if sft_cf_pass or oracle_ev2_pass:
        verdict = "OBEYS_TONES_GO_FIX_DIACRITIZER"
    elif sft_partial:
        verdict = "PARTIAL_SIGNAL"
    else:
        verdict = "IGNORES_TONES_PIVOT"

    summary = {
        "verdict": verdict,
        "wave1_baselines": WAVE1_BASELINES,
        "zero_shot_counterfactual": zs_cf_m,
        "sft_counterfactual": sft_cf_m,
        "sft_mid_counterfactual": sft_mid_cf_m,
        "oracle_eval_v2": ora_ev2_m,
        "oracle_legacy_gate": ora_gate_m,
        "byt5_eval_v2": byt5_ev2_m,
        "byt5_legacy_gate": byt5_gate_m,
        "sft_cf_pass": sft_cf_pass,
        "oracle_ev2_pass": oracle_ev2_pass,
        "sft_partial_signal": sft_partial,
        "created_utc": _utc_now(),
    }

    # Ear test file collection
    if ear_test_out_dir:
        ear_dir = Path(ear_test_out_dir).resolve()
        ear_dir.mkdir(parents=True, exist_ok=True)
        ear_manifest: list[dict[str, Any]] = []

        # Copy counterfactual wavs for specified mp IDs
        if sft_cf_wav_dir:
            cf_dir = Path(sft_cf_wav_dir)
            for mp_id in EAR_TEST_MP_IDS:
                for suffix in ("_orig", "_cf"):
                    fname = f"{mp_id}{suffix}.wav"
                    src = cf_dir / fname
                    if not src.is_file():
                        src = cf_dir / "wavs" / fname
                    if not src.is_file():
                        src = cf_dir / "counterfactual_wavs" / fname
                    if src.is_file():
                        dst = ear_dir / fname
                        copy_file_atomic(src, dst)
                        ear_manifest.append({"id": mp_id, "type": suffix.strip("_"), "wav": str(dst)})

        # Copy clean_ear_6 oracle wavs
        if oracle_wav_dir:
            ora_dir = Path(oracle_wav_dir)
            for k in EAR_TEST_CLEAN_KS:
                fname = f"{k:03d}.wav"
                src = ora_dir / fname
                if not src.is_file():
                    src = ora_dir / "wavs" / fname
                if src.is_file():
                    dst = ear_dir / f"oracle_{fname}"
                    copy_file_atomic(src, dst)
                    ear_manifest.append({"k": k, "type": "clean_ear", "wav": str(dst)})

        write_json_atomic(ear_dir / "ear_test_manifest.json", {"files": ear_manifest, "created_utc": _utc_now()})
        summary["ear_test_out_dir"] = str(ear_dir)

    write_json_atomic(out_root / "oracle_probe_summary.json", summary)

    # Write markdown
    md_lines = [
        f"# Step 2.3 Capped Oracle-Tone Probe Summary",
        "",
        f"**Verdict: {verdict}**",
        "",
        "## Wave 1 Baselines",
        "",
        "| Model | tone_bacc | unit_r | frame_r | CER |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in WAVE1_BASELINES.items():
        md_lines.append(f"| {name} | {m['tone_bacc']:.4f} | {m['unit_r']:.4f} | {m['frame_r']:.4f} | {m['cer_pct']:.2f}% |")
    md_lines.extend(["", "## Counterfactual Tone-Swap Results", "", "| Condition | ΔF0 (st) | Flip Acc | p-value | Pass |", "|---|---:|---:|---:|:---:|"])
    for label, m in (("Zero-shot", zs_cf_m), ("SFT", sft_cf_m), ("SFT-mid", sft_mid_cf_m)):
        d = m.get("mean_signed_delta_f0_st")
        f = m.get("flip_accuracy")
        p = m.get("p_value")
        md_lines.append(f"| {label} | {d if d is not None else '—'} | {f if f is not None else '—'} | {p if p is not None else '—'} | {'✅' if m.get('counterfactual_pass') else '❌'} |")
    md_lines.extend(["", "## Eval v2 Results", "", "| Source | 2cl_bacc | unit_r | CER |", "|---|---:|---:|---:|"])
    for label, m in (("Oracle", ora_ev2_m), ("ByT5", byt5_ev2_m)):
        b = m.get("tone_bacc_2class")
        u = m.get("unit_r")
        c = m.get("cer_pct")
        md_lines.append(f"| {label} | {b if b is not None else '—'} | {u if u is not None else '—'} | {c if c is not None else '—'} |")
    md_lines.append("")
    write_text_atomic(out_root / "oracle_probe_summary.md", "\n".join(md_lines))

    return summary


# ---------------------------------------------------------------------------
# 14. Ref Splitting, Backup Checkpoint Extraction & CER Diagnostic Aggregation
# ---------------------------------------------------------------------------
def split_ref_first_sentence(
    ref_wav: Path | str,
    ref_text: str,
    out_wav: Path | str,
    out_txt: Path | str,
    *,
    target_rms_dbfs: float = -20.0,
) -> dict[str, Any]:
    """Split multi-sentence ref text at first `.`/`!`/`?`, find lowest-energy RMS trough
    near the expected fraction, cut with 40ms tail pad, loudness-match, write atomically."""
    # Find first sentence boundary (including repeated punctuation/closing quotes)
    m = re.search(r"[.!?]+[\"'”’\)\]]*", ref_text)
    if not m:
        raise ValueError("No sentence boundary (.!?) found in ref_text")
    sent1 = ref_text[: m.end()].strip()
    sent_rest = ref_text[m.end():].strip()
    full_text = ref_text.strip()
    if not sent_rest or not re.search(r"\w", sent_rest):
        # Single sentence — just loudness-match and write as-is
        info = write_loudness_matched_wav(ref_wav, out_wav, target_rms_dbfs=target_rms_dbfs)
        write_text_atomic(out_txt, full_text)
        return {
            "sent1": full_text,
            "sent_rest": "",
            "expected_frac": 1.0,
            "cut_sample": None,
            "out_wav": str(out_wav),
            "out_txt": str(out_txt),
            **info,
        }

    expected_frac = len(sent1) / len(full_text)

    # Read audio
    data, sr = sf.read(str(ref_wav), dtype="float32")
    y = np.asarray(data, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    n = len(y)
    if n == 0:
        raise ValueError("Empty audio in ref_wav")

    # Compute frame RMS (25ms frames, 10ms hop)
    frame_len = max(1, int(round(sr * 0.025)))
    hop = max(1, int(round(sr * 0.010)))
    n_frames = max(1, 1 + (n - frame_len) // hop)
    rms_frames = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = y[i * hop: i * hop + frame_len]
        rms_frames[i] = float(np.sqrt(np.mean(seg * seg)))

    # Search window: [expected_frac - 0.18, expected_frac + 0.18]
    lo_frac = max(0.0, expected_frac - 0.18)
    hi_frac = min(1.0, expected_frac + 0.18)
    lo_frame = int(lo_frac * n_frames)
    hi_frame = max(lo_frame + 1, int(hi_frac * n_frames))

    # Find lowest-energy RMS trough in the window
    window_rms = rms_frames[lo_frame:hi_frame]
    trough_frame = lo_frame + int(np.argmin(window_rms))
    cut_sample = min(n, (trough_frame * hop) + int(0.040 * sr))  # 40ms tail pad

    sent1_audio = y[:cut_sample].copy()

    # Loudness-match
    matched, lm_info = match_loudness_dbfs(sent1_audio, sr, target_rms_dbfs=target_rms_dbfs)

    # Write atomically
    out_wav_p = Path(out_wav)
    out_wav_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav_p.with_name(f"{out_wav_p.stem}.tmp.{os.getpid()}{out_wav_p.suffix}")
    sf.write(str(tmp_wav), matched, int(sr), subtype="PCM_16")
    os.replace(tmp_wav, out_wav_p)
    write_text_atomic(out_txt, sent1)

    return {
        "sent1": sent1,
        "sent_rest": sent_rest,
        "expected_frac": round(expected_frac, 4),
        "cut_sample": int(cut_sample),
        "out_wav": str(out_wav_p),
        "out_txt": str(out_txt),
        "sr": int(sr),
        "duration_s": round(len(matched) / float(sr), 4),
        **lm_info,
    }


def ensure_single_sentence_ref(
    ref_wav: Path | str,
    ref_text: str,
    out_dir: Path | str,
    *,
    target_rms_dbfs: float = OMNIVOICE_REF_TARGET_DBFS,
) -> dict[str, Any]:
    """Split a multi-sentence cloning ref at the first `.`/`!`/`?` into `out_dir/ref_1sent.{wav,txt}`.

    Single-sentence refs or texts without sentence-ending punctuation pass through without error.
    """
    cleaned = ref_text.strip()
    m = re.search(r"[.!?]+[\"'”’\)\]]*", cleaned)
    if m is not None and re.search(r"\w", cleaned[m.end():]):
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        out_wav = out_p / "ref_1sent.wav"
        out_txt = out_p / "ref_1sent.txt"
        res = split_ref_first_sentence(
            ref_wav=ref_wav,
            ref_text=cleaned,
            out_wav=out_wav,
            out_txt=out_txt,
            target_rms_dbfs=target_rms_dbfs,
        )
        return {
            "ref_wav": str(out_wav),
            "ref_text": res["sent1"],
            "was_split": True,
            "split_info": res,
        }
    return {
        "ref_wav": str(ref_wav),
        "ref_text": cleaned,
        "was_split": False,
        "split_info": None,
    }


def resolve_production_inference_args(
    args: argparse.Namespace | None = None,
    *,
    production_defaults: bool | None = None,
    duration_mode: str | None = None,
    min_duration_s: float | None = None,
    auto_split_ref: bool | None = None,
) -> dict[str, Any]:
    """Resolve effective inference guard settings with explicit CLI flags taking precedence."""
    use_prod = (
        bool(production_defaults)
        if production_defaults is not None
        else bool(getattr(args, "production_defaults", False))
    )
    raw_duration_mode = (
        duration_mode
        if duration_mode is not None
        else getattr(args, "duration_mode", None)
    )
    raw_min_duration_s = (
        min_duration_s
        if min_duration_s is not None
        else getattr(args, "min_duration_s", None)
    )
    raw_auto_split_ref: bool | None = (
        auto_split_ref
        if auto_split_ref is not None
        else getattr(args, "auto_split_ref", None)
    )

    if use_prod:
        eff_duration_mode = (
            raw_duration_mode
            if raw_duration_mode is not None
            else str(PRODUCTION_INFERENCE_DEFAULTS["duration_mode"])
        )
        if raw_min_duration_s is not None:
            eff_min_duration_s: float | None = float(raw_min_duration_s)
        elif eff_duration_mode != "auto":
            eff_min_duration_s = float(PRODUCTION_INFERENCE_DEFAULTS["min_duration_s"])
        else:
            eff_min_duration_s = None
        eff_auto_split_ref = (
            bool(raw_auto_split_ref)
            if raw_auto_split_ref is not None
            else bool(PRODUCTION_INFERENCE_DEFAULTS["auto_split_ref"])
        )
    else:
        eff_duration_mode = raw_duration_mode if raw_duration_mode is not None else "auto"
        eff_min_duration_s = float(raw_min_duration_s) if raw_min_duration_s is not None else None
        eff_auto_split_ref = bool(raw_auto_split_ref) if raw_auto_split_ref is not None else False

    if eff_duration_mode not in SUPPORTED_DURATION_MODES:
        raise ValueError(
            f"Unsupported duration_mode: {eff_duration_mode!r}; expected one of {SUPPORTED_DURATION_MODES}"
        )

    return {
        "duration_mode": eff_duration_mode,
        "min_duration_s": eff_min_duration_s,
        "auto_split_ref": eff_auto_split_ref,
        "production_defaults": use_prod,
    }


def extract_checkpoint_weights_from_tar(
    tar_path: Path | str,
    out_dir: Path | str,
    *,
    checkpoint_name: str = "non_latest",
) -> dict[str, Any]:
    """Validate tar members, select checkpoint, extract weights/configs only (atomically)."""
    tar_p = Path(tar_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    with tarfile.open(str(tar_p), "r") as tar:
        members = tar.getmembers()

        # Validate: no absolute paths, no `..`, no symlinks/non-file/dir
        for mem in members:
            if mem.name.startswith("/") or mem.name.startswith(os.sep):
                raise ValueError(f"Unsafe absolute path in tar: {mem.name}")
            parts = Path(mem.name).parts
            if ".." in parts:
                raise ValueError(f"Unsafe `..` in tar member path: {mem.name}")
            if mem.issym() or mem.islnk():
                raise ValueError(f"Symlink in tar: {mem.name}")
            if not (mem.isfile() or mem.isdir()):
                raise ValueError(f"Non-file/dir member in tar: {mem.name}")

        def _norm_tar_name(name: str) -> str:
            s = name.replace("\\", "/")
            while s.startswith("./"):
                s = s[2:]
            return s.rstrip("/")

        # List all checkpoint-*/step-* dirs from both dir members and parent prefixes of file members
        ckpt_dir_set: set[str] = set()
        for mem in members:
            clean_name = _norm_tar_name(mem.name)
            if not clean_name:
                continue
            parts = Path(clean_name).parts
            dir_parts = parts if mem.isdir() else parts[:-1]
            for idx, part in enumerate(dir_parts):
                if part.startswith("checkpoint-") or part.startswith("step-"):
                    ckpt_dir_set.add("/".join(dir_parts[: idx + 1]))

        def _ckpt_step_key(d: str) -> tuple[int, str]:
            m = re.search(r"(\d+)", Path(d).name)
            return (int(m.group(1)) if m else 0, Path(d).name)

        ckpt_dirs_sorted = sorted(ckpt_dir_set, key=_ckpt_step_key)

        if not ckpt_dirs_sorted:
            raise ValueError("No checkpoint-*/step-* directories found in tar")

        # Select checkpoint
        if checkpoint_name == "non_latest":
            if len(ckpt_dirs_sorted) < 2:
                selected = ckpt_dirs_sorted[0]
            else:
                selected = ckpt_dirs_sorted[-2]  # second-newest
        else:
            # Find exact match by dir name
            matches = [d for d in ckpt_dirs_sorted if Path(d).name == checkpoint_name]
            if not matches:
                raise ValueError(f"Checkpoint {checkpoint_name!r} not found in tar; available: {[Path(d).name for d in ckpt_dirs_sorted]}")
            selected = matches[0]

        # Extract weights/configs only (skip optimizer*, scheduler*, random_states*, *.tmp*)
        skip_patterns = ("optimizer", "scheduler", "random_states", ".tmp")
        extracted: list[str] = []
        extract_root = out_p / Path(selected).name
        extract_root.mkdir(parents=True, exist_ok=True)

        for mem in members:
            # Only extract members under the selected checkpoint dir
            mem_norm = _norm_tar_name(mem.name)
            if not (mem_norm == selected or mem_norm.startswith(selected + "/")):
                continue
            rel = mem_norm[len(selected):].lstrip("/")
            if not rel:
                continue
            # Skip optimizer/scheduler/random_states/*.tmp*
            if any(rel.startswith(sp) or ("/" + sp) in rel for sp in skip_patterns):
                continue
            if rel.endswith(".tmp") or ".tmp." in rel:
                continue

            target = extract_root / rel
            if mem.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif mem.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
                try:
                    with tar.extractfile(mem) as src:
                        if src is not None:
                            with open(tmp, "wb") as dst_f:
                                shutil.copyfileobj(src, dst_f, length=16 * 1024 * 1024)
                            os.replace(tmp, target)
                except Exception:
                    if tmp.exists():
                        tmp.unlink()
                    raise
                extracted.append(rel)

        return {
            "tar_path": str(tar_p),
            "out_dir": str(extract_root),
            "all_checkpoints": [Path(d).name for d in ckpt_dirs_sorted],
            "selected_checkpoint": Path(selected).name,
            "n_extracted_files": len(extracted),
            "extracted_files": sorted(extracted),
        }


def compute_opening_drop_metrics(
    ref_text: str,
    hyp_text: str,
    *,
    prefix_words: int = 5,
) -> dict[str, Any]:
    """Compute opening word recall and opening-dropped flag from ref vs hyp text."""
    def _normalize(text: str) -> list[str]:
        # Strip tone marks, punctuation, lowercase
        stripped = strip_surface_tones(text)
        stripped = re.sub(r"[^\w\s]", " ", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip().lower()
        return [w for w in stripped.split() if w]

    ref_words = _normalize(ref_text)
    hyp_words = _normalize(hyp_text)

    if not ref_words or not hyp_words:
        return {
            "opening_word_recall": 0.0,
            "opening_dropped": True,
            "len_ratio": 0.0,
            "ref_word_count": len(ref_words),
            "hyp_word_count": len(hyp_words),
        }

    ref_prefix = ref_words[:prefix_words]
    hyp_window = hyp_words[: prefix_words + 3]

    if not ref_prefix:
        opening_recall = 1.0
    else:
        found = sum(1 for w in ref_prefix if w in hyp_window)
        opening_recall = found / len(ref_prefix)

    opening_dropped = opening_recall <= 0.2 and len(ref_words) >= 6
    len_ratio = len(hyp_words) / len(ref_words) if ref_words else 0.0

    return {
        "opening_word_recall": round(opening_recall, 4),
        "opening_dropped": bool(opening_dropped),
        "len_ratio": round(len_ratio, 4),
        "ref_word_count": len(ref_words),
        "hyp_word_count": len(hyp_words),
    }


def _read_csv_mean_cer(csv_path: Path) -> tuple[float | None, int]:
    """Read asr_griot_per_clip.csv, return (mean CER, n_clips)."""
    if not csv_path.is_file():
        return None, 0
    cer_vals: list[float] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cer = _first_not_none(
                row.get("cer_pct") if row.get("cer_pct") not in (None, "") else None,
                row.get("cer") if row.get("cer") not in (None, "") else None,
                row.get("CER") if row.get("CER") not in (None, "") else None,
            )
            if cer is not None:
                try:
                    _val = float(cer)
                    if math.isfinite(_val):
                        cer_vals.append(_val)
                except (ValueError, TypeError):
                    pass
    if not cer_vals:
        return None, 0
    return float(np.mean(cer_vals)), len(cer_vals)


def _find_first_file(dirs: Sequence[Path | None], filename: str) -> Path | None:
    """Return the first existing `d / filename` across candidate directories."""
    seen: set[Path] = set()
    for d in dirs:
        if d is None:
            continue
        p = Path(d) / filename
        try:
            key = p.resolve()
        except OSError:
            key = p
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            return p
    return None


def summarize_cer_diagnostic(
    arms: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path | str,
) -> dict[str, Any]:
    """Aggregate per-arm CER diagnostic outputs and rank arms.

    Each arm dict should have: `name`, `out_dir` (path to arm output dir), and optional
    explicit overrides `eval30_dir`, `cf_dir`, `eval_v2_dir`, `asr_dir`.
    Auto-discovers `asr_griot_summary.json`, `asr_griot_per_clip.csv`,
    `kill_gate_23_report.json`, `synth_telemetry.json`, and optional `eval_v2_summary.json`.
    Writes `cer_diag_summary.{json,md}` atomically.
    """
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    arm_summaries: list[dict[str, Any]] = []
    for arm in arms:
        arm_name = str(arm.get("name", "unknown"))
        arm_dir = Path(arm.get("out_dir", "."))
        eval30_dir = Path(arm["eval30_dir"]) if arm.get("eval30_dir") else None
        cf_dir = Path(arm["cf_dir"]) if arm.get("cf_dir") else None
        eval_v2_dir = Path(arm["eval_v2_dir"]) if arm.get("eval_v2_dir") else None
        asr_dir = Path(arm["asr_dir"]) if arm.get("asr_dir") else None

        asr_candidates: list[Path | None] = [
            asr_dir,
            eval30_dir,
            (eval30_dir / "legacy_gate") if eval30_dir else None,
            (eval30_dir / "asr") if eval30_dir else None,
            arm_dir,
            arm_dir / "legacy_gate",
            arm_dir / "eval30",
            arm_dir / "eval30" / "legacy_gate",
            arm_dir / "asr",
        ]
        cf_candidates: list[Path | None] = [
            cf_dir,
            arm_dir,
            arm_dir / "cf",
        ]
        ev2_candidates: list[Path | None] = [
            eval_v2_dir,
            (eval30_dir / "eval_v2") if eval30_dir else None,
            eval30_dir,
            arm_dir,
            arm_dir / "eval_v2",
            arm_dir / "eval30" / "eval_v2",
        ]
        tel_candidates: list[Path | None] = [
            arm_dir,
            arm_dir / "eval30",
            arm_dir / "cf",
            eval30_dir,
            cf_dir,
        ]

        # Prefer corpus-level cer_pct & n_scored from asr_griot_summary.json, falling back to CSV mean
        asr_summary_path = _find_first_file(asr_candidates, "asr_griot_summary.json")
        cer_csv = _find_first_file(asr_candidates, "asr_griot_per_clip.csv")
        asr_summary = _load_json_if_exists(asr_summary_path)
        csv_mean_cer, csv_n_clips = _read_csv_mean_cer(cer_csv) if cer_csv is not None else (None, 0)

        summary_cer: float | None = None
        summary_n_scored: int | None = None
        if isinstance(asr_summary, Mapping):
            _sc = asr_summary.get("cer_pct")
            if _sc is not None:
                try:
                    summary_cer = float(_sc)
                except (ValueError, TypeError):
                    summary_cer = None
            _sn = asr_summary.get("n_scored")
            if _sn is not None:
                try:
                    summary_n_scored = int(_sn)
                except (ValueError, TypeError):
                    summary_n_scored = None

        mean_cer = _first_not_none(summary_cer, csv_mean_cer)
        n_clips = int(_first_not_none(summary_n_scored, csv_n_clips if csv_n_clips > 0 else None, 0))

        # Kill-gate report
        kg_path = _find_first_file(cf_candidates, "kill_gate_23_report.json")
        kg_report = _load_json_if_exists(kg_path)
        cf = (kg_report or {}).get("counterfactual") or {}
        n_valid = _first_not_none(cf.get("n_pairs_valid"), cf.get("n_valid"))
        n_total = _first_not_none(cf.get("n_pairs_total"), cf.get("n_total"))
        mean_signed_delta_f0_st = cf.get("mean_signed_delta_f0_st")
        flip_accuracy = cf.get("flip_accuracy")
        p_value = cf.get("p_value")
        mean_abs_carrier_delta_f0_st = cf.get("mean_abs_carrier_delta_st")
        valid_rate = (n_valid / n_total) if (n_valid is not None and n_total) else None

        # Synth telemetry (collected across unique synth_telemetry.json files in candidate dirs)
        tel_entries: list[dict[str, Any]] = []
        seen_tel: set[Path] = set()
        for td in tel_candidates:
            if td is None:
                continue
            tp = td / "synth_telemetry.json"
            if not tp.is_file():
                continue
            try:
                tkey = tp.resolve()
            except OSError:
                tkey = tp
            if tkey in seen_tel:
                continue
            seen_tel.add(tkey)
            tel_doc = _load_json_if_exists(tp)
            entries = (tel_doc or {}).get("telemetry") or []
            if isinstance(entries, list):
                tel_entries.extend(e for e in entries if isinstance(e, Mapping))

        raw_durs = [e.get("raw_duration_s") for e in tel_entries if e.get("raw_duration_s") is not None]
        trim_durs = [e.get("trimmed_duration_s") for e in tel_entries if e.get("trimmed_duration_s") is not None]
        mean_raw_dur = float(np.mean(raw_durs)) if raw_durs else None
        mean_trim_dur = float(np.mean(trim_durs)) if trim_durs else None
        n_short_under_1s = sum(1 for d in trim_durs if d is not None and d < 1.0)

        # Opening drop metrics & eval30 audio duration from CSV (do NOT skip empty hyp_t!)
        n_opening_dropped = 0
        mean_len_ratio_vals: list[float] = []
        audio_secs_vals: list[float] = []
        if cer_csv is not None and cer_csv.is_file():
            with open(cer_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if (row.get("error") or "").strip() == "missing_wav":
                        continue
                    ref_t = row.get("ref_n") or row.get("ref") or row.get("ref_text") or row.get("reference_text")
                    hyp_t = row.get("hyp_n") or row.get("hyp") or row.get("hyp_text") or row.get("hypothesis_text") or ""
                    if ref_t and ref_t.strip():
                        odm = compute_opening_drop_metrics(ref_t, hyp_t)
                        if odm["opening_dropped"]:
                            n_opening_dropped += 1
                        if odm["len_ratio"] is not None:
                            mean_len_ratio_vals.append(odm["len_ratio"])
                    asec = row.get("audio_secs")
                    if asec not in (None, ""):
                        try:
                            audio_secs_vals.append(float(asec))
                        except (ValueError, TypeError):
                            pass

        mean_len_ratio = float(np.mean(mean_len_ratio_vals)) if mean_len_ratio_vals else None
        mean_eval30_audio_secs = float(np.mean(audio_secs_vals)) if audio_secs_vals else None

        # Eval v2 summary
        ev2_path = _find_first_file(ev2_candidates, "eval_v2_summary.json")
        ev2 = _load_json_if_exists(ev2_path)
        ev2_m = _extract_eval_v2_metrics(ev2) if ev2 else {}

        is_zero_shot = bool(arm.get("zero_shot", False))

        arm_summary = {
            "name": arm_name,
            "zero_shot": is_zero_shot,
            "mean_cer": mean_cer,
            "n_clips": n_clips,
            "n_opening_dropped": n_opening_dropped,
            "mean_len_ratio": mean_len_ratio,
            "mean_eval30_audio_secs": mean_eval30_audio_secs,
            "n_cf_valid": n_valid,
            "n_cf_total": n_total,
            "cf_valid_rate": valid_rate,
            "mean_signed_delta_f0_st": mean_signed_delta_f0_st,
            "flip_accuracy": flip_accuracy,
            "p_value": p_value,
            "mean_abs_carrier_delta_f0_st": mean_abs_carrier_delta_f0_st,
            "mean_raw_duration_s": mean_raw_dur,
            "mean_trimmed_duration_s": mean_trim_dur,
            "n_short_under_1s": n_short_under_1s,
            "tone_bacc_2class": ev2_m.get("tone_bacc_2class"),
            "unit_r": ev2_m.get("unit_r"),
        }
        arm_summaries.append(arm_summary)

    # Rank arms: prefer tone-preserving (valid_rate >= 0.75 & delta_f0 >= 1.5),
    # then lowest CER, fewest opening drops, highest CF valid rate
    def _sort_key(a: dict[str, Any]) -> tuple:
        vr = a.get("cf_valid_rate") or 0.0
        d0 = a.get("mean_signed_delta_f0_st") or 0.0
        tone_preserving = 1 if (vr >= 0.75 and d0 >= 1.5) else 0
        cer = a.get("mean_cer") if a.get("mean_cer") is not None else 999.0
        n_drop = a.get("n_opening_dropped") or 0
        # Sort: tone_preserving desc, cer asc, n_drop asc, valid_rate desc
        return (-tone_preserving, cer, n_drop, -(vr or 0.0))

    ranked = sorted(arm_summaries, key=_sort_key)

    # Top 2 non-zero-shot arms
    top_arms = [a["name"] for a in ranked if not a["zero_shot"]][:2]

    summary = {
        "arms": arm_summaries,
        "ranked_arm_names": [a["name"] for a in ranked],
        "top_arms": top_arms,
        "created_utc": _utc_now(),
    }

    write_json_atomic(out_root / "cer_diag_summary.json", summary)

    # Write markdown
    md_lines = [
        "# CER & Truncation Diagnostic Summary",
        "",
        "| Arm | ZS | Mean CER | N Clips | Opening Drops | Mean Len Ratio | CF Valid Rate | ΔF0 (st) | Flip Acc | p-value | Raw Dur (s) | Trim Dur (s) | N<1s | tone_bacc | unit_r |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arm_summaries:
        def _f(v: Any, fmt: str = ".2f") -> str:
            if v is None:
                return "—"
            try:
                return f"{float(v):{fmt}}"
            except (TypeError, ValueError):
                return str(v)
        md_lines.append(
            f"| {a['name']} | {'ZS' if a['zero_shot'] else ''} | "
            f"{_f(a['mean_cer'], '.2f')} | {a['n_clips']} | "
            f"{a['n_opening_dropped']} | {_f(a['mean_len_ratio'], '.3f')} | "
            f"{_f(a['cf_valid_rate'], '.3f')} | {_f(a['mean_signed_delta_f0_st'], '.2f')} | "
            f"{_f(a['flip_accuracy'], '.3f')} | {_f(a['p_value'], '.4g')} | "
            f"{_f(a['mean_raw_duration_s'], '.3f')} | {_f(a['mean_trimmed_duration_s'], '.3f')} | "
            f"{a['n_short_under_1s']} | {_f(a['tone_bacc_2class'], '.4f')} | {_f(a['unit_r'], '.4f')} |"
        )
    md_lines.extend(["", f"**Top arms:** {', '.join(top_arms) if top_arms else '—'}", ""])
    write_text_atomic(out_root / "cer_diag_summary.md", "\n".join(md_lines))

    return summary


# ---------------------------------------------------------------------------
# 15. Step 2.3 v2 Exposure-Bias TTS Retrain Helpers (Token Shard Rewrite & Summary)
# ---------------------------------------------------------------------------
EXPOSURE_V2_EAR_CHECK_KS: tuple[int, ...] = (182, 124, 11, 106, 100, 172)

EXPOSURE_V2_LOCKED_BASELINES: dict[str, dict[str, Any]] = {
    "wave1_sft_untoned": {
        "label": "Wave 1 SFT (untoned)",
        "tone_bacc_2class": 0.6818,
        "unit_r": 0.4004,
        "cer_pct": 9.27,
        "opening_drops": None,
        "opening_drops_total": None,
        "tier4_on_means_pass": None,
        "tier4_total_checks": None,
    },
    "probe_oracle_a4": {
        "label": "Step 2.3 Probe Oracle A4",
        "tone_bacc_2class": 0.7245,
        "unit_r": 0.5120,
        "cer_pct": 11.41,
        "opening_drops": 1,
        "opening_drops_total": 30,
        "tier4_on_means_pass": 6,
        "tier4_total_checks": 6,
    },
    "pre_retrain_v3_2cl": {
        "label": "Pre-Retrain ckpt-1000 (v3 2-class)",
        "tone_bacc_2class": 0.6807,
        "tone_bacc_2class_excl_k106": 0.6958,
        "unit_r": 0.3955,
        "unit_r_excl_k106": 0.4162,
        "cer_pct": 11.14,
        "opening_drops": 1,
        "opening_drops_total": 30,
        "tier4_on_means_pass": 6,
        "tier4_total_checks": 6,
    },
}

SWEETSPOT_V2_LOCKED_BASELINES: dict[str, dict[str, Any]] = {
    **{k: dict(v) for k, v in EXPOSURE_V2_LOCKED_BASELINES.items()},
    "step23_v2_arm_a_mix50": {
        "label": "Step 2.3 v2 Arm A (mix50 from 45k)",
        "tone_bacc_2class": 0.6852,
        "tone_bacc_2class_excl_k106": 0.6866,
        "unit_r": 0.4633,
        "unit_r_excl_k106": 0.4482,
        "cer_pct": 10.50,
        "opening_drops": 1,
        "opening_drops_total": 30,
        "tier4_on_means_pass": 5,
        "tier4_total_checks": 6,
    },
    "step23_v2_arm_b_v3_adapt": {
        "label": "Step 2.3 v2 Arm B (v3 adapt from ckpt-1000)",
        "tone_bacc_2class": 0.7112,
        "tone_bacc_2class_excl_k106": 0.7096,
        "unit_r": 0.4959,
        "unit_r_excl_k106": 0.4889,
        "cer_pct": 13.10,
        "opening_drops": 2,
        "opening_drops_total": 30,
        "tier4_on_means_pass": 6,
        "tier4_total_checks": 6,
    },
}

EXPOSURE_V2_GATE_DEFAULTS: dict[str, Any] = {
    "min_tone_bacc_2class": 0.700,
    "stretch_tone_bacc_2class": 0.720,
    "min_unit_r": 0.450,
    "max_cer_pct": 12.5,
    "max_opening_drops": 2,
    "min_tier4_on_means_pass": 4,
    "min_tier4_hnr_db": 13.0,
    "max_tier4_pitch_glitch_rate": 0.004,
    "min_cf_flip_accuracy": 0.75,
    "max_cf_p_value": 0.05,
    "min_cf_signed_delta_f0_st": 1.5,
}

_V3_PRED_TONED_KEYS: tuple[str, ...] = (
    "toned_text",
    "toned_unicode",
    "toned_ascii",
    "text",
)


def _assert_zero_downstep(
    text: str,
    parsed: Mapping[str, Any],
    *,
    label: str,
) -> None:
    """Fail fast if any downstep marker (`ꜜ`, `:!H`, or parsed `!H` TBU) appears in 2-class text."""
    if (
        DOWNSTEP_SIGN in text
        or ":!H" in text
        or any(t == "!H" for t in (parsed.get("tbu_tones") or ()))
    ):
        raise ToneConsistencyError(
            f"{label}: downstep marker (!H / {DOWNSTEP_SIGN}) forbidden in pure 2-class text ({text!r})"
        )


def export_token_shard_untoned_rows(
    tokens_dir: Path | str,
    out_jsonl: Path | str,
) -> dict[str, Any]:
    """Export untoned text rows from cached OmniVoice Higgs token shards (`train` + `dev`).

    Reads `<tokens_dir>/{train,dev}/txts/shard-*.jsonl` in deterministic split + shard + line
    order and writes atomic JSONL records:
      `{"id": row["id"], "split": split, "shard": shard_file.name, "untoned_text": strip_surface_tones(row["text"])}`
    """
    tokens_root = Path(tokens_dir).resolve()
    out_path = Path(out_jsonl).resolve()

    out_rows: list[dict[str, Any]] = []
    counts_by_split: dict[str, int] = {"train": 0, "dev": 0}
    unique_texts: set[str] = set()

    for split in ("train", "dev"):
        txts_dir = tokens_root / split / "txts"
        if not txts_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} shard txts directory: {txts_dir}")
        shard_files = sorted(txts_dir.glob("shard-*.jsonl"), key=lambda p: p.name)
        if not shard_files:
            raise FileNotFoundError(f"No shard-*.jsonl files found in {txts_dir}")

        for shard_file in shard_files:
            shard_rows = load_jsonl(shard_file)
            for lineno, row in enumerate(shard_rows, 1):
                raw_id = row.get("id")
                if raw_id is None or not str(raw_id).strip():
                    raise ValueError(f"{split}/txts/{shard_file.name} line {lineno}: missing 'id'")
                raw_text = row.get("text")
                if raw_text is None or not str(raw_text).strip():
                    raise ValueError(
                        f"{split}/txts/{shard_file.name} line {lineno} (id={raw_id!r}): missing 'text'"
                    )
                untoned = strip_surface_tones(str(raw_text))
                out_rows.append(
                    {
                        "id": str(raw_id),
                        "split": split,
                        "shard": shard_file.name,
                        "untoned_text": untoned,
                    }
                )
                counts_by_split[split] += 1
                unique_texts.add(untoned)

    write_jsonl_atomic(out_path, out_rows)
    return {
        "out_jsonl": str(out_path),
        "n_train": int(counts_by_split["train"]),
        "n_dev": int(counts_by_split["dev"]),
        "n_total": int(len(out_rows)),
        "n_unique_texts": int(len(unique_texts)),
    }


def _new_der_bucket() -> dict[str, int]:
    return {
        "n_rows": 0,
        "n_tbus": 0,
        "n_tbu_errors": 0,
        "exact_utt_match_count": 0,
        "oracle_downstep_tbus_stripped": 0,
        "h_to_l_flips": 0,
        "l_to_h_flips": 0,
    }


def _update_der_bucket(
    bucket: dict[str, int],
    *,
    n_tbus: int,
    n_errors: int,
    ds_stripped: int,
    h_to_l: int,
    l_to_h: int,
) -> None:
    bucket["n_rows"] += 1
    bucket["n_tbus"] += int(n_tbus)
    bucket["n_tbu_errors"] += int(n_errors)
    if n_errors == 0:
        bucket["exact_utt_match_count"] += 1
    bucket["oracle_downstep_tbus_stripped"] += int(ds_stripped)
    bucket["h_to_l_flips"] += int(h_to_l)
    bucket["l_to_h_flips"] += int(l_to_h)


def _finalize_der_bucket(bucket: Mapping[str, int], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    n_rows = int(bucket["n_rows"])
    n_tbus = int(bucket["n_tbus"])
    n_err = int(bucket["n_tbu_errors"])
    n_exact = int(bucket["exact_utt_match_count"])
    out: dict[str, Any] = {
        "n_rows": n_rows,
        "n_tbus": n_tbus,
        "n_tbu_errors": n_err,
        "der_2class": round(n_err / float(n_tbus), 6) if n_tbus > 0 else 0.0,
        "exact_utt_match_count": n_exact,
        "exact_utt_match_rate": round(n_exact / float(n_rows), 6) if n_rows > 0 else 0.0,
        "oracle_downstep_tbus_stripped": int(bucket["oracle_downstep_tbus_stripped"]),
        "h_to_l_flips": int(bucket["h_to_l_flips"]),
        "l_to_h_flips": int(bucket["l_to_h_flips"]),
    }
    if extra:
        out.update(extra)
    return out


def rewrite_token_shards_for_exposure(
    *,
    tokens_dir: Path | str,
    v3_predictions_jsonl: Path | str,
    tone_style: str = "unicode",
    step21_meta_jsonls: Sequence[Path | str] | Path | str | None = None,
    out_stats_json: Path | str | None = None,
) -> dict[str, Any]:
    """Rewrite cached OmniVoice Higgs token shard JSONLs into pure 2-class `oracle_2cl` and `v3_2cl`.

    Reuses `<split>/audios/shard-*.tar` with zero audio re-tokenization or duplication,
    NEVER mutates `<split>/txts/`, `<split>/audios/`, or `<split>/data.lst`, and atomically
    emits:
      - `<split>/txts_oracle_2cl/<shard>` & `<split>/txts_v3_2cl/<shard>`
      - `<split>/data_oracle_2cl.lst` & `<split>/data_v3_2cl.lst`
      - `<tokens_dir>/data_config_mix50.json`
      - `<tokens_dir>/data_config_v3_only.json`
      - `<out_stats_json>` (defaults to `<tokens_dir>/exposure_tagging_stats.json`)
    """
    if tone_style not in SUPPORTED_TONE_STYLES:
        raise ValueError(f"Unsupported tone_style {tone_style!r}; expected {SUPPORTED_TONE_STYLES}")

    tokens_root = Path(tokens_dir).resolve()
    v3_path = Path(v3_predictions_jsonl).resolve()
    v3_rows = load_jsonl(v3_path)
    if not v3_rows:
        raise ValueError(f"v3_predictions_jsonl is empty: {v3_path}")

    # Build v3 lookup by id (primary) and normalized untoned_text (fallback)
    pred_by_id: dict[str, str] = {}
    pred_by_norm_text: dict[str, str] = {}
    for idx, rec in enumerate(v3_rows):
        v3_txt = ""
        for key in _V3_PRED_TONED_KEYS:
            val = rec.get(key)
            if val is not None and str(val).strip():
                v3_txt = str(val)
                break
        if not v3_txt:
            raise ValueError(
                f"v3_predictions_jsonl row {idx} (id={rec.get('id')!r}) missing toned text "
                f"(expected one of {_V3_PRED_TONED_KEYS})"
            )
        rid = str(rec.get("id") or "").strip()
        if rid:
            pred_by_id[rid] = v3_txt
        raw_utxt = rec.get("untoned_text")
        utxt = str(raw_utxt) if (raw_utxt is not None and str(raw_utxt).strip()) else strip_surface_tones(v3_txt)
        norm_u = _normalize_for_match(utxt)
        if norm_u:
            pred_by_norm_text.setdefault(norm_u, v3_txt)

    # Optionally load id -> speaker_id metadata for per-speaker DER stats
    speaker_map: dict[str, str] = {}
    if step21_meta_jsonls:
        meta_paths: list[Path | str]
        if isinstance(step21_meta_jsonls, (str, Path)):
            meta_paths = [step21_meta_jsonls]
        else:
            meta_paths = list(step21_meta_jsonls)
        for mp in meta_paths:
            if not mp:
                continue
            for mrow in load_jsonl(mp):
                spk = _first_not_none(mrow.get("speaker_id"), mrow.get("speaker"))
                if spk is None or not str(spk).strip():
                    continue
                spk_str = str(spk).strip()
                mid = str(mrow.get("id") or "").strip()
                if mid:
                    speaker_map[mid] = spk_str
                orig_id = str(mrow.get("orig_id") or "").strip()
                if orig_id:
                    speaker_map.setdefault(orig_id, spk_str)

    overall_bucket = _new_der_bucket()
    split_buckets: dict[str, dict[str, int]] = {"train": _new_der_bucket(), "dev": _new_der_bucket()}
    speaker_buckets: dict[str, dict[str, int]] = {}
    split_extras: dict[str, dict[str, Any]] = {}
    manifests_out: dict[str, dict[str, str]] = {}

    n_matched_by_id = 0
    n_matched_by_text = 0
    total_shards = 0

    for split in ("train", "dev"):
        split_dir = tokens_root / split
        lst_path = split_dir / "data.lst"
        if not lst_path.is_file():
            raise FileNotFoundError(f"Missing {split} data.lst: {lst_path}")
        raw_lines = [ln.strip() for ln in lst_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            raise ValueError(f"Empty {split} data.lst: {lst_path}")

        oracle_txts_dir = split_dir / "txts_oracle_2cl"
        v3_txts_dir = split_dir / "txts_v3_2cl"
        oracle_txts_dir.mkdir(parents=True, exist_ok=True)
        v3_txts_dir.mkdir(parents=True, exist_ok=True)

        oracle_lst_lines: list[str] = []
        v3_lst_lines: list[str] = []
        split_total_count = 0
        split_total_secs = 0.0

        for line_idx, ln in enumerate(raw_lines, 1):
            parts = ln.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed {split}/data.lst line {line_idx}: {ln!r}")
            tar_path = (split_dir / "audios" / Path(parts[0]).name).resolve()
            orig_jsonl_path = (split_dir / "txts" / Path(parts[1]).name).resolve()
            if not tar_path.is_file():
                raise FileNotFoundError(f"Missing {split} audio shard tar: {tar_path}")
            if not orig_jsonl_path.is_file():
                raise FileNotFoundError(f"Missing {split} text shard jsonl: {orig_jsonl_path}")

            cnt = int(parts[2])
            secs = float(parts[3])
            split_total_count += cnt
            split_total_secs += secs
            total_shards += 1

            shard_name = orig_jsonl_path.name
            orig_rows = load_jsonl(orig_jsonl_path)
            oracle_out_rows: list[dict[str, Any]] = []
            v3_out_rows: list[dict[str, Any]] = []

            for row_idx, row in enumerate(orig_rows):
                row_id = str(row.get("id") or "").strip()
                if not row_id:
                    raise ValueError(f"{split}/txts/{shard_name} row {row_idx}: missing 'id'")
                orig_text = str(row.get("text") or "")
                if not orig_text.strip():
                    raise ToneConsistencyError(f"{split}/txts/{shard_name}[{row_id}]: empty 'text'")

                # 1. Build & validate pure 2-class oracle_2cl (!H -> H)
                orig_parsed = extract_surface_tones(orig_text)
                ds_stripped = sum(1 for t in orig_parsed["tbu_tones"] if t == "!H")
                oracle_2cl = strip_downstep_markers(orig_text)
                oracle_pre_parsed = extract_surface_tones(oracle_2cl)
                if (
                    oracle_pre_parsed["detected_style"] in SUPPORTED_TONE_STYLES
                    and oracle_pre_parsed["detected_style"] != tone_style
                ):
                    oracle_2cl = convert_tone_notation(oracle_2cl, tone_style)
                oracle_parsed = validate_toned_text(
                    oracle_2cl,
                    expected_style=tone_style,
                    label=f"{split}/{shard_name}[{row_id}]:oracle_2cl",
                )
                _assert_zero_downstep(
                    oracle_2cl,
                    oracle_parsed,
                    label=f"{split}/{shard_name}[{row_id}]:oracle_2cl",
                )
                oracle_base = strip_surface_tones(oracle_2cl)

                # 2. Lookup & validate pure 2-class v3_2cl (fail fast on missing, base mismatch, untoned, or downstep)
                v3_raw = pred_by_id.get(row_id)
                if v3_raw is not None:
                    n_matched_by_id += 1
                else:
                    v3_raw = pred_by_norm_text.get(_normalize_for_match(oracle_base))
                    if v3_raw is not None:
                        n_matched_by_text += 1
                if v3_raw is None:
                    raise ToneConsistencyError(
                        f"{split}/{shard_name}[{row_id}]: missing v3 prediction in {v3_path}"
                    )

                v3_pre_parsed = extract_surface_tones(v3_raw)
                _assert_zero_downstep(
                    v3_raw,
                    v3_pre_parsed,
                    label=f"{split}/{shard_name}[{row_id}]:v3_2cl",
                )
                if (
                    v3_pre_parsed["detected_style"] in SUPPORTED_TONE_STYLES
                    and v3_pre_parsed["detected_style"] != tone_style
                ):
                    v3_2cl = convert_tone_notation(v3_raw, tone_style)
                else:
                    v3_2cl = v3_raw

                v3_base = strip_surface_tones(v3_2cl)
                if v3_base != oracle_base:
                    raise ToneConsistencyError(
                        f"{split}/{shard_name}[{row_id}]: v3_2cl base text mismatch "
                        f"(expected {oracle_base!r}, got {v3_base!r})"
                    )
                v3_parsed = validate_toned_text(
                    v3_2cl,
                    expected_style=tone_style,
                    label=f"{split}/{shard_name}[{row_id}]:v3_2cl",
                )
                _assert_zero_downstep(
                    v3_2cl,
                    v3_parsed,
                    label=f"{split}/{shard_name}[{row_id}]:v3_2cl",
                )

                # 3. Exact TBU-level 2-class DER (v3_2cl vs oracle_2cl)
                o_tones = oracle_parsed["tbu_tones"]
                v_tones = v3_parsed["tbu_tones"]
                row_n_tbus = len(o_tones)
                row_errors = 0
                row_h_to_l = 0
                row_l_to_h = 0
                for ot, vt in zip(o_tones, v_tones):
                    if ot != vt:
                        row_errors += 1
                        if ot == "H" and vt == "L":
                            row_h_to_l += 1
                        elif ot == "L" and vt == "H":
                            row_l_to_h += 1

                spk_id = (
                    speaker_map.get(row_id)
                    or str(_first_not_none(row.get("speaker_id"), row.get("speaker"), "")).strip()
                    or "unknown"
                )
                spk_bucket = speaker_buckets.setdefault(spk_id, _new_der_bucket())
                for b in (overall_bucket, split_buckets[split], spk_bucket):
                    _update_der_bucket(
                        b,
                        n_tbus=row_n_tbus,
                        n_errors=row_errors,
                        ds_stripped=ds_stripped,
                        h_to_l=row_h_to_l,
                        l_to_h=row_l_to_h,
                    )

                # Preserve exact row order and all non-'text' fields
                oracle_row = dict(row)
                oracle_row["text"] = oracle_2cl
                oracle_out_rows.append(oracle_row)

                v3_row = dict(row)
                v3_row["text"] = v3_2cl
                v3_out_rows.append(v3_row)

            new_oracle_jsonl = (oracle_txts_dir / shard_name).resolve()
            new_v3_jsonl = (v3_txts_dir / shard_name).resolve()
            write_jsonl_atomic(new_oracle_jsonl, oracle_out_rows)
            write_jsonl_atomic(new_v3_jsonl, v3_out_rows)

            oracle_lst_lines.append(f"{tar_path.as_posix()} {new_oracle_jsonl.as_posix()} {cnt} {secs}")
            v3_lst_lines.append(f"{tar_path.as_posix()} {new_v3_jsonl.as_posix()} {cnt} {secs}")

        oracle_lst_path = (split_dir / "data_oracle_2cl.lst").resolve()
        v3_lst_path = (split_dir / "data_v3_2cl.lst").resolve()
        write_text_atomic(oracle_lst_path, "\n".join(oracle_lst_lines) + "\n")
        write_text_atomic(v3_lst_path, "\n".join(v3_lst_lines) + "\n")

        manifests_out[split] = {
            "oracle_2cl": oracle_lst_path.as_posix(),
            "v3_2cl": v3_lst_path.as_posix(),
        }
        split_extras[split] = {
            "n_shards": len(raw_lines),
            "manifest_samples": int(split_total_count),
            "manifest_seconds": round(split_total_secs, 3),
        }

    # Write OmniVoice data_config_mix50.json and data_config_v3_only.json atomically
    data_config_mix50 = {
        "train": [
            {
                "manifest_path": [
                    manifests_out["train"]["v3_2cl"],
                    manifests_out["train"]["oracle_2cl"],
                ],
                "repeat": 1,
            }
        ],
        "dev": [
            {
                "manifest_path": [
                    manifests_out["dev"]["v3_2cl"],
                ],
                "repeat": 1,
            }
        ],
    }
    data_config_v3_only = {
        "train": [
            {
                "manifest_path": [
                    manifests_out["train"]["v3_2cl"],
                ],
                "repeat": 1,
            }
        ],
        "dev": [
            {
                "manifest_path": [
                    manifests_out["dev"]["v3_2cl"],
                ],
                "repeat": 1,
            }
        ],
    }

    mix50_path = (tokens_root / "data_config_mix50.json").resolve()
    v3_only_path = (tokens_root / "data_config_v3_only.json").resolve()
    write_json_atomic(mix50_path, data_config_mix50)
    write_json_atomic(v3_only_path, data_config_v3_only)

    stats_path = (
        Path(out_stats_json).resolve()
        if out_stats_json is not None
        else (tokens_root / "exposure_tagging_stats.json").resolve()
    )

    stats: dict[str, Any] = {
        "tokens_dir": tokens_root.as_posix(),
        "v3_predictions_jsonl": v3_path.as_posix(),
        "tone_style": tone_style,
        "data_config_mix50": mix50_path.as_posix(),
        "data_config_v3_only": v3_only_path.as_posix(),
        "stats_json": stats_path.as_posix(),
        "manifests": manifests_out,
        "matching": {
            "n_matched_by_id": int(n_matched_by_id),
            "n_matched_by_text": int(n_matched_by_text),
            "n_speaker_meta_loaded": int(len(speaker_map)),
        },
        "overall": _finalize_der_bucket(overall_bucket, {"n_shards": int(total_shards)}),
        "by_split": {
            sp: _finalize_der_bucket(split_buckets[sp], split_extras[sp])
            for sp in ("train", "dev")
        },
        "by_speaker": {
            spk: _finalize_der_bucket(speaker_buckets[spk])
            for spk in sorted(speaker_buckets.keys())
        },
        "created_utc": _utc_now(),
    }
    write_json_atomic(stats_path, stats)
    return stats


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    fv = _safe_float(val)
    if fv is None:
        return None
    return int(round(fv))


def _extract_eval30_bundle(
    candidate_roots: Sequence[Path | None],
) -> dict[str, Any]:
    """Extract Eval v2, Griot ASR, opening drops, excl-k=106, and k=106 metrics from an Eval-30 dir."""
    ev2_dirs: list[Path | None] = []
    asr_dirs: list[Path | None] = []
    wav_dirs: list[Path | None] = []
    for root in candidate_roots:
        if root is None:
            continue
        p = Path(root)
        ev2_dirs.extend([p / "eval_v2", p])
        asr_dirs.extend([p / "legacy_gate", p / "asr", p])
        wav_dirs.extend([p / "wavs", p])

    ev2_sum_path = _find_first_file(ev2_dirs, "eval_v2_summary.json")
    ev2_csv_path = _find_first_file(ev2_dirs, "eval_v2_per_clip.csv")
    asr_sum_path = _find_first_file(asr_dirs, "asr_griot_summary.json")
    gate_sum_path = _find_first_file(asr_dirs, "stage3_eval_gate_summary.json")
    asr_csv_path = _find_first_file(asr_dirs, "asr_griot_per_clip.csv")

    ev2_sum = _load_json_if_exists(ev2_sum_path)
    asr_sum = _load_json_if_exists(asr_sum_path)
    gate_sum = _load_json_if_exists(gate_sum_path)

    # 1. Extract Eval v2 summary metrics
    tone_bacc_2cl: float | None = None
    unit_r: float | None = None
    frame_r: float | None = None
    trans_r: float | None = None
    big_sign_acc: float | None = None
    locked_tone_bacc: float | None = None
    hnr_db: float | None = None
    pitch_glitch_rate: float | None = None
    tier4_on_means_pass: int | None = None
    tier4_total_checks: int | None = None
    tier4_clip_all_pass_rate: float | None = None
    n_ok: int | None = None
    expected_n: int | None = None
    ev2_cer_fallback: float | None = None
    slices_out: dict[str, dict[str, float | None]] = {}

    if isinstance(ev2_sum, Mapping):
        overall = ev2_sum.get("overall") if isinstance(ev2_sum.get("overall"), Mapping) else ev2_sum
        tone_bacc_2cl = _safe_float(_first_not_none(overall.get("tone_bacc_2class_mean"), overall.get("tone_bacc_2class")))
        unit_r = _safe_float(_first_not_none(overall.get("unit_r_mean"), overall.get("unit_r")))
        frame_r = _safe_float(_first_not_none(overall.get("frame_r_mean"), overall.get("frame_r")))
        trans_r = _safe_float(_first_not_none(overall.get("trans_r_mean"), overall.get("trans_r")))
        big_sign_acc = _safe_float(_first_not_none(overall.get("big_sign_acc_mean"), overall.get("big_sign_acc")))
        locked_tone_bacc = _safe_float(_first_not_none(overall.get("locked_tone_bacc_mean"), overall.get("locked_tone_bacc")))
        hnr_db = _safe_float(_first_not_none(overall.get("hnr_db_mean"), overall.get("hnr_db")))
        pitch_glitch_rate = _safe_float(_first_not_none(overall.get("pitch_glitch_rate_mean"), overall.get("pitch_glitch_rate")))
        n_ok = _safe_int(overall.get("n_ok"))
        expected_n = _safe_int(overall.get("expected_n"))
        ev2_cer_fallback = _safe_float(_first_not_none(overall.get("cer_pct"), ev2_sum.get("cer_pct")))

        t4 = ev2_sum.get("tier4_guardrail") if isinstance(ev2_sum.get("tier4_guardrail"), Mapping) else {}
        on_means = (
            t4.get("on_means")
            if isinstance(t4.get("on_means"), Mapping)
            else (overall.get("tier4_on_means") if isinstance(overall.get("tier4_on_means"), Mapping) else {})
        )
        tier4_on_means_pass = _safe_int(on_means.get("tier4_pass_count"))
        tier4_total_checks = _safe_int(_first_not_none(on_means.get("tier4_total_checks"), 6 if tier4_on_means_pass is not None else None))
        tier4_clip_all_pass_rate = _safe_float(_first_not_none(t4.get("clip_all_pass_rate"), overall.get("tier4_clip_all_pass_rate")))

        raw_slices = ev2_sum.get("slices") if isinstance(ev2_sum.get("slices"), Mapping) else {}
        for sname in ("asante_24", "asante_clean_18", "clean_ear_6"):
            sl = raw_slices.get(sname)
            if isinstance(sl, Mapping):
                slices_out[sname] = {
                    "tone_bacc_2class": _safe_float(_first_not_none(sl.get("tone_bacc_2class_mean"), sl.get("tone_bacc_2class"))),
                    "unit_r": _safe_float(_first_not_none(sl.get("unit_r_mean"), sl.get("unit_r"))),
                }

    # 2. Parse eval_v2_per_clip.csv for excl-k=106, k=106 individual metrics, and summary fallbacks
    excl_k106: dict[str, Any] = {}
    k106_metrics: dict[str, Any] = {}
    if ev2_csv_path is not None and ev2_csv_path.is_file():
        all_bacc: list[float] = []
        all_unit_r: list[float] = []
        all_frame_r: list[float] = []
        all_hnr: list[float] = []
        all_glitch: list[float] = []
        ex_bacc: list[float] = []
        ex_unit_r: list[float] = []
        ex_frame_r: list[float] = []
        n_ok_csv = 0
        n_ex_ok = 0

        with open(ev2_csv_path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                err = (row.get("error") or "").strip()
                k_val = _safe_int(row.get("k"))
                b_val = _safe_float(row.get("tone_bacc_2class"))
                u_val = _safe_float(row.get("unit_r"))
                f_val = _safe_float(row.get("frame_r"))
                h_val = _safe_float(row.get("hnr_db"))
                g_val = _safe_float(row.get("pitch_glitch_rate"))
                t4_val = _safe_int(row.get("tier4_pass_count"))

                if k_val == 106:
                    k106_metrics.update(
                        {
                            "k": 106,
                            "tone_bacc_2class": b_val,
                            "unit_r": u_val,
                            "frame_r": f_val,
                            "hnr_db": h_val,
                            "pitch_glitch_rate": g_val,
                            "tier4_pass_count": t4_val,
                            "error": err,
                        }
                    )

                if err:
                    continue
                n_ok_csv += 1
                if b_val is not None:
                    all_bacc.append(b_val)
                if u_val is not None:
                    all_unit_r.append(u_val)
                if f_val is not None:
                    all_frame_r.append(f_val)
                if h_val is not None:
                    all_hnr.append(h_val)
                if g_val is not None:
                    all_glitch.append(g_val)

                if k_val != 106:
                    n_ex_ok += 1
                    if b_val is not None:
                        ex_bacc.append(b_val)
                    if u_val is not None:
                        ex_unit_r.append(u_val)
                    if f_val is not None:
                        ex_frame_r.append(f_val)

        if tone_bacc_2cl is None and all_bacc:
            tone_bacc_2cl = float(np.mean(all_bacc))
        if unit_r is None and all_unit_r:
            unit_r = float(np.mean(all_unit_r))
        if frame_r is None and all_frame_r:
            frame_r = float(np.mean(all_frame_r))
        if hnr_db is None and all_hnr:
            hnr_db = float(np.mean(all_hnr))
        if pitch_glitch_rate is None and all_glitch:
            pitch_glitch_rate = float(np.mean(all_glitch))
        if n_ok is None and n_ok_csv > 0:
            n_ok = n_ok_csv

        excl_k106.update(
            {
                "n_ok": int(n_ex_ok),
                "tone_bacc_2class": round(float(np.mean(ex_bacc)), 6) if ex_bacc else None,
                "unit_r": round(float(np.mean(ex_unit_r)), 6) if ex_unit_r else None,
                "frame_r": round(float(np.mean(ex_frame_r)), 6) if ex_frame_r else None,
            }
        )

    # 3. Extract Griot ASR (corpus CER, per-clip opening drops, excl-k=106, k=106)
    summary_cer: float | None = None
    summary_n_scored: int | None = None
    if isinstance(asr_sum, Mapping):
        summary_cer = _safe_float(asr_sum.get("cer_pct"))
        summary_n_scored = _safe_int(asr_sum.get("n_scored"))
    if summary_cer is None and isinstance(gate_sum, Mapping):
        ag = gate_sum.get("asr_griot") if isinstance(gate_sum.get("asr_griot"), Mapping) else {}
        summary_cer = _safe_float(_first_not_none(ag.get("cer_pct"), gate_sum.get("cer_pct")))
        if summary_n_scored is None:
            summary_n_scored = _safe_int(ag.get("n_scored"))

    csv_mean_cer, csv_n_clips = _read_csv_mean_cer(asr_csv_path) if asr_csv_path is not None else (None, 0)
    cer_pct = _first_not_none(summary_cer, ev2_cer_fallback, csv_mean_cer)
    n_asr_scored = _first_not_none(summary_n_scored, csv_n_clips if csv_n_clips > 0 else None)

    opening_drops: int | None = None
    opening_drop_ks: list[int] = []
    mean_len_ratio: float | None = None
    mean_audio_secs: float | None = None

    if asr_csv_path is not None and asr_csv_path.is_file():
        opening_drops = 0
        opening_drops_excl_k106 = 0
        len_ratios: list[float] = []
        audio_secs_vals: list[float] = []
        ex_cer_vals: list[float] = []
        n_asr_rows_valid = 0

        with open(asr_csv_path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if (row.get("error") or "").strip() == "missing_wav":
                    continue
                k_val = _safe_int(row.get("k"))
                c_val = _safe_float(
                    _first_not_none(
                        row.get("cer_pct") if row.get("cer_pct") not in (None, "") else None,
                        row.get("cer") if row.get("cer") not in (None, "") else None,
                        row.get("CER") if row.get("CER") not in (None, "") else None,
                    )
                )
                w_val = _safe_float(
                    _first_not_none(
                        row.get("wer_pct") if row.get("wer_pct") not in (None, "") else None,
                        row.get("wer") if row.get("wer") not in (None, "") else None,
                    )
                )
                asec = _safe_float(row.get("audio_secs"))
                if asec is not None:
                    audio_secs_vals.append(asec)

                ref_t = row.get("ref_n") or row.get("ref") or row.get("ref_text") or row.get("reference_text")
                hyp_t = row.get("hyp_n") or row.get("hyp") or row.get("hyp_text") or row.get("hypothesis_text") or ""

                odm: dict[str, Any] | None = None
                if ref_t and ref_t.strip():
                    n_asr_rows_valid += 1
                    odm = compute_opening_drop_metrics(ref_t, hyp_t)
                    if odm["opening_dropped"]:
                        opening_drops += 1
                        if k_val is not None:
                            opening_drop_ks.append(k_val)
                        if k_val != 106:
                            opening_drops_excl_k106 += 1
                    len_ratios.append(float(odm["len_ratio"]))

                if k_val != 106 and c_val is not None:
                    ex_cer_vals.append(c_val)

                if k_val == 106:
                    k106_metrics.setdefault("k", 106)
                    k106_metrics.update(
                        {
                            "cer_pct": c_val,
                            "wer_pct": w_val,
                            "audio_secs": asec,
                            "opening_word_recall": odm["opening_word_recall"] if odm else None,
                            "opening_dropped": odm["opening_dropped"] if odm else None,
                            "len_ratio": odm["len_ratio"] if odm else None,
                        }
                    )

        if len_ratios:
            mean_len_ratio = round(float(np.mean(len_ratios)), 4)
        if audio_secs_vals:
            mean_audio_secs = round(float(np.mean(audio_secs_vals)), 4)
        if n_asr_scored is None and n_asr_rows_valid > 0:
            n_asr_scored = n_asr_rows_valid
        excl_k106["cer_pct_mean_clip"] = round(float(np.mean(ex_cer_vals)), 4) if ex_cer_vals else None
        excl_k106["opening_drops"] = int(opening_drops_excl_k106)

    present = any(v is not None for v in (tone_bacc_2cl, unit_r, cer_pct, opening_drops))
    return {
        "present": bool(present),
        "n_ok": n_ok,
        "expected_n": expected_n,
        "tone_bacc_2class": round(tone_bacc_2cl, 6) if tone_bacc_2cl is not None else None,
        "unit_r": round(unit_r, 6) if unit_r is not None else None,
        "frame_r": round(frame_r, 6) if frame_r is not None else None,
        "trans_r": round(trans_r, 6) if trans_r is not None else None,
        "big_sign_acc": round(big_sign_acc, 6) if big_sign_acc is not None else None,
        "locked_tone_bacc": round(locked_tone_bacc, 6) if locked_tone_bacc is not None else None,
        "cer_pct": round(cer_pct, 4) if cer_pct is not None else None,
        "n_asr_scored": n_asr_scored,
        "opening_drops": opening_drops,
        "opening_drop_ks": sorted(opening_drop_ks),
        "mean_len_ratio": mean_len_ratio,
        "mean_audio_secs": mean_audio_secs,
        "tier4": {
            "on_means_pass": tier4_on_means_pass,
            "total_checks": tier4_total_checks,
            "hnr_db": round(hnr_db, 4) if hnr_db is not None else None,
            "pitch_glitch_rate": round(pitch_glitch_rate, 6) if pitch_glitch_rate is not None else None,
            "clip_all_pass_rate": round(tier4_clip_all_pass_rate, 4) if tier4_clip_all_pass_rate is not None else None,
        },
        "slices": slices_out,
        "excl_k106": excl_k106,
        "k106": k106_metrics if k106_metrics else None,
        "paths": {
            "eval_v2_summary": str(ev2_sum_path) if ev2_sum_path else None,
            "eval_v2_per_clip": str(ev2_csv_path) if ev2_csv_path else None,
            "asr_griot_summary": str(asr_sum_path) if asr_sum_path else None,
            "asr_griot_per_clip": str(asr_csv_path) if asr_csv_path else None,
        },
        "_wav_dirs": [str(d) for d in wav_dirs if d is not None],
    }


def _extract_cf40_bundle(candidate_roots: Sequence[Path | None]) -> dict[str, Any]:
    kg_path = _find_first_file(candidate_roots, "kill_gate_23_report.json")
    kg = _load_json_if_exists(kg_path)
    if not isinstance(kg, Mapping):
        return {
            "present": False,
            "n_pairs_valid": None,
            "n_pairs_total": None,
            "mean_signed_delta_f0_st": None,
            "median_signed_delta_f0_st": None,
            "flip_accuracy": None,
            "p_value": None,
            "mean_abs_carrier_delta_st": None,
            "counterfactual_pass": None,
            "report_path": None,
        }
    cf = kg.get("counterfactual") if isinstance(kg.get("counterfactual"), Mapping) else kg
    return {
        "present": True,
        "n_pairs_valid": _safe_int(_first_not_none(cf.get("n_pairs_valid"), cf.get("n_valid"))),
        "n_pairs_total": _safe_int(_first_not_none(cf.get("n_pairs_total"), cf.get("n_total"))),
        "mean_signed_delta_f0_st": _safe_float(cf.get("mean_signed_delta_f0_st")),
        "median_signed_delta_f0_st": _safe_float(cf.get("median_signed_delta_f0_st")),
        "flip_accuracy": _safe_float(cf.get("flip_accuracy")),
        "p_value": _safe_float(cf.get("p_value")),
        "mean_abs_carrier_delta_st": _safe_float(cf.get("mean_abs_carrier_delta_st")),
        "counterfactual_pass": bool(cf["counterfactual_pass"]) if cf.get("counterfactual_pass") is not None else None,
        "report_path": str(kg_path) if kg_path else None,
    }


def _evaluate_exposure_v2_gates(
    eval30_v3: Mapping[str, Any],
    cf40: Mapping[str, Any],
    th: Mapping[str, Any],
) -> dict[str, Any]:
    bacc = _safe_float(eval30_v3.get("tone_bacc_2class"))
    unit_r = _safe_float(eval30_v3.get("unit_r"))
    cer = _safe_float(eval30_v3.get("cer_pct"))
    drops = _safe_int(eval30_v3.get("opening_drops"))
    t4 = eval30_v3.get("tier4") if isinstance(eval30_v3.get("tier4"), Mapping) else {}
    t4_pass = _safe_int(t4.get("on_means_pass"))
    hnr = _safe_float(t4.get("hnr_db"))
    glitch = _safe_float(t4.get("pitch_glitch_rate"))

    pass_bacc = bool(bacc is not None and bacc >= float(th["min_tone_bacc_2class"]))
    pass_bacc_stretch = bool(bacc is not None and bacc >= float(th["stretch_tone_bacc_2class"]))
    pass_unit_r = bool(unit_r is not None and unit_r >= float(th["min_unit_r"]))
    pass_cer = bool(cer is not None and cer <= float(th["max_cer_pct"]))
    pass_drops = bool(drops is not None and drops <= int(th["max_opening_drops"]))
    pass_t4_count = bool(t4_pass is not None and t4_pass >= int(th["min_tier4_on_means_pass"]))
    pass_t4_hnr = bool(hnr is not None and hnr >= float(th["min_tier4_hnr_db"]))
    pass_t4_glitch = bool(glitch is not None and glitch <= float(th["max_tier4_pitch_glitch_rate"]))
    pass_tier4 = bool(pass_t4_count and pass_t4_hnr and pass_t4_glitch)

    core_checks = {
        "pass_tone_bacc_2class": pass_bacc,
        "pass_tone_bacc_2class_stretch": pass_bacc_stretch,
        "pass_unit_r": pass_unit_r,
        "pass_cer_pct": pass_cer,
        "pass_opening_drops": pass_drops,
        "pass_tier4_on_means": pass_t4_count,
        "pass_tier4_hnr": pass_t4_hnr,
        "pass_tier4_glitch": pass_t4_glitch,
        "pass_tier4": pass_tier4,
    }
    eval30_gate_pass = bool(pass_bacc and pass_unit_r and pass_cer and pass_drops and pass_tier4)
    core_pass_count = int(sum(1 for v in (pass_bacc, pass_unit_r, pass_cer, pass_drops, pass_tier4) if v))

    if cf40.get("present"):
        cf_flip = _safe_float(cf40.get("flip_accuracy"))
        cf_p = _safe_float(cf40.get("p_value"))
        cf_d0 = _safe_float(cf40.get("mean_signed_delta_f0_st"))
        pass_cf_flip = bool(cf_flip is not None and cf_flip >= float(th["min_cf_flip_accuracy"]))
        pass_cf_p = bool(cf_p is not None and cf_p < float(th["max_cf_p_value"]))
        pass_cf_d0 = bool(cf_d0 is not None and cf_d0 >= float(th["min_cf_signed_delta_f0_st"]))
        pass_cf40: bool | None = bool(pass_cf_flip and pass_cf_p and pass_cf_d0)
        cf_checks: dict[str, bool | None] = {
            "pass_cf_flip_accuracy": pass_cf_flip,
            "pass_cf_p_value": pass_cf_p,
            "pass_cf_signed_delta_f0": pass_cf_d0,
            "pass_cf40": pass_cf40,
        }
    else:
        pass_cf40 = None
        cf_checks = {
            "pass_cf_flip_accuracy": None,
            "pass_cf_p_value": None,
            "pass_cf_signed_delta_f0": None,
            "pass_cf40": None,
        }

    overall_gate_pass = bool(eval30_gate_pass and (pass_cf40 is not False))
    return {
        **core_checks,
        **cf_checks,
        "core_gates_passed": core_pass_count,
        "core_gates_total": 5,
        "eval30_gate_pass": eval30_gate_pass,
        "overall_gate_pass": overall_gate_pass,
    }


def _find_clip_wav(dirs: Sequence[Path | str], k: int) -> Path | None:
    seen: set[Path] = set()
    for d in dirs:
        dp = Path(d)
        for fname in (f"{k:03d}.wav", f"{k}.wav"):
            cand = dp / fname
            try:
                key = cand.resolve()
            except OSError:
                key = cand
            if key in seen:
                continue
            seen.add(key)
            if cand.is_file():
                return cand
    return None


def _load_cu_ledger_summary(cu_ledger_json: Path | str | None) -> dict[str, Any] | None:
    doc = _load_json_if_exists(cu_ledger_json)
    if not isinstance(doc, Mapping):
        return None
    sessions = doc.get("sessions") if isinstance(doc.get("sessions"), list) else []
    if sessions:
        total_cu = round(sum(float(s.get("cu", 0.0) or 0.0) for s in sessions if isinstance(s, Mapping)), 4)
    else:
        total_cu = _safe_float(doc.get("total_cu"))
    return {
        "path": str(Path(cu_ledger_json).resolve()) if cu_ledger_json else None,
        "cu_cap": _safe_float(doc.get("cu_cap")),
        "total_cu": total_cu,
        "n_sessions": len(sessions),
        "sessions": sessions,
    }


def _format_exposure_v2_markdown(
    summary: Mapping[str, Any],
    *,
    title: str | None = None,
) -> str:
    def _f(v: Any, fmt: str = ".4f", suffix: str = "") -> str:
        fv = _safe_float(v)
        if fv is None:
            return "—"
        return f"{fv:{fmt}}{suffix}"

    def _badge(val: bool | None) -> str:
        if val is True:
            return "PASS"
        if val is False:
            return "FAIL"
        return "SKIP"

    th = summary.get("gate_thresholds") or EXPOSURE_V2_GATE_DEFAULTS
    raw_title = title if isinstance(title, str) and title.strip() else None
    if raw_title is None and isinstance(summary.get("title"), str) and str(summary["title"]).strip():
        raw_title = str(summary["title"])
    heading = (
        raw_title.strip()
        if raw_title is not None
        else "Stage 3 Wave 2 Step 2.3 v2 — Exposure-Bias TTS Retrain Summary"
    )
    if not heading.startswith("#"):
        heading = f"# {heading}"

    lines = [
        heading,
        "",
        f"- **Verdict:** **{summary.get('verdict', 'FAIL')}**",
        f"- **Winner Arm:** `{summary.get('winner_arm') or 'NONE'}`",
        "",
        "## Locked Baselines",
        "",
        "| Baseline | `tone_bacc_2cl` | excl `k=106` | `unit_r` | excl `k=106` | Griot CER | Opening Drops | Tier-4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bkey, bval in (summary.get("locked_baselines") or {}).items():
        drops_str = (
            f"{bval['opening_drops']}/{bval.get('opening_drops_total', 30)}"
            if bval.get("opening_drops") is not None
            else "—"
        )
        t4_str = (
            f"{bval['tier4_on_means_pass']}/{bval.get('tier4_total_checks', 6)}"
            if bval.get("tier4_on_means_pass") is not None
            else "—"
        )
        lines.append(
            f"| `{bkey}` | {_f(bval.get('tone_bacc_2class'))} | "
            f"{_f(bval.get('tone_bacc_2class_excl_k106'))} | "
            f"{_f(bval.get('unit_r'))} | {_f(bval.get('unit_r_excl_k106'))} | "
            f"{_f(bval.get('cer_pct'), '.2f', '%')} | {drops_str} | {t4_str} |"
        )

    lines.extend(
        [
            "",
            "## Retrain Arms (`eval30_v3_2cl` Primary Gate + Optional Oracle & CF-40)",
            "",
            "| Arm | Done | `bacc_2cl` (excl 106) | `unit_r` (excl 106) | CER | Drops | Tier-4 (HNR / glitch) | `k=106` bacc / CER | Oracle `bacc_2cl` / `unit_r` | CF-40 `ΔF0` / flip / p | Gate |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for arm in summary.get("arms") or []:
        ev = arm.get("eval30_v3_2cl") or {}
        ex = ev.get("excl_k106") or {}
        k106 = ev.get("k106") or {}
        t4 = ev.get("tier4") or {}
        ora = arm.get("eval30_oracle") or {}
        cf = arm.get("cf40") or {}
        gates = arm.get("gates") or {}

        bacc_cell = f"{_f(ev.get('tone_bacc_2class'))} ({_f(ex.get('tone_bacc_2class'))})"
        ur_cell = f"{_f(ev.get('unit_r'))} ({_f(ex.get('unit_r'))})"
        drops_cell = str(ev["opening_drops"]) if ev.get("opening_drops") is not None else "—"
        t4_cnt = f"{t4['on_means_pass']}/{t4.get('total_checks', 6)}" if t4.get("on_means_pass") is not None else "—"
        t4_cell = f"{t4_cnt} ({_f(t4.get('hnr_db'), '.1f')} / {_f(t4.get('pitch_glitch_rate'), '.4f')})"
        k106_cell = f"{_f(k106.get('tone_bacc_2class'))} / {_f(k106.get('cer_pct'), '.1f', '%')}" if k106 else "—"
        ora_cell = (
            f"{_f(ora.get('tone_bacc_2class'))} / {_f(ora.get('unit_r'))}"
            if ora.get("present")
            else "—"
        )
        cf_flip_pct = (float(cf["flip_accuracy"]) * 100.0) if _safe_float(cf.get("flip_accuracy")) is not None else None
        cf_cell = (
            f"{_f(cf.get('mean_signed_delta_f0_st'), '+.2f')} / {_f(cf_flip_pct, '.1f', '%')} / {_f(cf.get('p_value'), '.3g')}"
            if cf.get("present")
            else "—"
        )
        lines.append(
            f"| `{arm['name']}` | {'YES' if arm.get('completed') else 'NO'} | "
            f"{bacc_cell} | {ur_cell} | {_f(ev.get('cer_pct'), '.2f', '%')} | {drops_cell} | "
            f"{t4_cell} | {k106_cell} | {ora_cell} | {cf_cell} | **{_badge(gates.get('overall_gate_pass') if arm.get('completed') else None)}** |"
        )

    lines.extend(
        [
            "",
            "## Gate Thresholds (`eval30_v3_2cl`)",
            "",
            f"- `tone_bacc_2class >= {th['min_tone_bacc_2class']:.3f}` (stretch `>= {th['stretch_tone_bacc_2class']:.3f}`)",
            f"- `unit_r >= {th['min_unit_r']:.3f}`",
            f"- `cer_pct <= {th['max_cer_pct']:.1f}%`, `opening_drops <= {th['max_opening_drops']}`",
            f"- Tier-4: `>= {th['min_tier4_on_means_pass']}/6`, `hnr_db >= {th['min_tier4_hnr_db']:.1f}`, `pitch_glitch_rate <= {th['max_tier4_pitch_glitch_rate']:.4f}`",
            f"- CF-40 (when scored): `flip_accuracy >= {th['min_cf_flip_accuracy']:.2f}`, `p < {th['max_cf_p_value']}`, `signed_delta_f0 >= +{th['min_cf_signed_delta_f0_st']:.1f} st`",
            "",
        ]
    )

    tag_stats = summary.get("tagging_stats")
    if isinstance(tag_stats, Mapping):
        ov = tag_stats.get("overall") or {}
        der_pct = (float(ov["der_2class"]) * 100.0) if _safe_float(ov.get("der_2class")) is not None else None
        lines.extend(
            [
                "## Token Shard Tagging Stats (`v3_2cl` vs `oracle_2cl`)",
                "",
                f"- Rows: `{ov.get('n_rows', '—')}` | TBUs: `{ov.get('n_tbus', '—')}` | "
                f"2-class DER: `{_f(der_pct, '.2f', '%')}` | "
                f"Oracle `!H` stripped: `{ov.get('oracle_downstep_tbus_stripped', '—')}`",
                "",
            ]
        )

    cu = summary.get("cu_ledger")
    if isinstance(cu, Mapping):
        lines.extend(
            [
                "## Compute Ledger",
                "",
                f"- Total CU: `{_f(cu.get('total_cu'), '.3f')}` / `{_f(cu.get('cu_cap'), '.1f')}` CU "
                f"across `{cu.get('n_sessions', 0)}` session(s)",
                "",
            ]
        )

    ear = summary.get("ear_test_bundle")
    if isinstance(ear, Mapping):
        lines.extend(
            [
                "## Ear-Check WAV Bundle",
                "",
                f"- Output dir: `{ear.get('out_dir')}` (`{ear.get('n_files', 0)}` WAVs copied)",
                "",
            ]
        )

    return "\n".join(lines)


def summarize_exposure_v2(
    arms: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path | str,
    tagging_stats_json: Path | str | None = None,
    cu_ledger_json: Path | str | None = None,
    ear_test_out_dir: Path | str | None = None,
    thresholds: Mapping[str, Any] | None = None,
    summary_prefix: str = "exposure_v2",
    title: str | None = None,
    include_v2_arm_baselines: bool = False,
) -> dict[str, Any]:
    """Aggregate Step 2.3 v2 Exposure-Bias TTS retrain arms, evaluate gates against locked
    baselines, deterministically select `winner_arm`, write `<summary_prefix>_summary.{json,md}`
    atomically, and optionally copy matched ear-check WAVs into `ear_test_out_dir`."""
    prefix = str(summary_prefix or "").strip()
    if not prefix or "/" in prefix or "\\" in prefix or ".." in prefix:
        raise ValueError(f"Invalid summary_prefix: {summary_prefix!r}")

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    th = dict(EXPOSURE_V2_GATE_DEFAULTS)
    if thresholds:
        th.update(thresholds)

    locked_baselines = (
        SWEETSPOT_V2_LOCKED_BASELINES if include_v2_arm_baselines else EXPOSURE_V2_LOCKED_BASELINES
    )
    pre_base = locked_baselines["pre_retrain_v3_2cl"]
    w1_base = locked_baselines["wave1_sft_untoned"]
    ora_base = locked_baselines["probe_oracle_a4"]
    arm_a_base = locked_baselines.get("step23_v2_arm_a_mix50")
    arm_b_base = locked_baselines.get("step23_v2_arm_b_v3_adapt")

    arm_results: list[dict[str, Any]] = []
    arm_wav_sources: list[dict[str, Any]] = []

    for idx, arm in enumerate(arms):
        arm_name = str(arm.get("name") or f"arm_{idx}")
        arm_status = str(arm.get("status") or "").strip().lower()
        arm_dir = Path(arm["out_dir"]) if arm.get("out_dir") else None

        v3_explicit = _first_not_none(
            arm.get("eval30_v3_2cl_dir"),
            arm.get("eval30_v3_dir"),
            arm.get("eval30_dir"),
        )
        v3_roots: list[Path | None] = [
            Path(v3_explicit) if v3_explicit else None,
            (arm_dir / "eval30_v3_2cl") if arm_dir else None,
            (arm_dir / "eval30_v3") if arm_dir else None,
            (arm_dir / "eval30") if arm_dir else None,
            arm_dir,
        ]
        eval30_v3 = _extract_eval30_bundle(v3_roots)

        ora_explicit = _first_not_none(arm.get("eval30_oracle_dir"), arm.get("eval30_oracle_2cl_dir"))
        ora_roots: list[Path | None] = [
            Path(ora_explicit) if ora_explicit else None,
            (arm_dir / "eval30_oracle_2cl") if arm_dir else None,
            (arm_dir / "eval30_oracle") if arm_dir else None,
        ]
        eval30_oracle = _extract_eval30_bundle(ora_roots)

        cf_explicit = _first_not_none(arm.get("cf40_dir"), arm.get("cf_dir"))
        cf_roots: list[Path | None] = [
            Path(cf_explicit) if cf_explicit else None,
            (arm_dir / "cf40") if arm_dir else None,
            (arm_dir / "cf40_v3_2cl") if arm_dir else None,
            (arm_dir / "cf") if arm_dir else None,
            arm_dir,
        ]
        cf40 = _extract_cf40_bundle(cf_roots)

        v3_wav_dirs = eval30_v3.pop("_wav_dirs", [])
        ora_wav_dirs = eval30_oracle.pop("_wav_dirs", [])

        completed = (
            arm_status not in ("skipped", "pending", "failed")
            and eval30_v3.get("tone_bacc_2class") is not None
            and eval30_v3.get("unit_r") is not None
        )
        gates = _evaluate_exposure_v2_gates(eval30_v3, cf40, th)

        def _delta(val: float | None, ref: float | None) -> float | None:
            if val is None or ref is None:
                return None
            return round(float(val) - float(ref), 6)

        v3_bacc = eval30_v3.get("tone_bacc_2class")
        v3_ur = eval30_v3.get("unit_r")
        v3_cer = eval30_v3.get("cer_pct")
        deltas = {
            "vs_pre_retrain_v3_2cl": {
                "tone_bacc_2class": _delta(v3_bacc, pre_base["tone_bacc_2class"]),
                "unit_r": _delta(v3_ur, pre_base["unit_r"]),
                "cer_pct": _delta(v3_cer, pre_base["cer_pct"]),
            },
            "vs_wave1_sft_untoned": {
                "tone_bacc_2class": _delta(v3_bacc, w1_base["tone_bacc_2class"]),
                "unit_r": _delta(v3_ur, w1_base["unit_r"]),
                "cer_pct": _delta(v3_cer, w1_base["cer_pct"]),
            },
            "vs_probe_oracle_a4": {
                "tone_bacc_2class": _delta(v3_bacc, ora_base["tone_bacc_2class"]),
                "unit_r": _delta(v3_ur, ora_base["unit_r"]),
                "cer_pct": _delta(v3_cer, ora_base["cer_pct"]),
            },
        }
        if include_v2_arm_baselines and arm_a_base is not None and arm_b_base is not None:
            deltas["vs_arm_a_mix50"] = {
                "tone_bacc_2class": _delta(v3_bacc, arm_a_base["tone_bacc_2class"]),
                "unit_r": _delta(v3_ur, arm_a_base["unit_r"]),
                "cer_pct": _delta(v3_cer, arm_a_base["cer_pct"]),
            }
            deltas["vs_arm_b_v3_adapt"] = {
                "tone_bacc_2class": _delta(v3_bacc, arm_b_base["tone_bacc_2class"]),
                "unit_r": _delta(v3_ur, arm_b_base["unit_r"]),
                "cer_pct": _delta(v3_cer, arm_b_base["cer_pct"]),
            }

        arm_entry: dict[str, Any] = {
            "name": arm_name,
            "label": str(arm.get("label") or arm_name),
            "status": arm_status or ("completed" if completed else "incomplete"),
            "completed": bool(completed),
            "ckpt_dir": str(arm["ckpt_dir"]) if arm.get("ckpt_dir") else None,
            "eval30_v3_2cl": eval30_v3,
            "eval30_oracle": eval30_oracle,
            "cf40": cf40,
            "gates": gates,
            "deltas": deltas,
        }
        if "merge_info" in arm and arm["merge_info"] is not None:
            arm_entry["merge_info"] = _json_safe(arm["merge_info"])
        arm_results.append(arm_entry)
        arm_wav_sources.append(
            {
                "name": arm_name,
                "v3_wav_dirs": v3_wav_dirs,
                "ora_wav_dirs": ora_wav_dirs,
                "cf_roots": [str(p) for p in cf_roots if p is not None],
            }
        )

    # Deterministically rank completed arms and select winner_arm
    completed_arms = [a for a in arm_results if a["completed"]]

    def _arm_rank_key(a: Mapping[str, Any]) -> tuple[Any, ...]:
        g = a["gates"]
        ev = a["eval30_v3_2cl"]
        bacc = float(ev["tone_bacc_2class"]) if ev.get("tone_bacc_2class") is not None else -1.0
        ur = float(ev["unit_r"]) if ev.get("unit_r") is not None else -1.0
        cer = float(ev["cer_pct"]) if ev.get("cer_pct") is not None else 999.0
        drops = int(ev["opening_drops"]) if ev.get("opening_drops") is not None else 999
        return (
            0 if g.get("overall_gate_pass") else 1,
            0 if g.get("eval30_gate_pass") else 1,
            0 if g.get("pass_tone_bacc_2class_stretch") else 1,
            -int(g.get("core_gates_passed", 0)),
            -round(bacc, 6),
            -round(ur, 6),
            round(cer, 4),
            drops,
            str(a["name"]),
        )

    ranked_completed = sorted(completed_arms, key=_arm_rank_key)
    winner_arm: str | None = ranked_completed[0]["name"] if ranked_completed else None

    if not ranked_completed:
        verdict = "NO_COMPLETED_ARMS"
    else:
        win = ranked_completed[0]
        wg = win["gates"]
        wev = win["eval30_v3_2cl"]
        if wg.get("overall_gate_pass") and wg.get("pass_tone_bacc_2class_stretch"):
            verdict = "PASS_STRETCH"
        elif wg.get("overall_gate_pass"):
            verdict = "PASS"
        elif (
            wev.get("tone_bacc_2class") is not None
            and float(wev["tone_bacc_2class"]) > pre_base["tone_bacc_2class"]
            and wev.get("unit_r") is not None
            and float(wev["unit_r"]) > pre_base["unit_r"]
            and (wev.get("cer_pct") is None or float(wev["cer_pct"]) <= float(th["max_cer_pct"]))
        ):
            verdict = "PARTIAL_IMPROVEMENT"
        else:
            verdict = "FAIL"

    # Optional ear-check WAV bundle
    ear_bundle: dict[str, Any] | None = None
    if ear_test_out_dir:
        ear_dir = Path(ear_test_out_dir).resolve()
        ear_dir.mkdir(parents=True, exist_ok=True)
        ear_files: list[dict[str, Any]] = []

        for src_info in arm_wav_sources:
            aname = src_info["name"]
            for k in EXPOSURE_V2_EAR_CHECK_KS:
                v3_src = _find_clip_wav(src_info["v3_wav_dirs"], k)
                if v3_src is not None:
                    dst = ear_dir / f"{aname}_v3_2cl_k{k:03d}.wav"
                    copy_file_atomic(v3_src, dst)
                    ear_files.append({"arm": aname, "source": "eval30_v3_2cl", "k": int(k), "wav": str(dst)})
                ora_src = _find_clip_wav(src_info["ora_wav_dirs"], k)
                if ora_src is not None:
                    dst = ear_dir / f"{aname}_oracle_2cl_k{k:03d}.wav"
                    copy_file_atomic(ora_src, dst)
                    ear_files.append({"arm": aname, "source": "eval30_oracle", "k": int(k), "wav": str(dst)})

            cf_wav_candidates: list[Path] = []
            for cr in src_info["cf_roots"]:
                cp = Path(cr)
                cf_wav_candidates.extend([cp / "counterfactual_wavs", cp / "wavs", cp])
            for mp_id in EAR_TEST_MP_IDS:
                for suffix in ("_orig", "_cf"):
                    fname = f"{mp_id}{suffix}.wav"
                    src = _find_first_file(cf_wav_candidates, fname)
                    if src is not None:
                        dst = ear_dir / f"{aname}_cf_{fname}"
                        copy_file_atomic(src, dst)
                        ear_files.append(
                            {
                                "arm": aname,
                                "source": "cf40",
                                "mp_id": mp_id,
                                "side": suffix.lstrip("_"),
                                "wav": str(dst),
                            }
                        )

        ear_manifest_path = ear_dir / "ear_test_manifest.json"
        write_json_atomic(ear_manifest_path, {"files": ear_files, "created_utc": _utc_now()})
        ear_bundle = {
            "out_dir": str(ear_dir),
            "manifest": str(ear_manifest_path),
            "n_files": len(ear_files),
            "ear_check_ks": list(EXPOSURE_V2_EAR_CHECK_KS),
            "cf_mp_ids": list(EAR_TEST_MP_IDS),
        }

    tagging_stats = _load_json_if_exists(tagging_stats_json)
    cu_ledger = _load_cu_ledger_summary(cu_ledger_json)

    summary: dict[str, Any] = {
        "schema_version": "exposure_v2.1",
        "verdict": verdict,
        "winner_arm": winner_arm,
        "ranked_completed_arms": [a["name"] for a in ranked_completed],
        "gate_thresholds": th,
        "locked_baselines": locked_baselines,
        "arms": arm_results,
        "tagging_stats": tagging_stats,
        "cu_ledger": cu_ledger,
        "ear_test_bundle": ear_bundle,
        "created_utc": _utc_now(),
    }
    if title is not None:
        summary["title"] = title

    write_json_atomic(out_root / f"{prefix}_summary.json", summary)
    write_text_atomic(
        out_root / f"{prefix}_summary.md",
        _format_exposure_v2_markdown(summary, title=title),
    )
    return summary


# ---------------------------------------------------------------------------
# 16. Safetensors Checkpoint Weight-Soup Merging (Linear / SLERP)
# ---------------------------------------------------------------------------
SUPPORTED_MERGE_METHODS: tuple[str, str] = ("linear", "slerp")

SAFE_CHECKPOINT_SIDECARS: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "preprocessor_config.json",
)

_SAFETENSORS_FLOAT_DTYPES: dict[str, np.dtype | None] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": None,  # stored as <u2 with IEEE-754 RNE conversion to/from float32
}

_SAFETENSORS_NON_FLOAT_DTYPES: dict[str, np.dtype] = {
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("|b1"),
}

_SAFETENSORS_ALL_DTYPES: frozenset[str] = frozenset(
    set(_SAFETENSORS_FLOAT_DTYPES.keys()) | set(_SAFETENSORS_NON_FLOAT_DTYPES.keys())
)


def _c_contiguous_array(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Return a C-contiguous NumPy array with `dtype` while preserving 0-D scalar shape `()`."""
    out = np.asarray(arr, dtype=dtype)
    if out.ndim == 0:
        return out
    return np.ascontiguousarray(out, dtype=dtype)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw BF16 bit-patterns (uint16) to IEEE-754 float32."""
    u32 = _c_contiguous_array(u16, np.dtype("<u2")).astype(np.uint32) << np.uint32(16)
    return u32.view(np.dtype("<f4"))


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert IEEE-754 float32 array to BF16 bit-patterns (uint16) using round-to-nearest-even."""
    arr32 = _c_contiguous_array(arr, np.dtype("<f4"))
    u32 = arr32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.dtype("<u2"))
    if np.any(is_nan):
        qnan = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.dtype("<u2"))
        rounded = np.where(is_nan, qnan, rounded).astype(np.dtype("<u2"), copy=False)
    return _c_contiguous_array(rounded, np.dtype("<u2"))


def _read_safetensors_numpy(path: Path) -> tuple[dict[str, tuple[str, np.ndarray]], dict[str, str]]:
    """Read a `.safetensors` file using stdlib + NumPy (CPU fallback when torch/safetensors absent)."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too small: {len(raw)} bytes): {path}")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(f"Invalid safetensors header length ({header_len}) in {path}")
    header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header_obj, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")

    raw_meta = header_obj.pop("__metadata__", None)
    metadata: dict[str, str] = {}
    if isinstance(raw_meta, Mapping):
        metadata = {str(k): str(v) for k, v in raw_meta.items()}

    data_buf = memoryview(raw)[8 + header_len :]
    data_len = len(data_buf)
    tensors: dict[str, tuple[str, np.ndarray]] = {}

    for key, info in header_obj.items():
        if not isinstance(info, Mapping):
            raise ValueError(f"Malformed tensor header entry for key {key!r} in {path}")
        dtype_str = str(info.get("dtype", ""))
        if dtype_str not in _SAFETENSORS_ALL_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for key {key!r} in {path}")
        raw_shape = info.get("shape")
        if not isinstance(raw_shape, list) or not all(isinstance(d, int) and d >= 0 for d in raw_shape):
            raise ValueError(f"Invalid shape {raw_shape!r} for key {key!r} in {path}")
        shape = tuple(int(d) for d in raw_shape)
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) for o in offsets)
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for key {key!r} in {path}")
        begin, end = int(offsets[0]), int(offsets[1])
        if begin < 0 or end < begin or end > data_len:
            raise ValueError(
                f"Out-of-bounds data_offsets [{begin}, {end}] (data_len={data_len}) for key {key!r} in {path}"
            )

        read_dt = (
            np.dtype("<u2")
            if dtype_str == "BF16"
            else (
                _SAFETENSORS_FLOAT_DTYPES[dtype_str]
                if dtype_str in _SAFETENSORS_FLOAT_DTYPES
                else _SAFETENSORS_NON_FLOAT_DTYPES[dtype_str]
            )
        )
        assert read_dt is not None
        numel = math.prod(shape) if shape else 1
        expected_nbytes = numel * read_dt.itemsize
        if end - begin != expected_nbytes:
            raise ValueError(
                f"Byte length mismatch for key {key!r} in {path}: "
                f"expected {expected_nbytes} bytes for {dtype_str}{shape}, got {end - begin}"
            )
        arr = np.frombuffer(data_buf, dtype=read_dt, count=numel, offset=begin).reshape(shape).copy()
        tensors[str(key)] = (dtype_str, arr)

    return tensors, metadata


def _write_safetensors_numpy_atomic(
    path: Path,
    tensors: Mapping[str, tuple[str, np.ndarray]],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically write tensors + metadata to a `.safetensors` file using stdlib + NumPy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        dtype_str, arr = tensors[key]
        if dtype_str not in _SAFETENSORS_ALL_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for key {key!r}")
        write_dt = (
            np.dtype("<u2")
            if dtype_str == "BF16"
            else (
                _SAFETENSORS_FLOAT_DTYPES[dtype_str]
                if dtype_str in _SAFETENSORS_FLOAT_DTYPES
                else _SAFETENSORS_NON_FLOAT_DTYPES[dtype_str]
            )
        )
        assert write_dt is not None
        arr_c = _c_contiguous_array(arr, write_dt)
        raw_bytes = arr_c.tobytes()
        begin = offset
        end = offset + len(raw_bytes)
        header[key] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in arr_c.shape],
            "data_offsets": [begin, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for chunk in chunks:
                if chunk:
                    fh.write(chunk)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _try_import_safetensors_torch() -> tuple[Any, Any, Any] | None:
    try:
        import torch  # type: ignore[import-not-found]
        from safetensors import safe_open  # type: ignore[import-not-found]
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        return torch, safe_open, save_file
    except ImportError:
        return None


def _is_excluded_checkpoint_sidecar(filename: str) -> bool:
    low = filename.lower()
    if any(tok in low for tok in ("optimizer", "scheduler", "random_states")):
        return True
    if low == "train_config.json":
        return True
    if low.endswith((".safetensors", ".pt", ".bin")):
        return True
    return False


def _merge_safetensors_torch(
    st_a: Path,
    st_b: Path,
    out_st: Path,
    *,
    alpha: float,
    method: str,
    torch_mod: Any,
    safe_open_fn: Any,
    save_file_fn: Any,
) -> dict[str, Any]:
    torch_dtype_names = {
        torch_mod.float64: "F64",
        torch_mod.float32: "F32",
        torch_mod.float16: "F16",
        torch_mod.bfloat16: "BF16",
        torch_mod.int64: "I64",
        torch_mod.int32: "I32",
        torch_mod.int16: "I16",
        torch_mod.int8: "I8",
        torch_mod.uint8: "U8",
        torch_mod.bool: "BOOL",
    }

    merged_tensors: dict[str, Any] = {}
    dtypes_seen: set[str] = set()
    n_float = 0
    n_non_float = 0
    n_slerp_fallbacks = 0
    sum_sq_ab = 0.0
    sum_sq_a = 0.0
    sum_sq_b = 0.0
    sum_sq_ma = 0.0
    sum_sq_mb = 0.0
    max_abs_diff_ab = 0.0

    with torch_mod.no_grad():
        with (
            safe_open_fn(str(st_a), framework="pt", device="cpu") as fa,
            safe_open_fn(str(st_b), framework="pt", device="cpu") as fb,
        ):
            keys_a = set(fa.keys())
            keys_b = set(fb.keys())
            if keys_a != keys_b:
                only_a = sorted(keys_a - keys_b)[:5]
                only_b = sorted(keys_b - keys_a)[:5]
                raise ValueError(
                    f"Checkpoint key set mismatch between {st_a} and {st_b}: "
                    f"only_in_a={only_a}, only_in_b={only_b}"
                )

            meta_a = fa.metadata() or {}
            out_metadata = {str(k): str(v) for k, v in meta_a.items()}
            out_metadata["wave2_merge_alpha"] = str(alpha)
            out_metadata["wave2_merge_method"] = str(method)

            for key in sorted(keys_a):
                ta = fa.get_tensor(key)
                tb = fb.get_tensor(key)
                if ta.shape != tb.shape:
                    raise ValueError(
                        f"Tensor shape mismatch for key {key!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}"
                    )
                if ta.dtype != tb.dtype:
                    raise ValueError(
                        f"Tensor dtype mismatch for key {key!r}: {ta.dtype} vs {tb.dtype}"
                    )
                dtypes_seen.add(torch_dtype_names.get(ta.dtype, str(ta.dtype)))

                if not ta.is_floating_point():
                    if not torch_mod.equal(ta, tb):
                        raise ValueError(
                            f"Non-float tensor mismatch for key {key!r} (dtype={ta.dtype})"
                        )
                    merged_tensors[key] = ta.clone().contiguous()
                    n_non_float += 1
                    continue

                n_float += 1
                if not torch_mod.isfinite(ta).all():
                    raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_a for key {key!r}")
                if not torch_mod.isfinite(tb).all():
                    raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_b for key {key!r}")

                a32 = ta.to(dtype=torch_mod.float32)
                b32 = tb.to(dtype=torch_mod.float32)
                if not torch_mod.isfinite(a32).all():
                    raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_a float32 for key {key!r}")
                if not torch_mod.isfinite(b32).all():
                    raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_b float32 for key {key!r}")

                if method == "linear":
                    merged32 = (1.0 - alpha) * a32 + alpha * b32
                else:
                    va = a32.reshape(-1)
                    vb = b32.reshape(-1)
                    norm_a = (
                        float(torch_mod.linalg.vector_norm(va, dtype=torch_mod.float64).item())
                        if va.numel() > 0
                        else 0.0
                    )
                    norm_b = (
                        float(torch_mod.linalg.vector_norm(vb, dtype=torch_mod.float64).item())
                        if vb.numel() > 0
                        else 0.0
                    )
                    if norm_a < 1e-12 or norm_b < 1e-12:
                        n_slerp_fallbacks += 1
                        merged32 = (1.0 - alpha) * a32 + alpha * b32
                    else:
                        ua = va / norm_a
                        ub = vb / norm_b
                        cos_sim = float(torch_mod.dot(ua, ub).item())
                        if not math.isfinite(cos_sim) or abs(cos_sim) > 0.9995:
                            n_slerp_fallbacks += 1
                            merged32 = (1.0 - alpha) * a32 + alpha * b32
                        else:
                            omega = math.acos(max(-1.0, min(1.0, cos_sim)))
                            sin_omega = math.sin(omega)
                            s_a = math.sin((1.0 - alpha) * omega) / sin_omega
                            s_b = math.sin(alpha * omega) / sin_omega
                            target_norm = (1.0 - alpha) * norm_a + alpha * norm_b
                            merged32 = ((s_a * ua + s_b * ub) * target_norm).reshape(a32.shape)

                if not torch_mod.isfinite(merged32).all():
                    raise ValueError(f"Non-finite values (NaN/Inf) in merged output for key {key!r}")

                merged_out = merged32.to(dtype=ta.dtype).contiguous()
                if not torch_mod.isfinite(merged_out).all():
                    raise ValueError(
                        f"Non-finite values (NaN/Inf) in merged output after cast to {ta.dtype} for key {key!r}"
                    )
                m32_eval = merged_out.to(dtype=torch_mod.float32)

                diff_ab = a32 - b32
                sum_sq_ab += float(torch_mod.sum(diff_ab * diff_ab, dtype=torch_mod.float64).item())
                sum_sq_a += float(torch_mod.sum(a32 * a32, dtype=torch_mod.float64).item())
                sum_sq_b += float(torch_mod.sum(b32 * b32, dtype=torch_mod.float64).item())
                if diff_ab.numel() > 0:
                    max_abs_diff_ab = max(max_abs_diff_ab, float(diff_ab.abs().max().item()))
                diff_ma = m32_eval - a32
                diff_mb = m32_eval - b32
                sum_sq_ma += float(torch_mod.sum(diff_ma * diff_ma, dtype=torch_mod.float64).item())
                sum_sq_mb += float(torch_mod.sum(diff_mb * diff_mb, dtype=torch_mod.float64).item())

                merged_tensors[key] = merged_out

    out_st.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = out_st.with_name(f"{out_st.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        save_file_fn(merged_tensors, str(tmp_st), metadata=out_metadata)
        os.replace(tmp_st, out_st)
    except Exception:
        tmp_st.unlink(missing_ok=True)
        raise

    l2_diff_ab = math.sqrt(sum_sq_ab)
    norm_a_total = math.sqrt(sum_sq_a)
    norm_b_total = math.sqrt(sum_sq_b)
    if norm_a_total > 1e-12:
        rel_l2_diff_ab = l2_diff_ab / norm_a_total
    elif norm_b_total > 1e-12:
        rel_l2_diff_ab = l2_diff_ab / norm_b_total
    else:
        rel_l2_diff_ab = 0.0

    return {
        "backend": "safetensors_torch",
        "n_tensors": len(merged_tensors),
        "n_float_tensors": n_float,
        "n_non_float_tensors": n_non_float,
        "n_slerp_fallbacks": n_slerp_fallbacks,
        "dtypes_seen": sorted(dtypes_seen),
        "l2_diff_ab": l2_diff_ab,
        "rel_l2_diff_ab": rel_l2_diff_ab,
        "max_abs_diff_ab": max_abs_diff_ab,
        "l2_diff_merged_vs_a": math.sqrt(sum_sq_ma),
        "l2_diff_merged_vs_b": math.sqrt(sum_sq_mb),
        "safetensors_metadata": out_metadata,
    }


def _merge_safetensors_numpy(
    st_a: Path,
    st_b: Path,
    out_st: Path,
    *,
    alpha: float,
    method: str,
) -> dict[str, Any]:
    tensors_a, meta_a = _read_safetensors_numpy(st_a)
    tensors_b, _meta_b = _read_safetensors_numpy(st_b)

    keys_a = set(tensors_a.keys())
    keys_b = set(tensors_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"Checkpoint key set mismatch between {st_a} and {st_b}: "
            f"only_in_a={only_a}, only_in_b={only_b}"
        )

    out_metadata = {str(k): str(v) for k, v in meta_a.items()}
    out_metadata["wave2_merge_alpha"] = str(alpha)
    out_metadata["wave2_merge_method"] = str(method)

    merged_tensors: dict[str, tuple[str, np.ndarray]] = {}
    dtypes_seen: set[str] = set()
    n_float = 0
    n_non_float = 0
    n_slerp_fallbacks = 0
    sum_sq_ab = 0.0
    sum_sq_a = 0.0
    sum_sq_b = 0.0
    sum_sq_ma = 0.0
    sum_sq_mb = 0.0
    max_abs_diff_ab = 0.0

    w_a32 = np.float32(1.0 - alpha)
    w_b32 = np.float32(alpha)

    for key in sorted(keys_a):
        dt_a, arr_a = tensors_a[key]
        dt_b, arr_b = tensors_b[key]
        if arr_a.shape != arr_b.shape:
            raise ValueError(
                f"Tensor shape mismatch for key {key!r}: {arr_a.shape} vs {arr_b.shape}"
            )
        if dt_a != dt_b:
            raise ValueError(f"Tensor dtype mismatch for key {key!r}: {dt_a} vs {dt_b}")
        dtypes_seen.add(dt_a)

        if dt_a not in _SAFETENSORS_FLOAT_DTYPES:
            if not np.array_equal(arr_a, arr_b):
                raise ValueError(f"Non-float tensor mismatch for key {key!r} (dtype={dt_a})")
            merged_tensors[key] = (dt_a, _c_contiguous_array(arr_a.copy(), _SAFETENSORS_NON_FLOAT_DTYPES[dt_a]))
            n_non_float += 1
            continue

        n_float += 1
        if dt_a == "BF16":
            a32 = _bf16_u16_to_f32(arr_a)
            b32 = _bf16_u16_to_f32(arr_b)
        else:
            if not np.isfinite(arr_a).all():
                raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_a for key {key!r}")
            if not np.isfinite(arr_b).all():
                raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_b for key {key!r}")
            a32 = arr_a.astype(np.float32, copy=False)
            b32 = arr_b.astype(np.float32, copy=False)

        if not np.isfinite(a32).all():
            raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_a float32 for key {key!r}")
        if not np.isfinite(b32).all():
            raise ValueError(f"Non-finite values (NaN/Inf) in ckpt_b float32 for key {key!r}")

        if method == "linear":
            merged32 = (w_a32 * a32 + w_b32 * b32).astype(np.float32, copy=False)
        else:
            va = a32.reshape(-1)
            vb = b32.reshape(-1)
            if va.size == 0:
                norm_a = 0.0
                norm_b = 0.0
            else:
                va64 = va.astype(np.float64)
                vb64 = vb.astype(np.float64)
                norm_a = float(np.linalg.norm(va64))
                norm_b = float(np.linalg.norm(vb64))
            if norm_a < 1e-12 or norm_b < 1e-12:
                n_slerp_fallbacks += 1
                merged32 = (w_a32 * a32 + w_b32 * b32).astype(np.float32, copy=False)
            else:
                ua = (va / np.float32(norm_a)).astype(np.float32, copy=False)
                ub = (vb / np.float32(norm_b)).astype(np.float32, copy=False)
                cos_sim = float(np.dot(ua.astype(np.float64), ub.astype(np.float64)))
                if not math.isfinite(cos_sim) or abs(cos_sim) > 0.9995:
                    n_slerp_fallbacks += 1
                    merged32 = (w_a32 * a32 + w_b32 * b32).astype(np.float32, copy=False)
                else:
                    omega = math.acos(max(-1.0, min(1.0, cos_sim)))
                    sin_omega = math.sin(omega)
                    s_a = np.float32(math.sin((1.0 - alpha) * omega) / sin_omega)
                    s_b = np.float32(math.sin(alpha * omega) / sin_omega)
                    target_norm = np.float32((1.0 - alpha) * norm_a + alpha * norm_b)
                    merged32 = ((s_a * ua + s_b * ub) * target_norm).reshape(a32.shape).astype(
                        np.float32, copy=False
                    )

        if not np.isfinite(merged32).all():
            raise ValueError(f"Non-finite values (NaN/Inf) in merged output for key {key!r}")

        if dt_a == "BF16":
            merged_out = _f32_to_bf16_u16(merged32)
            m32_eval = _bf16_u16_to_f32(merged_out)
            merged_out_c = _c_contiguous_array(merged_out, np.dtype("<u2"))
        elif dt_a == "F16":
            merged_out_c = _c_contiguous_array(merged32, np.dtype("<f2"))
            m32_eval = merged_out_c.astype(np.float32)
        elif dt_a == "F32":
            merged_out_c = _c_contiguous_array(merged32, np.dtype("<f4"))
            m32_eval = merged_out_c
        else:  # F64
            merged_out_c = _c_contiguous_array(merged32, np.dtype("<f8"))
            m32_eval = merged_out_c.astype(np.float32)

        if not np.isfinite(m32_eval).all():
            raise ValueError(
                f"Non-finite values (NaN/Inf) in merged output after cast to {dt_a} for key {key!r}"
            )

        diff_ab = a32.astype(np.float64) - b32.astype(np.float64)
        sum_sq_ab += float(np.sum(diff_ab * diff_ab))
        sum_sq_a += float(np.sum(a32.astype(np.float64) ** 2))
        sum_sq_b += float(np.sum(b32.astype(np.float64) ** 2))
        if diff_ab.size > 0:
            max_abs_diff_ab = max(max_abs_diff_ab, float(np.max(np.abs(diff_ab))))
        diff_ma = m32_eval.astype(np.float64) - a32.astype(np.float64)
        diff_mb = m32_eval.astype(np.float64) - b32.astype(np.float64)
        sum_sq_ma += float(np.sum(diff_ma * diff_ma))
        sum_sq_mb += float(np.sum(diff_mb * diff_mb))

        merged_tensors[key] = (dt_a, merged_out_c)

    _write_safetensors_numpy_atomic(out_st, merged_tensors, out_metadata)

    l2_diff_ab = math.sqrt(sum_sq_ab)
    norm_a_total = math.sqrt(sum_sq_a)
    norm_b_total = math.sqrt(sum_sq_b)
    if norm_a_total > 1e-12:
        rel_l2_diff_ab = l2_diff_ab / norm_a_total
    elif norm_b_total > 1e-12:
        rel_l2_diff_ab = l2_diff_ab / norm_b_total
    else:
        rel_l2_diff_ab = 0.0

    return {
        "backend": "numpy_fallback",
        "n_tensors": len(merged_tensors),
        "n_float_tensors": n_float,
        "n_non_float_tensors": n_non_float,
        "n_slerp_fallbacks": n_slerp_fallbacks,
        "dtypes_seen": sorted(dtypes_seen),
        "l2_diff_ab": l2_diff_ab,
        "rel_l2_diff_ab": rel_l2_diff_ab,
        "max_abs_diff_ab": max_abs_diff_ab,
        "l2_diff_merged_vs_a": math.sqrt(sum_sq_ma),
        "l2_diff_merged_vs_b": math.sqrt(sum_sq_mb),
        "safetensors_metadata": out_metadata,
    }


def merge_safetensors_checkpoints(
    ckpt_a: Path | str,
    ckpt_b: Path | str,
    out_dir: Path | str,
    *,
    alpha: float = 0.5,
    method: str = "linear",
    verify_config_match: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Interpolate `(1 - alpha) * A + alpha * B` across two `.safetensors` checkpoints.

    Supports `"linear"` and `"slerp"` interpolation in float32 with strict key/shape/dtype,
    non-float equality, and finiteness checks. Uses `safetensors` + `torch` when importable,
    falling back transparently to a stdlib+NumPy `.safetensors` reader/writer on CPU.
    """
    if isinstance(alpha, bool):
        raise ValueError(f"alpha must be a finite float in [0.0, 1.0], got bool {alpha!r}")
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be a finite float in [0.0, 1.0], got {alpha!r}") from exc
    if not math.isfinite(alpha_f) or not (0.0 <= alpha_f <= 1.0):
        raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {alpha!r}")
    if method not in SUPPORTED_MERGE_METHODS:
        raise ValueError(f"Unsupported merge method {method!r}; expected one of {SUPPORTED_MERGE_METHODS}")

    ckpt_a_dir = Path(ckpt_a)
    ckpt_b_dir = Path(ckpt_b)
    out_p = Path(out_dir)

    st_a = ckpt_a_dir / "model.safetensors"
    st_b = ckpt_b_dir / "model.safetensors"
    if not st_a.is_file():
        raise FileNotFoundError(f"Missing checkpoint A weights: {st_a}")
    if not st_b.is_file():
        raise FileNotFoundError(f"Missing checkpoint B weights: {st_b}")

    out_st = out_p / "model.safetensors"
    if out_st.exists() and not overwrite:
        raise FileExistsError(
            f"Merged checkpoint already exists (pass overwrite=True to replace): {out_st}"
        )

    config_verified = False
    if verify_config_match:
        cfg_a_path = ckpt_a_dir / "config.json"
        cfg_b_path = ckpt_b_dir / "config.json"
        if cfg_a_path.is_file() and cfg_b_path.is_file():
            cfg_a = json.loads(cfg_a_path.read_text(encoding="utf-8"))
            cfg_b = json.loads(cfg_b_path.read_text(encoding="utf-8"))
            if cfg_a != cfg_b:
                raise ValueError(
                    f"config.json mismatch between {cfg_a_path} and {cfg_b_path} "
                    f"(pass verify_config_match=False to override)"
                )
            config_verified = True

    st_torch = _try_import_safetensors_torch()
    if st_torch is not None:
        torch_mod, safe_open_fn, save_file_fn = st_torch
        diag = _merge_safetensors_torch(
            st_a,
            st_b,
            out_st,
            alpha=alpha_f,
            method=method,
            torch_mod=torch_mod,
            safe_open_fn=safe_open_fn,
            save_file_fn=save_file_fn,
        )
    else:
        diag = _merge_safetensors_numpy(
            st_a,
            st_b,
            out_st,
            alpha=alpha_f,
            method=method,
        )

    copied_sidecars: list[str] = []
    for fname in SAFE_CHECKPOINT_SIDECARS:
        if _is_excluded_checkpoint_sidecar(fname):
            continue
        src = ckpt_a_dir / fname
        if src.is_file():
            copy_file_atomic(src, out_p / fname)
            copied_sidecars.append(fname)

    meta_path = out_p / "merge_metadata.json"
    result: dict[str, Any] = {
        "schema_version": "wave2_merge.1",
        "ckpt_a": str(ckpt_a_dir.resolve()),
        "ckpt_b": str(ckpt_b_dir.resolve()),
        "out_dir": str(out_p.resolve()),
        "out_safetensors": str(out_st.resolve()),
        "merge_metadata_json": str(meta_path.resolve()),
        "alpha": alpha_f,
        "method": method,
        "verify_config_match": bool(verify_config_match),
        "config_verified": config_verified,
        "copied_sidecars": copied_sidecars,
        **diag,
        "created_utc": _utc_now(),
    }
    write_json_atomic(meta_path, result)
    return result


def _cmd_extract_oracle_tones(args: argparse.Namespace) -> int:
    ref_text = args.ref_text
    if args.ref_text_file:
        ref_text = Path(args.ref_text_file).read_text(encoding="utf-8").strip()
    res = extract_oracle_tones_for_eval(
        calibration_bundle=args.calibration_bundle,
        sentences=args.sentences,
        real_parquet=args.real_parquet,
        out_json=args.out_json,
        tone_style=args.tone_style,
        ref_wav=args.ref_wav,
        ref_text=ref_text,
        out_ref_txt=args.out_ref_txt,
        aligner_backend=args.aligner_backend,
        aligner_model=args.aligner_model,
        afrihubert_model=args.afrihubert_model,
        use_afrihubert_backbone=args.use_afrihubert_backbone,
        wiktionary_json=args.wiktionary_json,
        device=args.device,
    )
    print(json.dumps({"out_json": str(args.out_json), "n_records": res["n_sentences"]}, indent=2), flush=True)
    return 0


def _cmd_synth_eval30(args: argparse.Namespace) -> int:
    ref_text = args.ref_text
    if args.ref_txt:
        ref_text = Path(args.ref_txt).read_text(encoding="utf-8").strip()
    only_ks = None
    if args.only_ks:
        only_ks = [int(k.strip()) for k in args.only_ks.split(",") if k.strip()]
    inf_cfg = resolve_production_inference_args(args)
    res = run_eval30_synth(
        backbone=args.backbone,
        mode=args.mode,
        ckpt_dir=args.ckpt_dir,
        prompts_json=args.prompts_json,
        out_dir=args.out_dir,
        base_model=args.base_model,
        ref_wav=args.ref_wav,
        ref_txt=args.ref_txt,
        ref_text=ref_text,
        tone_style=args.tone_style,
        device=args.device,
        seed=args.seed,
        force=args.force,
        use_g2p=args.use_g2p,
        g2p_backend=args.g2p_backend,
        only_ks=only_ks,
        speed=args.speed,
        preprocess_prompt=not args.no_preprocess_prompt,
        strip_downstep=args.strip_downstep,
        unicode_form=args.unicode_form,
        skip_trim=args.skip_trim,
        duration_mode=inf_cfg["duration_mode"],
        min_duration_s=inf_cfg["min_duration_s"],
        auto_split_ref=inf_cfg["auto_split_ref"],
    )
    print(json.dumps({"out_dir": str(args.out_dir), "n_synthesized": res["n_synthesized"]}, indent=2), flush=True)
    return 0


def _cmd_summarize_probe(args: argparse.Namespace) -> int:
    res = summarize_oracle_probe(
        out_dir=args.out_dir,
        zs_cf_report=args.zs_cf_report,
        sft_cf_report=args.sft_cf_report,
        sft_mid_cf_report=args.sft_mid_cf_report,
        oracle_eval_v2=args.oracle_eval_v2,
        oracle_legacy_gate=args.oracle_legacy_gate,
        byt5_eval_v2=args.byt5_eval_v2,
        byt5_legacy_gate=args.byt5_legacy_gate,
        sft_cf_wav_dir=args.sft_cf_wav_dir,
        oracle_wav_dir=args.oracle_wav_dir,
        ear_test_out_dir=args.ear_test_out_dir,
    )
    print(json.dumps({"out_dir": str(args.out_dir), "verdict": res["verdict"]}, indent=2), flush=True)
    return 0


def _cmd_eval_kill_gate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "counterfactual_synth_manifest.json"

    if args.phase in ("synth", "all"):
        assert_no_tone_stripping_g2p(use_g2p=args.use_g2p, g2p_backend=args.g2p_backend)
        if not args.counterfactual_prompts:
            raise SystemExit("error: --phase synth/all requires --counterfactual-prompts")
        if not args.ckpt_dir:
            raise SystemExit("error: --phase synth/all requires --ckpt-dir")
        cf_doc = json.loads(Path(args.counterfactual_prompts).read_text(encoding="utf-8"))
        pairs = cf_doc["pairs"] if isinstance(cf_doc, dict) else cf_doc
        if args.only_ids:
            only_ids_set = set(s.strip() for s in args.only_ids.split(",") if s.strip())
            pairs = [p for p in pairs if str(p.get("id", "")) in only_ids_set]
        inf_cfg = resolve_production_inference_args(args)
        eff_ref_wav = args.ref_wav
        ref_txt = Path(args.ref_txt).read_text(encoding="utf-8").strip() if args.ref_txt else args.ref_text
        if inf_cfg["auto_split_ref"] and eff_ref_wav and ref_txt:
            ref_target_dbfs = VOXCPM2_TARGET_DBFS if args.backbone == "voxcpm2" else OMNIVOICE_REF_TARGET_DBFS
            split_res = ensure_single_sentence_ref(
                eff_ref_wav,
                ref_txt,
                out_dir / "_ref_1sent",
                target_rms_dbfs=ref_target_dbfs,
            )
            eff_ref_wav = split_res["ref_wav"]
            ref_txt = split_res["ref_text"]
        telemetry: list[dict[str, Any]] = []
        synth_fn, cleanup = _create_backbone_synthesizer(
            backbone=args.backbone,
            ckpt_dir=args.ckpt_dir,
            mode=args.mode,
            base_ckpt_dir=args.base_model,
            ref_wav=eff_ref_wav,
            ref_text=ref_txt,
            device=args.device,
            seed=args.seed,
            tone_style=args.tone_style,
            work_dir=out_dir / "refs",
            speed=args.speed,
            preprocess_prompt=not args.no_preprocess_prompt,
            strip_downstep=args.strip_downstep,
            unicode_form=args.unicode_form,
            skip_trim=args.skip_trim,
            duration_mode=inf_cfg["duration_mode"],
            min_duration_s=inf_cfg["min_duration_s"],
            telemetry_out=telemetry,
        )
        try:
            synth_manifest = run_counterfactual_synth(
                pairs,
                out_dir=out_dir,
                synth_fn=synth_fn,
                seed=args.seed,
                tone_style=args.tone_style,
                force=bool(args.force),
                telemetry_out=telemetry,
            )
        finally:
            cleanup()
        if args.phase == "synth":
            print(
                json.dumps(
                    {
                        "phase": "synth",
                        "n_pairs": synth_manifest["n_pairs"],
                        "manifest": str(manifest_path),
                    },
                    indent=2,
                ),
                flush=True,
            )
            return 0
    else:
        synth_manifest = json.loads(
            Path(args.synth_manifest or manifest_path).read_text(encoding="utf-8")
        )

    eval_v2_summary = (
        json.loads(Path(args.eval_v2_summary).read_text(encoding="utf-8"))
        if args.eval_v2_summary
        else None
    )
    thresholds = {
        "min_signed_delta_f0_st": args.min_signed_delta_st,
        "min_flip_accuracy": args.min_flip_acc,
        "min_eval_v2_unit_r": args.min_unit_r,
        "min_eval_v2_tone_bacc_2class": args.min_tone_bacc_2class,
        "max_cer_pct": args.max_cer_pct,
    }
    report = run_counterfactual_score(
        synth_manifest,
        out_dir=out_dir,
        eval_v2_summary=eval_v2_summary,
        cer_pct=args.cer_pct,
        thresholds=thresholds,
        adaptive=not bool(args.no_adaptive),
    )
    print("\n" + format_kill_gate_markdown(report), flush=True)
    return 0 if report["pass"] else 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. install-py313-patch
    p_py = sub.add_parser("install-py313-patch", help="Install Py3.13 torchaudio.load -> soundfile hook")
    p_py.add_argument("--venv-python", default=None)
    p_py.add_argument("--site-packages-dir", default=None)

    # 2. validate-data
    p_val = sub.add_parser("validate-data", help="Enforce 100%%-consistency law on manifests/prompts")
    p_val.add_argument("--train-jsonl", default=None)
    p_val.add_argument("--prompts", default=None)
    p_val.add_argument("--tone-style", choices=("auto", "unicode", "ascii"), default="auto")
    p_val.add_argument("--min-tbu-coverage", type=float, default=0.85)
    p_val.add_argument("--strict-all-tbus", action="store_true")
    p_val.add_argument("--use-g2p", action="store_true")
    p_val.add_argument("--g2p-backend", default=None)
    p_val.add_argument("--out-json", default=None)

    # 3. check-tokenizer
    p_tok = sub.add_parser("check-tokenizer", help="Audit tokenizer coverage of toned Twi characters")
    p_tok.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    p_tok.add_argument("--model", required=True)
    p_tok.add_argument("--subfolder", default=None)
    p_tok.add_argument("--preferred-style", choices=("auto", "unicode", "ascii"), default="auto")
    p_tok.add_argument("--out-json", default=None)

    # 4. prepare-data
    p_prep = sub.add_parser("prepare-data", help="Validate & prepare 100%%-toned manifests for a backbone")
    p_prep.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    p_prep.add_argument("--train-jsonl", required=True)
    p_prep.add_argument("--val-jsonl", default=None)
    p_prep.add_argument("--out-dir", required=True)
    p_prep.add_argument("--tone-style", choices=SUPPORTED_TONE_STYLES, default="unicode")
    p_prep.add_argument("--min-tbu-coverage", type=float, default=0.85)
    p_prep.add_argument("--strict-all-tbus", action="store_true")
    p_prep.add_argument("--exclude-ids", default=",".join(DEFAULT_EXCLUDED_SPEAKER_UTT_IDS))
    p_prep.add_argument("--val-fraction", type=float, default=0.05)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--normalize-audio", action="store_true")
    p_prep.add_argument("--target-sr", type=int, default=None)
    p_prep.add_argument("--target-rms-dbfs", type=float, default=None)
    p_prep.add_argument("--use-g2p", action="store_true")
    p_prep.add_argument("--g2p-backend", default=None)
    p_prep.add_argument("--sources", default=None, help="Comma-separated source filter (e.g. waxal_twi)")
    p_prep.add_argument("--rehydrate-waxal-dir", default=None, help="Directory to rehydrate waxal_twi audio from parquets")
    p_prep.add_argument("--require-existing-audio", action="store_true", help="Fail fast if any audio file is missing")

    # 5. build-train-config
    p_cfg = sub.add_parser("build-train-config", help="Emit validated OmniVoice JSON or VoxCPM2 YAML config")
    p_cfg.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    p_cfg.add_argument("--mode", choices=TRAIN_MODES, default="lora")
    p_cfg.add_argument("--init-model", required=True)
    p_cfg.add_argument("--out", required=True)
    p_cfg.add_argument("--tone-style", choices=SUPPORTED_TONE_STYLES, default="unicode")
    p_cfg.add_argument("--steps", type=int, default=None)
    p_cfg.add_argument("--lr", type=float, default=None)
    p_cfg.add_argument("--eval-steps", type=int, default=None)
    p_cfg.add_argument("--save-steps", type=int, default=None)
    p_cfg.add_argument("--keep-last-n", type=int, default=None)
    p_cfg.add_argument("--lora-r", type=int, default=None)
    p_cfg.add_argument("--lora-alpha", type=int, default=None)
    p_cfg.add_argument("--no-lora-proj", action="store_true")
    p_cfg.add_argument("--seed", type=int, default=42)
    p_cfg.add_argument("--resume-from", default=None)
    p_cfg.add_argument("--train-manifest", default=None)
    p_cfg.add_argument("--val-manifest", default=None)
    p_cfg.add_argument("--save-path", default=None)
    p_cfg.add_argument("--hf-model-id", default=None)
    p_cfg.add_argument("--sample-rate", type=int, default=None)
    p_cfg.add_argument("--target-rms-dbfs", type=float, default=None)
    p_cfg.add_argument("--use-g2p", action="store_true")
    p_cfg.add_argument("--g2p-backend", default=None)

    # 6. train
    p_tr = sub.add_parser("train", help="Resume-safe training with 30-min Drive backups & CU watchdog")
    p_tr.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    p_tr.add_argument("--mode", choices=TRAIN_MODES, default="lora")
    p_tr.add_argument("--train-config", required=True)
    p_tr.add_argument("--data-config", default=None)
    p_tr.add_argument("--upstream-script", default=None)
    p_tr.add_argument("--train-jsonl", default=None, help="Optional JSONL to preflight-check for 100%% tone consistency")
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--drive-out-dir", default=None)
    p_tr.add_argument("--venv-python", default=None)
    p_tr.add_argument("--tone-style", choices=("auto", "unicode", "ascii"), default="auto")
    p_tr.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    p_tr.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    p_tr.add_argument("--prior-cu", type=float, default=0.0)
    p_tr.add_argument("--backup-interval-minutes", type=float, default=DEFAULT_BACKUP_INTERVAL_MINUTES)
    p_tr.add_argument("--use-g2p", action="store_true")
    p_tr.add_argument("--g2p-backend", default=None)

    # 7. build-counterfactual-prompts
    p_cf = sub.add_parser("build-counterfactual-prompts", help="Generate H<->L counterfactual pairs from minimal_pairs_40.json")
    p_cf.add_argument("--minimal-pairs", default=str(DEFAULT_MINIMAL_PAIRS))
    p_cf.add_argument("--diacritized-prompts", default=None, help="Step 2.2 diacritized sentences mapping id -> toned_text")
    p_cf.add_argument("--tone-style", choices=SUPPORTED_TONE_STYLES, default="unicode")
    p_cf.add_argument("--min-tbu-coverage", type=float, default=0.85)
    p_cf.add_argument("--out", required=True)

    # 8. eval-kill-gate
    p_kg = sub.add_parser("eval-kill-gate", help="Run Kill-Gate 2.3 (Counterfactual Tone-Swap + Eval v2)")
    p_kg.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    p_kg.add_argument("--phase", choices=("synth", "score", "all"), default="all")
    p_kg.add_argument("--out-dir", required=True)
    p_kg.add_argument("--counterfactual-prompts", default=None)
    p_kg.add_argument("--synth-manifest", default=None)
    p_kg.add_argument("--ckpt-dir", default=None)
    p_kg.add_argument("--base-model", default=None)
    p_kg.add_argument("--mode", choices=SYNTH_MODES, default="lora")
    p_kg.add_argument("--ref-wav", default=None)
    p_kg.add_argument("--ref-txt", default=None)
    p_kg.add_argument("--ref-text", default=None)
    p_kg.add_argument("--tone-style", choices=("auto", "unicode", "ascii"), default="unicode")
    p_kg.add_argument("--device", default="cuda")
    p_kg.add_argument("--seed", type=int, default=42)
    p_kg.add_argument("--force", action="store_true")
    p_kg.add_argument("--eval-v2-summary", default=None)
    p_kg.add_argument("--cer-pct", type=float, default=None)
    p_kg.add_argument("--min-signed-delta-st", type=float, default=KILL_GATE_DEFAULTS["min_signed_delta_f0_st"])
    p_kg.add_argument("--min-flip-acc", type=float, default=KILL_GATE_DEFAULTS["min_flip_accuracy"])
    p_kg.add_argument("--min-unit-r", type=float, default=KILL_GATE_DEFAULTS["min_eval_v2_unit_r"])
    p_kg.add_argument("--min-tone-bacc-2class", type=float, default=KILL_GATE_DEFAULTS["min_eval_v2_tone_bacc_2class"])
    p_kg.add_argument("--max-cer-pct", type=float, default=KILL_GATE_DEFAULTS["max_cer_pct"])
    p_kg.add_argument("--no-adaptive", action="store_true")
    p_kg.add_argument("--use-g2p", action="store_true")
    p_kg.add_argument("--g2p-backend", default=None)
    p_kg.add_argument("--only-ids", default=None, help="Comma-separated pair IDs for fast Stage A subsets")
    p_kg.add_argument("--speed", type=float, default=1.0)
    p_kg.add_argument("--no-preprocess-prompt", action="store_true")
    p_kg.add_argument("--strip-downstep", action="store_true")
    p_kg.add_argument("--unicode-form", choices=("preserve", "nfc", "nfd"), default="preserve")
    p_kg.add_argument("--skip-trim", action="store_true")
    p_kg.add_argument("--duration-mode", choices=SUPPORTED_DURATION_MODES, default=None)
    p_kg.add_argument("--min-duration-s", type=float, default=None)
    p_kg.add_argument("--auto-split-ref", action="store_true", default=None)
    p_kg.add_argument("--no-auto-split-ref", dest="auto_split_ref", action="store_false")
    p_kg.add_argument("--production-defaults", action="store_true")

    # 9. extract-oracle-tones
    p_eo = sub.add_parser(
        "extract-oracle-tones",
        help="Extract oracle surface tones for Eval-30 real clips (+ optional ref WAV)",
    )
    p_eo.add_argument("--calibration-bundle", required=True)
    p_eo.add_argument("--sentences", default=str(DEFAULT_EVAL_SENTENCES))
    p_eo.add_argument("--real-parquet", required=True)
    p_eo.add_argument("--out-json", required=True)
    p_eo.add_argument("--tone-style", choices=SUPPORTED_TONE_STYLES, default="unicode")
    p_eo.add_argument("--ref-wav", default=None)
    p_eo.add_argument("--ref-text", default=None)
    p_eo.add_argument("--ref-text-file", default=None)
    p_eo.add_argument("--out-ref-txt", default=None)
    p_eo.add_argument("--aligner-backend", choices=("mms", "intensity"), default="mms")
    p_eo.add_argument("--aligner-model", default="MahmoudAshraf/mms-300m-1130-forced-aligner")
    p_eo.add_argument("--afrihubert-model", default="ajesujoba/AfriHuBERT")
    p_eo.add_argument("--use-afrihubert-backbone", action="store_true")
    p_eo.add_argument(
        "--wiktionary-json",
        default=str(REPO_ROOT / "results/stage3_tone_distill/wiktionary_akan_tones.json"),
    )
    p_eo.add_argument("--device", default="cuda")

    # 10. synth-eval30
    p_se = sub.add_parser(
        "synth-eval30",
        help="Synthesize Eval-30 toned prompts as {k:03d}.wav (resume-safe)",
    )
    p_se.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    p_se.add_argument("--mode", choices=SYNTH_MODES, default="full_sft")
    p_se.add_argument("--ckpt-dir", required=True)
    p_se.add_argument("--base-model", default=None)
    p_se.add_argument("--prompts-json", required=True)
    p_se.add_argument("--out-dir", required=True)
    p_se.add_argument("--ref-wav", default=None)
    p_se.add_argument("--ref-txt", default=None)
    p_se.add_argument("--ref-text", default=None)
    p_se.add_argument("--tone-style", choices=("auto", "unicode", "ascii"), default="unicode")
    p_se.add_argument("--device", default="cuda")
    p_se.add_argument("--seed", type=int, default=42)
    p_se.add_argument("--force", action="store_true")
    p_se.add_argument("--use-g2p", action="store_true")
    p_se.add_argument("--g2p-backend", default=None)
    p_se.add_argument("--only-ks", default=None, help="Comma-separated k values for fast Stage A subsets")
    p_se.add_argument("--speed", type=float, default=1.0)
    p_se.add_argument("--no-preprocess-prompt", action="store_true")
    p_se.add_argument("--strip-downstep", action="store_true")
    p_se.add_argument("--unicode-form", choices=("preserve", "nfc", "nfd"), default="preserve")
    p_se.add_argument("--skip-trim", action="store_true")
    p_se.add_argument("--duration-mode", choices=SUPPORTED_DURATION_MODES, default=None)
    p_se.add_argument("--min-duration-s", type=float, default=None)
    p_se.add_argument("--auto-split-ref", action="store_true", default=None)
    p_se.add_argument("--no-auto-split-ref", dest="auto_split_ref", action="store_false")
    p_se.add_argument("--production-defaults", action="store_true")

    # 11. summarize-probe
    p_sp = sub.add_parser(
        "summarize-probe",
        help="Summarize Step 2.3 Capped Oracle-Tone Probe results & ear-test bundle",
    )
    p_sp.add_argument("--out-dir", required=True)
    p_sp.add_argument("--zs-cf-report", default=None)
    p_sp.add_argument("--sft-cf-report", default=None)
    p_sp.add_argument("--sft-mid-cf-report", default=None)
    p_sp.add_argument("--oracle-eval-v2", default=None)
    p_sp.add_argument("--oracle-legacy-gate", default=None)
    p_sp.add_argument("--byt5-eval-v2", default=None)
    p_sp.add_argument("--byt5-legacy-gate", default=None)
    p_sp.add_argument("--sft-cf-wav-dir", default=None)
    p_sp.add_argument("--oracle-wav-dir", default=None)
    p_sp.add_argument("--ear-test-out-dir", default=None)

    # 12. split-ref-sentence
    p_srs = sub.add_parser(
        "split-ref-sentence",
        help="Split multi-sentence ref text at first sentence boundary",
    )
    p_srs.add_argument("--ref-wav", required=True)
    p_srs.add_argument("--ref-text", default=None)
    p_srs.add_argument("--ref-txt", default=None, help="UTF-8 text file containing reference transcript")
    p_srs.add_argument("--out-wav", required=True)
    p_srs.add_argument("--out-txt", required=True)
    p_srs.add_argument("--target-rms-dbfs", type=float, default=-20.0)

    # 13. extract-backup-ckpt
    p_ebc = sub.add_parser(
        "extract-backup-ckpt",
        help="Extract weights/configs from a backup checkpoint tar (safe, atomic)",
    )
    p_ebc.add_argument("--tar-path", required=True)
    p_ebc.add_argument("--out-dir", required=True)
    p_ebc.add_argument("--checkpoint-name", default="non_latest")

    # 14. summarize-cer-diag
    p_scd = sub.add_parser(
        "summarize-cer-diag",
        help="Aggregate CER & truncation diagnostic outputs across arms",
    )
    p_scd.add_argument("--arms-json", required=True, help="JSON file with list of arm dicts {name, out_dir, zero_shot}")
    p_scd.add_argument("--out-dir", required=True)

    # 15. export-shard-texts
    p_est = sub.add_parser(
        "export-shard-texts",
        help="Export untoned texts from cached OmniVoice Higgs token shard JSONLs",
    )
    p_est.add_argument("--tokens-dir", required=True, help="Directory with train/ and dev/ Higgs token shards")
    p_est.add_argument("--out-jsonl", required=True, help="Output JSONL path for untoned shard rows")

    # 16. rewrite-token-shards
    p_rts = sub.add_parser(
        "rewrite-token-shards",
        help="Rewrite token shard JSONLs into pure 2-class oracle & v3 manifests + OmniVoice data configs",
    )
    p_rts.add_argument("--tokens-dir", required=True, help="Directory with train/ and dev/ Higgs token shards")
    p_rts.add_argument("--v3-predictions-jsonl", required=True, help="Step 2.2 v3 2-class predictions JSONL")
    p_rts.add_argument("--tone-style", choices=SUPPORTED_TONE_STYLES, default="unicode")
    p_rts.add_argument(
        "--step21-meta-jsonl",
        dest="step21_meta_jsonls",
        action="append",
        default=None,
        help="Optional Step 2.1 metadata JSONL(s) for id -> speaker_id DER breakdown (repeatable)",
    )
    p_rts.add_argument("--out-stats-json", default=None, help="Optional path for exposure_tagging_stats.json")

    # 17. summarize-exposure-v2
    p_sev = sub.add_parser(
        "summarize-exposure-v2",
        help="Aggregate Step 2.3 v2 Exposure-Bias TTS retrain arms & select winner",
    )
    p_sev.add_argument("--arms-json", required=True, help="JSON file with list of arm dicts (or {'arms': [...]})")
    p_sev.add_argument("--out-dir", required=True, help="Output directory for <prefix>_summary.{json,md}")
    p_sev.add_argument("--tagging-stats-json", default=None, help="Optional exposure_tagging_stats.json")
    p_sev.add_argument("--cu-ledger-json", default=None, help="Optional cu_ledger.json")
    p_sev.add_argument("--ear-test-out-dir", default=None, help="Optional directory to collect matched ear-check WAVs")
    p_sev.add_argument("--summary-prefix", default="exposure_v2", help="Output filename prefix (<prefix>_summary.{json,md})")
    p_sev.add_argument("--title", default=None, help="Optional Markdown H1 title override")
    p_sev.add_argument(
        "--include-v2-arm-baselines",
        action="store_true",
        help="Include Step 2.3 v2 Arm A/B locked baselines and deltas",
    )

    # 18. merge-checkpoints
    p_mc = sub.add_parser(
        "merge-checkpoints",
        help="Merge two safetensors checkpoints via linear or SLERP weight soup",
    )
    p_mc.add_argument("--ckpt-a", required=True, help="Path to checkpoint A directory (with model.safetensors)")
    p_mc.add_argument("--ckpt-b", required=True, help="Path to checkpoint B directory (with model.safetensors)")
    p_mc.add_argument("--out-dir", required=True, help="Output directory for merged checkpoint")
    p_mc.add_argument("--alpha", type=float, default=0.5, help="Interpolation weight for ckpt_b in [0.0, 1.0]")
    p_mc.add_argument("--method", choices=SUPPORTED_MERGE_METHODS, default="linear", help="Merge method (linear or slerp)")
    p_mc.add_argument("--no-verify-config", action="store_true", help="Skip config.json equality check")
    p_mc.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing merged model.safetensors")

    return ap


def _cmd_split_ref_sentence(args: argparse.Namespace) -> int:
    ref_text = args.ref_text
    if args.ref_txt:
        ref_text = Path(args.ref_txt).read_text(encoding="utf-8").strip()
    if not ref_text:
        raise SystemExit("error: split-ref-sentence requires --ref-text or --ref-txt")
    res = split_ref_first_sentence(
        ref_wav=args.ref_wav,
        ref_text=ref_text,
        out_wav=args.out_wav,
        out_txt=args.out_txt,
        target_rms_dbfs=args.target_rms_dbfs,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


def _cmd_extract_backup_ckpt(args: argparse.Namespace) -> int:
    res = extract_checkpoint_weights_from_tar(
        tar_path=args.tar_path,
        out_dir=args.out_dir,
        checkpoint_name=args.checkpoint_name,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


def _cmd_summarize_cer_diag(args: argparse.Namespace) -> int:
    arms = json.loads(Path(args.arms_json).read_text(encoding="utf-8"))
    res = summarize_cer_diagnostic(arms, out_dir=args.out_dir)
    print(json.dumps({"out_dir": str(args.out_dir), "top_arms": res["top_arms"]}, indent=2), flush=True)
    return 0


def _cmd_export_shard_texts(args: argparse.Namespace) -> int:
    res = export_token_shard_untoned_rows(
        tokens_dir=args.tokens_dir,
        out_jsonl=args.out_jsonl,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


def _cmd_rewrite_token_shards(args: argparse.Namespace) -> int:
    res = rewrite_token_shards_for_exposure(
        tokens_dir=args.tokens_dir,
        v3_predictions_jsonl=args.v3_predictions_jsonl,
        tone_style=args.tone_style,
        step21_meta_jsonls=args.step21_meta_jsonls,
        out_stats_json=args.out_stats_json,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


def _cmd_summarize_exposure_v2(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.arms_json).read_text(encoding="utf-8"))
    arms = raw["arms"] if isinstance(raw, Mapping) and isinstance(raw.get("arms"), list) else raw
    res = summarize_exposure_v2(
        arms,
        out_dir=args.out_dir,
        tagging_stats_json=args.tagging_stats_json,
        cu_ledger_json=args.cu_ledger_json,
        ear_test_out_dir=args.ear_test_out_dir,
        summary_prefix=args.summary_prefix,
        title=args.title,
        include_v2_arm_baselines=bool(args.include_v2_arm_baselines),
    )
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "summary_prefix": args.summary_prefix,
                "winner_arm": res["winner_arm"],
                "verdict": res["verdict"],
                "n_arms": len(res["arms"]),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def _cmd_merge_checkpoints(args: argparse.Namespace) -> int:
    res = merge_safetensors_checkpoints(
        args.ckpt_a,
        args.ckpt_b,
        args.out_dir,
        alpha=args.alpha,
        method=args.method,
        verify_config_match=not args.no_verify_config,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(_json_safe(res), indent=2, ensure_ascii=False), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "install-py313-patch": _cmd_install_py313_patch,
        "validate-data": _cmd_validate_data,
        "check-tokenizer": _cmd_check_tokenizer,
        "prepare-data": _cmd_prepare_data,
        "build-train-config": _cmd_build_train_config,
        "train": _cmd_train,
        "build-counterfactual-prompts": _cmd_build_counterfactual_prompts,
        "eval-kill-gate": _cmd_eval_kill_gate,
        "extract-oracle-tones": _cmd_extract_oracle_tones,
        "synth-eval30": _cmd_synth_eval30,
        "summarize-probe": _cmd_summarize_probe,
        "split-ref-sentence": _cmd_split_ref_sentence,
        "extract-backup-ckpt": _cmd_extract_backup_ckpt,
        "summarize-cer-diag": _cmd_summarize_cer_diag,
        "export-shard-texts": _cmd_export_shard_texts,
        "rewrite-token-shards": _cmd_rewrite_token_shards,
        "summarize-exposure-v2": _cmd_summarize_exposure_v2,
        "merge-checkpoints": _cmd_merge_checkpoints,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
