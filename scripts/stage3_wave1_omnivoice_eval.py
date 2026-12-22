#!/usr/bin/env python3
"""Stage 3 Wave 1 — OmniVoice-Ghana Inference-Fix Ablation & Multi-Checkpoint Eval Suite.

Evaluates `ghananlpcommunity/omnivoice-ghana` (`checkpoint-45000`) zero-shot vs Wave 1
LoRA (`r=16`) vs Full SFT checkpoints on Asante Twi with strict Colab venv separation:

  - `--phase synth` runs inside `/content/venvs/omnivoice` (`transformers>=5.3.0`,
    `peft>=0.20.0`, `omnivoice[lora]`) and writes 24 kHz WAVs + `gen_meta.json` per
    condition directory. It never imports `parselmouth`, `librosa`, `pandas`, or Griot ASR.
  - `--phase score` runs inside base Colab Python (`transformers 4.x` Griot-nano-1 ASR +
    `parselmouth` + `stage3_eval_gate.py` + `stage3_eval_v2.py`) and never imports
    `omnivoice` or `peft`.
  - `--phase all` runs both phases sequentially in a single environment (e.g. CPU tests).

Critical OmniVoice inference fixes built in:
  1. Dynamic language ID registration: `register_omnivoice_language("twi-asante")` mutates
     `omnivoice.utils.lang_map.LANG_IDS.add("twi-asante")` before every `model.generate()`
     so `_resolve_language()` never drops `"twi-asante"` to `None`.
  2. Issue #282 VRAM leak fix: ALL `model.create_voice_clone_prompt(...)` and
     `model.generate(...)` calls run inside `with torch.inference_mode():`.
  3. Wave 0 18.3 s duration bloat fix: `trim_generated_audio_f32(...)` strips leading/trailing
     silence below `-40 dBFS` (preserving `40 ms` / `60 ms` pads + 10 ms cosine fade-in/out)
     and compresses internal pauses `> 280 ms` down to `200 ms` with cosine crossfade; paired
     with `postprocess_output=False, pad_duration=0.0, fade_duration=0.0` when `clean_trim=True`.
  4. Checkpoint loading: Full SFT & Zero-Shot use `OmniVoice.from_pretrained(..., dtype=torch.bfloat16,
     load_asr=False)`; LoRA loads base `checkpoint-45000` + `load_lora_adapter(base, lora_dir, merge=True)`,
     grouped by unique checkpoint with explicit GPU cleanup between checkpoints.

CLI subcommands:
  ablate-zs             Phase 0 zero-shot 5-condition duration/denoise ablation (`--phase {synth,score,all}`)
  build-plan            Stage A plan builder: all LoRA + Full SFT checkpoints x {twi968, bible} on SCREEN_10_KS
  build-promote-plan    Stage B plan builder: Top-2 LoRA + Top-2 Full SFT + Best Zero-Shot on Locked 30
  build-multiseed-plan  Stage C plan builder: 3-seed stability [42, 137, 2026] on #1 Locked-30 winner (`clean_ear_6`)
  run-plan              Generic resumable, fail-isolated plan runner (`--plan <json> --phase {synth,score,all}`)
  finalize              Aggregate all stages into `wave1_summary.{md,json}`, `best_model_export.json`, & ear-test WAVs
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import inspect
import json
import math
import os
import random
import re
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
import stage3_wave0_probes as W0  # noqa: E402

# ---------------------------------------------------------------------------
# Locked Stage 3 Wave 1 Constants & Contracts
# ---------------------------------------------------------------------------
DEFAULT_SENTENCES = W0.DEFAULT_SENTENCES
DEFAULT_BASELINE_CSV = W0.DEFAULT_BASELINE_CSV

OMNIVOICE_GHANA_REPO = W0.OMNIVOICE_GHANA_REPO
OMNIVOICE_GHANA_SUBFOLDER = W0.OMNIVOICE_GHANA_SUBFOLDER
OMNIVOICE_GHANA_LANG = W0.OMNIVOICE_GHANA_LANG

SCREEN_10_KS: tuple[int, ...] = W0.SCREEN_10_KS
FANTE_KS: tuple[int, ...] = W0.FANTE_KS
CLEAN_EAR_6_KS: tuple[int, ...] = W0.EAR_TEST_CLEAN_ASANTE_KS  # (100, 102, 106, 172, 182, 189)
EAR_TEST_EXPORT_KS: tuple[int, ...] = (100, 102, 106, 172, 182, 189, 137, 153, 211)
MULTISEED_SEEDS: tuple[int, ...] = (42, 137, 2026)

PRIMARY_REF_NAME = "waxal_s4_twi_968"
PRIMARY_REF_TARGET_DBFS = -20.0
BIBLE_REF_NAME = "bible"
WAVE0_REF_NAME = "waxal_s4"

CER_GUARDRAIL_PCT = 15.0
DEFAULT_SR = 24000
DEFAULT_NUM_STEP = 32
DEFAULT_GUIDANCE = 2.0
DEFAULT_T_SHIFT = 0.1
DEFAULT_SPEED = 1.0
DEFAULT_SEED = 42

DEFAULT_CU_PER_HOUR = 9.6    # Colab A100-40GB rate (aligned with train_tts_omnivoice.py)
DEFAULT_CU_CAP = 22.0        # Stage 3 Wave 1 hard CU cap

EVAL_V2_SLICES: tuple[str, ...] = (
    "locked_30",
    "asante_24",
    "asante_clean_18",
    "asante_normal_9",
    "clean_ear_6",
    "strict_clean_4",
)

_STEP_RE = re.compile(r"(?:checkpoint|ckpt|step|s)[-_]?(\d+)", re.IGNORECASE)
_TRAILING_INT_RE = re.compile(r"(\d+)$")


# ---------------------------------------------------------------------------
# Pure float32 RMS-Frame Silence Trimmer & Internal Pause Compressor
# ---------------------------------------------------------------------------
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
) -> np.ndarray:
    """Pure float32 RMS-frame silence trimmer for OmniVoice outputs.

    Strips leading/trailing silence below `edge_thresh_db` dBFS (preserving
    `lead_pad_ms` / `trail_pad_ms` and applying 10 ms raised-cosine fade-in/out)
    and compresses internal silent runs longer than `max_internal_pause_ms` down
    to `target_internal_pause_ms` with a short cosine crossfade.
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

    frame_rms = np.empty(n_frames, dtype=np.float64)
    if n_full > 0:
        blocks = y[: n_full * frame_len].reshape(n_full, frame_len).astype(np.float64)
        frame_rms[:n_full] = np.sqrt(np.mean(blocks * blocks, axis=1))
    if rem > 0:
        tail = y[n_full * frame_len :].astype(np.float64)
        frame_rms[n_full] = float(np.sqrt(np.mean(tail * tail)))

    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    active = frame_db >= float(edge_thresh_db)
    active_idx = np.flatnonzero(active)
    if len(active_idx) == 0:
        # All-silent or ultra-quiet clip: do not collapse to 0 samples.
        return y.copy()

    first_frame = int(active_idx[0])
    last_frame = int(active_idx[-1])
    speech_start = first_frame * frame_len
    speech_end = min(n_samples, (last_frame + 1) * frame_len)

    lead_pad = max(0, int(round(sr_f * float(lead_pad_ms) / 1000.0)))
    trail_pad = max(0, int(round(sr_f * float(trail_pad_ms) / 1000.0)))
    trim_start = max(0, speech_start - lead_pad)
    trim_end = min(n_samples, speech_end + trail_pad)

    max_pause_samps = max(0, int(round(sr_f * float(max_internal_pause_ms) / 1000.0)))
    target_pause_samps = max(0, int(round(sr_f * float(target_internal_pause_ms) / 1000.0)))
    default_xfade = max(0, int(round(sr_f * 0.010)))  # 10 ms cosine crossfade

    # Walk active/silent frame runs strictly inside [first_frame, last_frame]
    pieces: list[np.ndarray] = []
    if speech_start > trim_start:
        pieces.append(y[trim_start:speech_start])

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
        seg = y[seg_start:seg_end]

        if is_act or len(seg) <= max_pause_samps or target_pause_samps >= len(seg):
            pieces.append(seg)
        else:
            L = len(seg)
            tgt = target_pause_samps
            if tgt <= 0:
                pass
            else:
                half_a = tgt // 2
                half_b = tgt - half_a
                xfade = min(default_xfade, half_a, half_b, L - tgt)
                if xfade >= 2:
                    x1 = xfade // 2
                    x2 = xfade - x1
                    a = seg[: half_a + x1]
                    b = seg[L - (half_b + x2) :]
                    phase = np.linspace(0.0, np.pi, xfade, dtype=np.float32)
                    w_out = 0.5 * (1.0 + np.cos(phase))
                    w_in = 0.5 * (1.0 - np.cos(phase))
                    mid = a[-xfade:] * w_out + b[:xfade] * w_in
                    compressed = np.concatenate([a[:-xfade], mid, b[xfade:]])
                    pieces.append(compressed)
                else:
                    pieces.append(np.concatenate([seg[:half_a], seg[L - half_b :]]))
        idx = j

    if trim_end > speech_end:
        pieces.append(y[speech_end:trim_end])

    out = np.concatenate(pieces).astype(np.float32) if pieces else y[trim_start:trim_end].copy()

    # Apply 10 ms raised-cosine fade-in / fade-out at clip edges
    fade_n = min(int(round(sr_f * 0.010)), len(out) // 2)
    if fade_n >= 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]

    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# OmniVoice Language Registration, Inference-Mode Guard, & Checkpoint Loader
# ---------------------------------------------------------------------------
def register_omnivoice_language(
    lang_code: str = OMNIVOICE_GHANA_LANG,
    lang_map_mod: Any = None,
) -> bool:
    """Register `twi-asante` in `omnivoice.utils.lang_map.LANG_IDS` before `generate()`."""
    return W0.register_omnivoice_language(lang_code=lang_code, lang_map_mod=lang_map_mod)


def _get_torch(torch_mod: Any = None) -> Any:
    if torch_mod is not None:
        return torch_mod
    import torch

    return torch


def _inference_mode_ctx(torch_mod: Any = None):
    t = _get_torch(torch_mod)
    if hasattr(t, "inference_mode"):
        return t.inference_mode()
    if hasattr(t, "no_grad"):
        return t.no_grad()
    return nullcontext()


def _seed_all(seed: int, *, torch_mod: Any = None) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    try:
        t = _get_torch(torch_mod)
        if hasattr(t, "manual_seed"):
            t.manual_seed(s)
        cuda = getattr(t, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            if hasattr(cuda, "manual_seed_all"):
                cuda.manual_seed_all(s)
    except Exception:
        pass


def _free_model_memory(torch_mod: Any = None) -> None:
    gc.collect()
    try:
        t = _get_torch(torch_mod)
        cuda = getattr(t, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            if hasattr(cuda, "empty_cache"):
                cuda.empty_cache()
    except Exception:
        pass


def _resolve_omnivoice_ckpt_dir(
    ckpt_dir: str | Path,
    *,
    subfolder: str = OMNIVOICE_GHANA_SUBFOLDER,
) -> Path:
    """Return local checkpoint dir, downloading only `subfolder/*` when given an HF repo ID."""
    cand = Path(ckpt_dir)
    if cand.is_dir():
        return cand
    snap_dir = W0.download_hf_snapshot(
        str(ckpt_dir),
        allow_patterns=[f"{subfolder}/*"] if subfolder else None,
        extra_ignore_patterns=("*train_config*",),
    )
    if subfolder and (snap_dir / subfolder).is_dir():
        return snap_dir / subfolder
    return snap_dir


def load_omnivoice_model(
    ckpt_dir: str | Path,
    *,
    mode: str = "full",
    base_ckpt_dir: str | Path | None = None,
    device: str = "cuda",
    dtype: Any = None,
    lang_code: str = OMNIVOICE_GHANA_LANG,
    omnivoice_cls: Any = None,
    load_lora_fn: Callable[..., Any] | None = None,
    lang_map_mod: Any = None,
    torch_mod: Any = None,
) -> tuple[Any, int, float]:
    """Load an OmniVoice zero-shot, Full SFT, or merged LoRA model.

    - `mode in ("zero_shot", "full")`: `OmniVoice.from_pretrained(ckpt_dir, device_map=device,
      dtype=torch.bfloat16, load_asr=False)`.
    - `mode == "lora"`: loads base `checkpoint-45000` + `load_lora_adapter(base, lora_dir, merge=True)`.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("zero_shot", "full", "lora"):
        raise ValueError(f"Unsupported OmniVoice checkpoint mode: {mode!r}")

    B._patch_torchaudio_soundfile()
    register_omnivoice_language(lang_code, lang_map_mod=lang_map_mod)

    t = _get_torch(torch_mod)
    is_cuda_dev = str(device).startswith("cuda")
    if dtype is None:
        dtype = getattr(t, "bfloat16", None) if is_cuda_dev else getattr(t, "float32", None)
    cuda = getattr(t, "cuda", None)
    if is_cuda_dev and cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        backends = getattr(t, "backends", None)
        if backends is not None:
            if hasattr(backends, "cuda") and hasattr(backends.cuda, "matmul"):
                backends.cuda.matmul.allow_tf32 = True
            if hasattr(backends, "cudnn"):
                backends.cudnn.allow_tf32 = True

    if omnivoice_cls is None:
        from omnivoice import OmniVoice as omnivoice_cls

    t0 = time.perf_counter()
    if mode_norm == "lora":
        if not base_ckpt_dir:
            raise ValueError("mode='lora' requires base_ckpt_dir (checkpoint-45000)")
        resolved_base = _resolve_omnivoice_ckpt_dir(base_ckpt_dir)
        lora_path = Path(ckpt_dir)
        if not lora_path.is_dir():
            raise FileNotFoundError(f"LoRA checkpoint directory does not exist: {lora_path}")
        if load_lora_fn is None:
            from omnivoice.utils.lora import load_lora_adapter as load_lora_fn
        base_model = omnivoice_cls.from_pretrained(
            str(resolved_base),
            device_map=str(device),
            dtype=dtype,
            load_asr=False,
        )
        model = load_lora_fn(base_model, str(lora_path), merge=True)
    else:
        resolved_ckpt = _resolve_omnivoice_ckpt_dir(ckpt_dir)
        model = omnivoice_cls.from_pretrained(
            str(resolved_ckpt),
            device_map=str(device),
            dtype=dtype,
            load_asr=False,
        )

    load_secs = time.perf_counter() - t0
    sr = int(getattr(model, "sampling_rate", DEFAULT_SR) or DEFAULT_SR)
    return model, sr, load_secs


def _to_f32_waveform(audio_out: Any) -> np.ndarray:
    """Extract a 1-D float32 numpy waveform from OmniVoice `generate()` output."""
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


def _call_omnivoice_generate(
    model: Any,
    *,
    text: str,
    language: str,
    voice_clone_prompt: Any,
    num_step: int,
    guidance_scale: float,
    speed: float,
    t_shift: float,
    denoise: bool,
    clean_trim: bool,
    gen_config_cls: Any = None,
) -> Any:
    """Invoke `model.generate(...)` honoring upstream kwargs or `OmniVoiceGenerationConfig`."""
    gen_fn = model.generate
    try:
        params = inspect.signature(gen_fn).parameters
    except (TypeError, ValueError):
        params = {}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    opts: dict[str, Any] = {
        "num_step": int(num_step),
        "guidance_scale": float(guidance_scale),
        "speed": float(speed),
        "t_shift": float(t_shift),
        "denoise": bool(denoise),
    }
    if clean_trim:
        opts["postprocess_output"] = False
        opts["pad_duration"] = 0.0
        opts["fade_duration"] = 0.0
    else:
        opts["postprocess_output"] = True

    kw: dict[str, Any] = {
        "text": text,
        "language": language,
    }
    if voice_clone_prompt is not None:
        if "voice_clone_prompt" in params or has_var_kw:
            kw["voice_clone_prompt"] = voice_clone_prompt
        elif "prompt" in params:
            kw["prompt"] = voice_clone_prompt
        else:
            kw["voice_clone_prompt"] = voice_clone_prompt

    # Prefer direct kwargs whenever accepted (matches OmniVoice master & brief contract).
    direct_supported = has_var_kw or any(
        k in params for k in ("postprocess_output", "denoise", "num_step", "pad_duration")
    )
    if direct_supported:
        for k, v in opts.items():
            if has_var_kw or k in params:
                kw[k] = v
        return gen_fn(**kw)

    # Fallback: build OmniVoiceGenerationConfig if generate() only accepts generation_config.
    if "generation_config" in params:
        cfg_cls = gen_config_cls
        if cfg_cls is None:
            try:
                from omnivoice import OmniVoiceGenerationConfig as cfg_cls
            except ImportError:
                cfg_cls = None
        if cfg_cls is not None:
            try:
                cparams = inspect.signature(cfg_cls).parameters
            except (TypeError, ValueError):
                cparams = {}
            c_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cparams.values())
            cfg_kw = {k: v for k, v in opts.items() if c_var_kw or k in cparams}
            kw["generation_config"] = cfg_cls(**cfg_kw)
            for k, v in opts.items():
                if k in params and k not in cfg_kw:
                    kw[k] = v
            return gen_fn(**kw)

    kw.update(opts)
    return gen_fn(**kw)


# ---------------------------------------------------------------------------
# Condition Synthesis (using an already-loaded OmniVoice model)
# ---------------------------------------------------------------------------
def synthesize_condition_with_model(
    *,
    model: Any,
    sr: int,
    cond: dict[str, Any],
    sentences: list[dict[str, Any]],
    cond_dir: Path,
    device: str = "cuda",
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    model_load_secs: float = 0.0,
    torch_mod: Any = None,
    lang_map_mod: Any = None,
    gen_config_cls: Any = None,
    trim_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize all sentences for one condition using a pre-loaded OmniVoice model.

    - Wraps `create_voice_clone_prompt(...)` and every `generate(...)` in `torch.inference_mode()`.
    - Calls `register_omnivoice_language(language)` before every `generate()`.
    - Applies `trim_generated_audio_f32(...)` when `clean_trim=True` (with
      `postprocess_output=False, pad_duration=0.0, fade_duration=0.0`).
    - Writes 24 kHz WAVs (`{k:03d}.wav`), `synth_timings.csv`, and `gen_meta.json`.
    """
    if not sentences:
        raise ValueError("sentences list is empty")

    cond_dir = Path(cond_dir)
    wav_dir = cond_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    cond_name = str(cond["condition"])
    lang_code = str(cond.get("language") or OMNIVOICE_GHANA_LANG)
    denoise = bool(cond.get("denoise", False))
    clean_trim = bool(cond.get("clean_trim", True))
    speed = float(cond.get("speed", DEFAULT_SPEED))
    num_step = int(cond.get("num_step", DEFAULT_NUM_STEP))
    guidance_scale = float(cond.get("guidance_scale", DEFAULT_GUIDANCE))
    t_shift = float(cond.get("t_shift", DEFAULT_T_SHIFT))
    seed = int(cond.get("seed", DEFAULT_SEED))
    ref_name = str(cond.get("ref_name") or "none")
    ref_wav_raw = cond.get("ref_wav")
    ref_text = cond.get("ref_text")
    ref_target_dbfs = cond.get("ref_target_dbfs")

    # Prepare reference audio (normalize to target dBFS when requested, e.g. -20 dBFS for twi_968)
    effective_ref_wav: str | None = None
    ref_norm_info: dict[str, Any] | None = None
    if ref_name != "none" and ref_wav_raw:
        ref_src = Path(str(ref_wav_raw))
        if not ref_src.exists():
            raise FileNotFoundError(f"Reference WAV missing for {cond_name}: {ref_src}")
        if not ref_text or not str(ref_text).strip():
            raise ValueError(f"Reference transcript missing for {cond_name} (ref={ref_name})")
        if ref_target_dbfs is not None:
            tag = f"n{abs(int(round(float(ref_target_dbfs))))}db"
            norm_path = cond_dir / f"ref_{ref_name}_{tag}.wav"
            ref_norm_info = W0.write_loudness_matched_wav(
                ref_src,
                norm_path,
                target_rms_dbfs=float(ref_target_dbfs),
            )
            effective_ref_wav = str(norm_path)
        else:
            effective_ref_wav = str(ref_src)

    # Create voice clone prompt ONCE under torch.inference_mode() (Issue #282 OOM fix)
    voice_clone_prompt = None
    if effective_ref_wav is not None:
        vc_kw: dict[str, Any] = {
            "ref_audio": effective_ref_wav,
            "ref_text": B._clean_text(str(ref_text)),
        }
        if B._callable_accepts_param(model.create_voice_clone_prompt, "preprocess_prompt"):
            vc_kw["preprocess_prompt"] = True
        with _inference_mode_ctx(torch_mod):
            voice_clone_prompt = model.create_voice_clone_prompt(**vc_kw)

    t = _get_torch(torch_mod)
    cuda = getattr(t, "cuda", None)
    use_cuda = (
        str(device).startswith("cuda")
        and cuda is not None
        and callable(getattr(cuda, "is_available", None))
        and bool(cuda.is_available())
    )
    gpu_name = str(cuda.get_device_name(0)) if (use_cuda and hasattr(cuda, "get_device_name")) else "cpu"

    def _sync() -> None:
        if use_cuda and hasattr(cuda, "synchronize"):
            cuda.synchronize()

    def _run_one(sent: dict[str, Any]) -> tuple[np.ndarray, float]:
        register_omnivoice_language(lang_code, lang_map_mod=lang_map_mod)
        _seed_all(seed, torch_mod=torch_mod)
        with _inference_mode_ctx(torch_mod):
            audios = _call_omnivoice_generate(
                model,
                text=B._clean_text(str(sent["text"])),
                language=lang_code,
                voice_clone_prompt=voice_clone_prompt,
                num_step=num_step,
                guidance_scale=guidance_scale,
                speed=speed,
                t_shift=t_shift,
                denoise=denoise,
                clean_trim=clean_trim,
                gen_config_cls=gen_config_cls,
            )
        wav_raw = _to_f32_waveform(audios)
        raw_secs = len(wav_raw) / float(sr) if sr > 0 else 0.0
        if clean_trim:
            wav_out = trim_generated_audio_f32(wav_raw, sr, **(trim_kwargs or {}))
        else:
            wav_out = wav_raw
        return wav_out, raw_secs

    # 1-clip warmup (excluded from RTF and peak VRAM measurement)
    _sync()
    t_warm = time.perf_counter()
    warm_wav, _ = _run_one(sentences[0])
    _sync()
    warmup_secs = time.perf_counter() - t_warm
    if len(warm_wav) == 0:
        raise RuntimeError(f"Warmup synthesis produced empty audio for {cond_name}")

    if use_cuda and hasattr(cuda, "reset_peak_memory_stats"):
        cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    durations: list[float] = []
    raw_durations: list[float] = []
    clip_durations: dict[str, float] = {}
    total_synth_secs = 0.0
    total_audio_secs = 0.0
    total_raw_audio_secs = 0.0

    t_wall0 = time.perf_counter()
    for idx, sent in enumerate(sentences, 1):
        k = int(sent["k"])
        sid = str(sent["id"])
        _sync()
        t0 = time.perf_counter()
        wav_arr, raw_secs = _run_one(sent)
        _sync()
        elapsed = time.perf_counter() - t0

        if len(wav_arr) == 0:
            raise RuntimeError(f"Empty waveform synthesized for {cond_name} k={k}")
        if not np.isfinite(wav_arr).all():
            raise RuntimeError(f"Non-finite waveform values synthesized for {cond_name} k={k}")

        audio_secs = len(wav_arr) / float(sr)
        B.write_wav_atomic(wav_dir / f"{k:03d}.wav", wav_arr, sr)

        durations.append(audio_secs)
        raw_durations.append(raw_secs)
        clip_durations[str(k)] = round(audio_secs, 4)
        total_synth_secs += elapsed
        total_audio_secs += audio_secs
        total_raw_audio_secs += raw_secs

        rows.append(
            {
                "k": k,
                "id": sid,
                "chars": len(str(sent["text"])),
                "sample_rate": int(sr),
                "raw_audio_secs": round(raw_secs, 4),
                "audio_secs": round(audio_secs, 4),
                "trimmed_secs": round(raw_secs - audio_secs, 4),
                "synth_secs": round(elapsed, 4),
                "rtf": round(elapsed / audio_secs, 4) if audio_secs > 0 else float("nan"),
            }
        )
        if idx % 10 == 0 or idx == len(sentences):
            print(
                f"  [synth:{cond_name}] {idx}/{len(sentences)} clips | "
                f"mean_dur={float(np.mean(durations)):.2f}s (raw={float(np.mean(raw_durations)):.2f}s) | "
                f"RTF={total_synth_secs / max(total_audio_secs, 1e-6):.3f}",
                flush=True,
            )

    synth_wall_secs = time.perf_counter() - t_wall0
    peak_vram_gb = None
    peak_vram_reserved_gb = None
    if use_cuda and hasattr(cuda, "max_memory_allocated"):
        peak_vram_gb = round(float(cuda.max_memory_allocated()) / (1024.0**3), 3)
    if use_cuda and hasattr(cuda, "max_memory_reserved"):
        peak_vram_reserved_gb = round(float(cuda.max_memory_reserved()) / (1024.0**3), 3)

    dur_arr = np.asarray(durations, dtype=float)
    raw_arr = np.asarray(raw_durations, dtype=float)
    gen_meta: dict[str, Any] = {
        "schema_version": "stage3_wave1_gen_meta.v1",
        "condition": cond_name,
        "status": "ok",
        "error": "",
        "error_stage": "",
        "stage": str(cond.get("stage") or ""),
        "eval_split": str(cond.get("eval_split") or ""),
        "ks": [int(s["k"]) for s in sentences],
        "mode": str(cond.get("mode") or "full"),
        "ckpt_tag": str(cond.get("ckpt_tag") or ""),
        "checkpoint_dir": str(cond.get("checkpoint_dir") or ""),
        "base_ckpt_dir": str(cond["base_ckpt_dir"]) if cond.get("base_ckpt_dir") else None,
        "step": cond.get("step"),
        "ref_name": ref_name,
        "ref_wav": effective_ref_wav,
        "ref_wav_source": str(ref_wav_raw) if ref_wav_raw else None,
        "ref_text": B._clean_text(str(ref_text)) if ref_text else None,
        "ref_target_dbfs": float(ref_target_dbfs) if ref_target_dbfs is not None else None,
        "ref_actual_dbfs": ref_norm_info.get("out_active_rms_dbfs") if ref_norm_info else None,
        "language": lang_code,
        "lang_registered": True,
        "denoise": denoise,
        "clean_trim": clean_trim,
        "speed": speed,
        "num_step": num_step,
        "guidance_scale": guidance_scale,
        "t_shift": t_shift,
        "seed": seed,
        "n_clips": len(rows),
        "expected_n": len(sentences),
        "sample_rate": int(sr),
        "device": str(device),
        "gpu_name": gpu_name,
        "wav_dir": str(wav_dir),
        "cond_dir": str(cond_dir),
        "model_load_secs": round(float(model_load_secs), 2),
        "warmup_secs": round(float(warmup_secs), 3),
        "total_synth_secs": round(float(total_synth_secs), 3),
        "synth_wall_secs": round(float(synth_wall_secs), 3),
        "total_audio_secs": round(float(total_audio_secs), 3),
        "total_raw_audio_secs": round(float(total_raw_audio_secs), 3),
        "rtf": round(float(total_synth_secs / total_audio_secs), 4) if total_audio_secs > 0 else None,
        "raw_rtf": round(float(total_synth_secs / total_raw_audio_secs), 4) if total_raw_audio_secs > 0 else None,
        "mean_duration_secs": round(float(np.mean(dur_arr)), 4),
        "median_duration_secs": round(float(np.median(dur_arr)), 4),
        "min_duration_secs": round(float(np.min(dur_arr)), 4),
        "max_duration_secs": round(float(np.max(dur_arr)), 4),
        "mean_raw_duration_secs": round(float(np.mean(raw_arr)), 4),
        "median_raw_duration_secs": round(float(np.median(raw_arr)), 4),
        "mean_trimmed_secs": round(float(np.mean(raw_arr - dur_arr)), 4),
        "peak_vram_gb": peak_vram_gb,
        "peak_vram_reserved_gb": peak_vram_reserved_gb,
        "cu_per_hour": float(cu_per_hour),
        "est_cu": B._est_cu(model_load_secs + warmup_secs + synth_wall_secs, cu_per_hour),
        "clip_durations": clip_durations,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    err_file = cond_dir / "error.json"
    if err_file.exists():
        err_file.unlink()
    B.write_rows_csv_atomic(cond_dir / "synth_timings.csv", rows)
    B.write_json_atomic(cond_dir / "gen_meta.json", gen_meta)
    return gen_meta


# ---------------------------------------------------------------------------
# Checkpoint Discovery, Grouping, and Reference Resolution
# ---------------------------------------------------------------------------
def _extract_step_from_dir(ckpt_dir: Path) -> int | None:
    """Extract integer step from checkpoint dirname or `training_state.json`/`trainer_state.json`."""
    m = _STEP_RE.search(ckpt_dir.name)
    if m:
        return int(m.group(1))
    m2 = _TRAILING_INT_RE.search(ckpt_dir.name)
    if m2:
        return int(m2.group(1))
    for state_name in ("training_state.json", "trainer_state.json"):
        st = B.read_json_safe(ckpt_dir / state_name)
        if st is not None:
            for key in ("step", "global_step", "update"):
                val = st.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return int(val)
    return None


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()
    return slug or "ckpt"


def discover_checkpoints(
    snapshots_dir: str | Path | None,
    *,
    mode: str,
) -> list[dict[str, Any]]:
    """Discover LoRA (`adapter_config.json`) or Full SFT (`model.safetensors` & `config.json`) checkpoints.

    Returns list sorted by ascending `(step is None, step or 0, name)`.
    """
    if snapshots_dir is None:
        return []
    root = Path(snapshots_dir)
    if not root.is_dir():
        return []

    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("lora", "full"):
        raise ValueError(f"discover_checkpoints mode must be 'lora' or 'full', got {mode!r}")

    def _matches(d: Path) -> bool:
        if mode_norm == "lora":
            return (d / "adapter_config.json").is_file()
        return (
            (d / "model.safetensors").is_file()
            and (d / "config.json").is_file()
            and not (d / "adapter_config.json").is_file()
        )

    found_dirs: list[Path] = []
    if _matches(root):
        found_dirs.append(root)
    else:
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name.endswith(".tmp"):
                continue
            if _matches(child):
                found_dirs.append(child)

    entries: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    prefix = "lora" if mode_norm == "lora" else "sft"
    for d in found_dirs:
        step = _extract_step_from_dir(d)
        base_tag = f"{prefix}_s{step}" if step is not None else f"{prefix}_{_slugify(d.name)}"
        tag = base_tag
        suffix = 2
        while tag in seen_tags:
            tag = f"{base_tag}_{suffix}"
            suffix += 1
        seen_tags.add(tag)
        entries.append(
            {
                "mode": mode_norm,
                "ckpt_tag": tag,
                "name": d.name,
                "checkpoint_dir": str(d.resolve()),
                "step": step,
            }
        )

    entries.sort(key=lambda e: (e["step"] is None, e["step"] if e["step"] is not None else 0, e["name"]))
    return entries


def group_conditions_by_checkpoint(
    conditions: list[dict[str, Any]],
) -> list[tuple[tuple[str, str, str], list[dict[str, Any]]]]:
    """Group condition dicts by `(mode, checkpoint_dir, base_ckpt_dir)` preserving first-seen order."""
    order: list[tuple[str, str, str]] = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for cond in conditions:
        mode = str(cond.get("mode") or "full").strip().lower()
        ckpt = str(cond.get("checkpoint_dir") or "")
        if ckpt and Path(ckpt).exists():
            ckpt = str(Path(ckpt).resolve())
        base = str(cond.get("base_ckpt_dir") or "")
        if base and Path(base).exists():
            base = str(Path(base).resolve())
        key = (mode, ckpt, base)
        if key not in groups:
            order.append(key)
            groups[key] = []
        groups[key].append(cond)
    return [(k, groups[k]) for k in order]


def _resolve_ref_from_args_or_manifest(
    *,
    ref_key: str,
    wav_arg: str | Path | None,
    txt_arg: str | Path | None,
    ref_manifest: dict[str, Any] | None = None,
    prefer_norm: bool = False,
) -> tuple[str, str] | None:
    """Resolve `(wav_path, clean_text)` from explicit CLI args or a Wave 0 `ref_manifest.json`."""
    if wav_arg is not None and txt_arg is not None:
        wp = Path(wav_arg)
        tp = Path(txt_arg)
        text = B._clean_text(tp.read_text(encoding="utf-8")) if tp.exists() else B._clean_text(str(txt_arg))
        return str(wp), text

    if ref_manifest:
        for r in ref_manifest.get("refs") or []:
            rid = str(r.get("ref_id") or "")
            if rid == ref_key or (ref_key == WAVE0_REF_NAME and rid == "waxal_s4_twi_898"):
                wav_p = str(r.get("norm_wav") if (prefer_norm and r.get("norm_wav")) else r.get("raw_wav") or r.get("norm_wav") or "")
                txt = B._clean_text(str(r.get("text") or ""))
                if wav_p and txt:
                    return wav_p, txt
        extra = (ref_manifest.get("extra_refs") or {}).get(ref_key)
        if extra:
            wav_p = str(extra.get("raw_wav") or extra.get("norm_wav") or "")
            txt = B._clean_text(str(extra.get("text") or extra.get("raw_text") or ""))
            if wav_p and txt:
                return wav_p, txt
    return None


# ---------------------------------------------------------------------------
# Ranking, CER Guardrail, & Optimal Denoise Selection
# ---------------------------------------------------------------------------
def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _cer_guardrail_passed(
    rec: dict[str, Any],
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> bool:
    """Return True iff Griot ASR did not error and CER (when measured) is within guardrail."""
    if str(rec.get("asr_error") or "").strip():
        return False
    cer = _finite_float(rec.get("cer_pct"))
    return (cer is None) or (cer <= float(cer_guardrail_pct))


def rank_key_wave1(
    rec: dict[str, Any],
    *,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> tuple[int, int, float, float, float, str]:
    """Rank Wave 1 results by Eval v2 2-cl H/L `tone_bacc`, tie-break `unit_r`, CER <= 15% guardrail.

    Tuple ordering (ascending sort):
      1. `status == "ok"` before non-ok
      2. CER guardrail pass (no `asr_error`, and `cer_pct is None or cer_pct <= cer_guardrail_pct`) before violation
      3. `-v2_tone_bacc_2class` (fallback `-tone_bacc_mean`)
      4. `-v2_unit_r` (fallback `-unit_r_mean`)
      5. `cer_pct` ascending (if finite)
      6. `condition` ascending
    """
    ok = rec.get("status") == "ok"
    cer = _finite_float(rec.get("cer_pct"))
    cer_ok = _cer_guardrail_passed(rec, cer_guardrail_pct)

    bacc = _finite_float(rec.get("v2_tone_bacc_2class"))
    if bacc is None:
        bacc = _finite_float(rec.get("tone_bacc_mean"))
    bacc_v = bacc if (ok and bacc is not None) else -1.0

    ur = _finite_float(rec.get("v2_unit_r"))
    if ur is None:
        ur = _finite_float(rec.get("unit_r_mean"))
    ur_v = ur if (ok and ur is not None) else -1.0

    cer_v = cer if (ok and cer is not None) else 1e9
    return (
        0 if ok else 1,
        0 if (ok and cer_ok) else 1,
        -bacc_v,
        -ur_v,
        cer_v,
        str(rec.get("condition") or ""),
    )


def select_recommended_denoise(
    conditions_by_name: dict[str, dict[str, Any]],
    *,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> tuple[bool, str, dict[str, Any]]:
    """Select optimal `denoise` (`zs_twi968_denoise_off` vs `zs_twi968_denoise_on`) by
    Eval v2 2-cl `tone_bacc` with CER <= `cer_guardrail_pct` guardrail.

    Tie-breaks on `v2_unit_r`, then prefers `denoise=False` (clean-data SFT never trains
    with `<|denoise|>`).
    """
    off = conditions_by_name.get("zs_twi968_denoise_off")
    on = conditions_by_name.get("zs_twi968_denoise_on")

    off_ok = isinstance(off, dict) and off.get("status") == "ok"
    on_ok = isinstance(on, dict) and on.get("status") == "ok"

    def _extract(rec: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(rec, dict):
            return {"status": "missing", "v2_tone_bacc_2class": None, "v2_unit_r": None, "cer_pct": None, "cer_pass": False}
        cer = _finite_float(rec.get("cer_pct"))
        return {
            "status": rec.get("status"),
            "v2_tone_bacc_2class": _finite_float(rec.get("v2_tone_bacc_2class")),
            "v2_unit_r": _finite_float(rec.get("v2_unit_r")),
            "cer_pct": cer,
            "cer_pass": _cer_guardrail_passed(rec, cer_guardrail_pct),
        }

    off_s = _extract(off)
    on_s = _extract(on)
    details = {"denoise_off": off_s, "denoise_on": on_s, "cer_guardrail_pct": float(cer_guardrail_pct)}

    if not off_ok and not on_ok:
        return False, "Neither zs_twi968_denoise_off nor zs_twi968_denoise_on succeeded; defaulting to denoise=False", details
    if off_ok and not on_ok:
        return False, "zs_twi968_denoise_off succeeded while zs_twi968_denoise_on failed", details
    if on_ok and not off_ok:
        return True, "zs_twi968_denoise_on succeeded while zs_twi968_denoise_off failed", details

    if off_s["cer_pass"] and not on_s["cer_pass"]:
        return (
            False,
            f"zs_twi968_denoise_off passed CER <= {cer_guardrail_pct}% ({off_s['cer_pct']}%) "
            f"while zs_twi968_denoise_on failed ({on_s['cer_pct']}%)",
            details,
        )
    if on_s["cer_pass"] and not off_s["cer_pass"]:
        return (
            True,
            f"zs_twi968_denoise_on passed CER <= {cer_guardrail_pct}% ({on_s['cer_pct']}%) "
            f"while zs_twi968_denoise_off failed ({off_s['cer_pct']}%)",
            details,
        )

    off_b = off_s["v2_tone_bacc_2class"] if off_s["v2_tone_bacc_2class"] is not None else -1.0
    on_b = on_s["v2_tone_bacc_2class"] if on_s["v2_tone_bacc_2class"] is not None else -1.0
    off_u = off_s["v2_unit_r"] if off_s["v2_unit_r"] is not None else -1.0
    on_u = on_s["v2_unit_r"] if on_s["v2_unit_r"] is not None else -1.0

    if (on_b, on_u) > (off_b, off_u):
        return (
            True,
            f"zs_twi968_denoise_on beat denoise_off (2cl_bacc={on_b:.4f} vs {off_b:.4f}, "
            f"unit_r={on_u:.4f} vs {off_u:.4f})",
            details,
        )
    return (
        False,
        f"zs_twi968_denoise_off beat/tied denoise_on (2cl_bacc={off_b:.4f} vs {on_b:.4f}, "
        f"unit_r={off_u:.4f} vs {on_u:.4f})",
        details,
    )


# ---------------------------------------------------------------------------
# Phase 0, Stage A, Stage B, Stage C Plan Builders
# ---------------------------------------------------------------------------
def build_ablate_zs_plan(
    *,
    ckpt_dir: str | Path,
    out_dir: Path,
    waxal_s4_wav: str | Path,
    waxal_s4_text: str,
    twi968_wav: str | Path,
    twi968_text: str,
    bible_wav: str | Path,
    bible_text: str,
    sentences_path: Path = DEFAULT_SENTENCES,
    full_30: bool = False,
    language: str = OMNIVOICE_GHANA_LANG,
    num_step: int = DEFAULT_NUM_STEP,
    guidance_scale: float = DEFAULT_GUIDANCE,
    t_shift: float = DEFAULT_T_SHIFT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build the 5-condition Phase 0 zero-shot inference-fix ablation plan."""
    all_sents = B.load_sentences(Path(sentences_path))
    ks = [int(s["k"]) for s in all_sents] if full_30 else list(SCREEN_10_KS)
    eval_split = "locked_30" if full_30 else "screen_10"
    ckpt_str = str(Path(ckpt_dir).resolve()) if Path(ckpt_dir).exists() else str(ckpt_dir)
    step = _extract_step_from_dir(Path(ckpt_str)) or 45000

    base_fields = {
        "stage": "phase0_ablate_zs",
        "eval_split": eval_split,
        "ks": ks,
        "mode": "zero_shot",
        "ckpt_tag": f"zs_s{step}",
        "checkpoint_dir": ckpt_str,
        "base_ckpt_dir": ckpt_str,
        "step": step,
        "language": language,
        "num_step": int(num_step),
        "guidance_scale": float(guidance_scale),
        "t_shift": float(t_shift),
        "seed": int(seed),
    }

    conditions: list[dict[str, Any]] = [
        {
            **base_fields,
            "condition": "zs_waxal_s4_raw",
            "ref_name": WAVE0_REF_NAME,
            "ref_wav": str(waxal_s4_wav),
            "ref_text": B._clean_text(waxal_s4_text),
            "ref_target_dbfs": None,
            "speed": 1.0,
            "denoise": True,
            "clean_trim": False,
        },
        {
            **base_fields,
            "condition": "zs_waxal_s4_speed1p5_clean",
            "ref_name": WAVE0_REF_NAME,
            "ref_wav": str(waxal_s4_wav),
            "ref_text": B._clean_text(waxal_s4_text),
            "ref_target_dbfs": None,
            "speed": 1.5,
            "denoise": False,
            "clean_trim": True,
        },
        {
            **base_fields,
            "condition": "zs_twi968_denoise_off",
            "ref_name": PRIMARY_REF_NAME,
            "ref_wav": str(twi968_wav),
            "ref_text": B._clean_text(twi968_text),
            "ref_target_dbfs": PRIMARY_REF_TARGET_DBFS,
            "speed": 1.0,
            "denoise": False,
            "clean_trim": True,
        },
        {
            **base_fields,
            "condition": "zs_twi968_denoise_on",
            "ref_name": PRIMARY_REF_NAME,
            "ref_wav": str(twi968_wav),
            "ref_text": B._clean_text(twi968_text),
            "ref_target_dbfs": PRIMARY_REF_TARGET_DBFS,
            "speed": 1.0,
            "denoise": True,
            "clean_trim": True,
        },
        {
            **base_fields,
            "condition": "zs_bible_denoise_off",
            "ref_name": BIBLE_REF_NAME,
            "ref_wav": str(bible_wav),
            "ref_text": B._clean_text(bible_text),
            "ref_target_dbfs": None,
            "speed": 1.0,
            "denoise": False,
            "clean_trim": True,
        },
    ]

    return {
        "schema_version": "stage3_wave1_eval_plan.v1",
        "plan_type": "phase0_ablate_zs",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split": eval_split,
        "ks": ks,
        "sentences_path": str(Path(sentences_path)),
        "out_dir": str(Path(out_dir)),
        "base_ckpt_dir": ckpt_str,
        "refs": {
            WAVE0_REF_NAME: {"wav": str(waxal_s4_wav), "text": B._clean_text(waxal_s4_text), "ref_target_dbfs": None},
            PRIMARY_REF_NAME: {
                "wav": str(twi968_wav),
                "text": B._clean_text(twi968_text),
                "ref_target_dbfs": PRIMARY_REF_TARGET_DBFS,
            },
            BIBLE_REF_NAME: {"wav": str(bible_wav), "text": B._clean_text(bible_text), "ref_target_dbfs": None},
        },
        "conditions": conditions,
    }


def build_screen_plan(
    *,
    out_dir: Path,
    base_ckpt_dir: str | Path,
    twi968_wav: str | Path,
    twi968_text: str,
    bible_wav: str | Path,
    bible_text: str,
    lora_snapshots_dir: str | Path | None = None,
    sft_snapshots_dir: str | Path | None = None,
    zs_ablation_summary: dict[str, Any] | None = None,
    denoise_override: bool | None = None,
    sentences_path: Path = DEFAULT_SENTENCES,
    screen_ks: tuple[int, ...] = SCREEN_10_KS,
    language: str = OMNIVOICE_GHANA_LANG,
    num_step: int = DEFAULT_NUM_STEP,
    guidance_scale: float = DEFAULT_GUIDANCE,
    t_shift: float = DEFAULT_T_SHIFT,
    speed: float = DEFAULT_SPEED,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build Stage A (`screen_plan.json`): every LoRA & Full SFT checkpoint on {twi968, bible}."""
    if denoise_override is not None:
        rec_denoise = bool(denoise_override)
    elif zs_ablation_summary is not None and "recommended_denoise" in zs_ablation_summary:
        rec_denoise = bool(zs_ablation_summary["recommended_denoise"])
    else:
        rec_denoise = False

    lora_ckpts = discover_checkpoints(lora_snapshots_dir, mode="lora")
    sft_ckpts = discover_checkpoints(sft_snapshots_dir, mode="full")
    base_str = str(Path(base_ckpt_dir).resolve()) if Path(base_ckpt_dir).exists() else str(base_ckpt_dir)
    ks_list = [int(k) for k in screen_ks]

    ref_specs = [
        ("twi968", PRIMARY_REF_NAME, str(twi968_wav), B._clean_text(twi968_text), PRIMARY_REF_TARGET_DBFS),
        ("bible", BIBLE_REF_NAME, str(bible_wav), B._clean_text(bible_text), None),
    ]

    conditions: list[dict[str, Any]] = []
    for ck in lora_ckpts + sft_ckpts:
        for ref_short, ref_name, ref_wav, ref_txt, target_db in ref_specs:
            conditions.append(
                {
                    "condition": f"{ck['ckpt_tag']}_{ref_short}",
                    "stage": "stage_a_screen",
                    "eval_split": "screen_10",
                    "ks": ks_list,
                    "mode": ck["mode"],
                    "ckpt_tag": ck["ckpt_tag"],
                    "checkpoint_dir": ck["checkpoint_dir"],
                    "base_ckpt_dir": base_str if ck["mode"] == "lora" else None,
                    "step": ck["step"],
                    "ref_name": ref_name,
                    "ref_wav": ref_wav,
                    "ref_text": ref_txt,
                    "ref_target_dbfs": target_db,
                    "language": language,
                    "denoise": rec_denoise,
                    "clean_trim": True,
                    "speed": float(speed),
                    "num_step": int(num_step),
                    "guidance_scale": float(guidance_scale),
                    "t_shift": float(t_shift),
                    "seed": int(seed),
                }
            )

    return {
        "schema_version": "stage3_wave1_eval_plan.v1",
        "plan_type": "stage_a_screen",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split": "screen_10",
        "ks": ks_list,
        "sentences_path": str(Path(sentences_path)),
        "out_dir": str(Path(out_dir)),
        "base_ckpt_dir": base_str,
        "recommended_denoise": rec_denoise,
        "refs": {
            PRIMARY_REF_NAME: {
                "wav": str(twi968_wav),
                "text": B._clean_text(twi968_text),
                "ref_target_dbfs": PRIMARY_REF_TARGET_DBFS,
            },
            BIBLE_REF_NAME: {"wav": str(bible_wav), "text": B._clean_text(bible_text), "ref_target_dbfs": None},
        },
        "discovered_checkpoints": {
            "lora": lora_ckpts,
            "full": sft_ckpts,
        },
        "conditions": conditions,
    }


def _select_top_distinct_checkpoints(
    results: list[dict[str, Any]],
    *,
    mode: str,
    top_k: int,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> list[dict[str, Any]]:
    """Select Top-K distinct checkpoints of `mode` ranked by Eval v2 2-cl `tone_bacc` (+ unit_r, CER <= 15%)."""
    ok_mode = [r for r in results if r.get("status") == "ok" and str(r.get("mode") or "").lower() == mode]
    ranked = sorted(ok_mode, key=lambda r: rank_key_wave1(r, cer_guardrail_pct=cer_guardrail_pct))
    picked: list[dict[str, Any]] = []
    seen_ckpts: set[str] = set()
    for r in ranked:
        ck_key = str(r.get("checkpoint_dir") or r.get("ckpt_tag") or r.get("condition"))
        if ck_key in seen_ckpts:
            continue
        seen_ckpts.add(ck_key)
        picked.append(r)
        if len(picked) >= int(top_k):
            break
    return picked


def build_promote_plan(
    *,
    screen_results: dict[str, Any],
    out_dir: Path,
    zs_ablation_summary: dict[str, Any] | None = None,
    base_ckpt_dir: str | Path | None = None,
    twi968_wav: str | Path | None = None,
    twi968_text: str | None = None,
    bible_wav: str | Path | None = None,
    bible_text: str | None = None,
    sentences_path: Path = DEFAULT_SENTENCES,
    top_lora: int = 2,
    top_sft: int = 2,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
    language: str = OMNIVOICE_GHANA_LANG,
    num_step: int = DEFAULT_NUM_STEP,
    guidance_scale: float = DEFAULT_GUIDANCE,
    t_shift: float = DEFAULT_T_SHIFT,
    speed: float = DEFAULT_SPEED,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build Stage B (`promote_plan.json`): Top-2 LoRA + Top-2 Full SFT + Best Zero-Shot
    on Locked 30 across BOTH `waxal_s4_twi_968` and locked `bible` refs."""
    all_sents = B.load_sentences(Path(sentences_path))
    locked_ks = [int(s["k"]) for s in all_sents]

    screen_conds = list(screen_results.get("conditions") or [])
    zs_conds = list((zs_ablation_summary or {}).get("conditions") or [])

    # Resolve references from explicit args or persisted metadata in screen_results / zs_ablation_summary
    def _find_ref(ref_name: str) -> tuple[str | None, str | None]:
        for src_obj in (screen_results, zs_ablation_summary or {}):
            refs_map = src_obj.get("refs") or {}
            if ref_name in refs_map and refs_map[ref_name].get("wav") and refs_map[ref_name].get("text"):
                return str(refs_map[ref_name]["wav"]), str(refs_map[ref_name]["text"])
        for rec in screen_conds + zs_conds:
            if rec.get("ref_name") == ref_name and (rec.get("ref_wav_source") or rec.get("ref_wav")) and rec.get("ref_text"):
                return str(rec.get("ref_wav_source") or rec.get("ref_wav")), str(rec["ref_text"])
        return None, None

    if not twi968_wav or not twi968_text:
        found_w, found_t = _find_ref(PRIMARY_REF_NAME)
        twi968_wav = twi968_wav or found_w
        twi968_text = twi968_text or found_t
    if not bible_wav or not bible_text:
        found_w, found_t = _find_ref(BIBLE_REF_NAME)
        bible_wav = bible_wav or found_w
        bible_text = bible_text or found_t

    if not twi968_wav or not twi968_text:
        raise ValueError("build_promote_plan could not resolve waxal_s4_twi_968 ref WAV and text")
    if not bible_wav or not bible_text:
        raise ValueError("build_promote_plan could not resolve bible ref WAV and text")

    rec_denoise = bool(
        (zs_ablation_summary or {}).get(
            "recommended_denoise",
            screen_results.get("recommended_denoise", False),
        )
    )

    resolved_base = (
        str(base_ckpt_dir)
        if base_ckpt_dir
        else str(
            (zs_ablation_summary or {}).get("checkpoint_dir")
            or screen_results.get("base_ckpt_dir")
            or OMNIVOICE_GHANA_REPO
        )
    )

    top_lora_recs = _select_top_distinct_checkpoints(
        screen_conds,
        mode="lora",
        top_k=top_lora,
        cer_guardrail_pct=cer_guardrail_pct,
    )
    top_sft_recs = _select_top_distinct_checkpoints(
        screen_conds,
        mode="full",
        top_k=top_sft,
        cer_guardrail_pct=cer_guardrail_pct,
    )

    # Best zero-shot: prefer best ok zero-shot condition from zs_ablation_summary, else synthesize entry from base_ckpt_dir
    zs_ok = sorted(
        [r for r in zs_conds if r.get("status") == "ok"],
        key=lambda r: rank_key_wave1(r, cer_guardrail_pct=cer_guardrail_pct),
    )
    if zs_ok:
        best_zs = zs_ok[0]
        zs_ckpt = str(best_zs.get("checkpoint_dir") or resolved_base)
        zs_step = best_zs.get("step") or _extract_step_from_dir(Path(zs_ckpt)) or 45000
        zs_denoise = bool(
            zs_ablation_summary.get("recommended_denoise", best_zs.get("denoise", rec_denoise))
            if zs_ablation_summary
            else best_zs.get("denoise", rec_denoise)
        )
    else:
        zs_ckpt = resolved_base
        zs_step = _extract_step_from_dir(Path(zs_ckpt)) or 45000
        zs_denoise = rec_denoise

    promoted_ckpts: list[dict[str, Any]] = []
    for idx, r in enumerate(top_lora_recs, 1):
        ckpt_tag = str(r.get("ckpt_tag") or f"lora_top{idx}")
        promoted_ckpts.append(
            {
                "promotion_group": "lora",
                "promotion_rank": idx,
                "mode": "lora",
                "ckpt_tag": ckpt_tag,
                "checkpoint_dir": str(r["checkpoint_dir"]),
                "base_ckpt_dir": str(r.get("base_ckpt_dir") or resolved_base),
                "step": r.get("step"),
                "denoise": bool(r.get("denoise", rec_denoise)),
                "screen_condition": r.get("condition"),
                "screen_v2_tone_bacc_2class": r.get("v2_tone_bacc_2class"),
                "screen_v2_unit_r": r.get("v2_unit_r"),
                "screen_cer_pct": r.get("cer_pct"),
            }
        )
    for idx, r in enumerate(top_sft_recs, 1):
        ckpt_tag = str(r.get("ckpt_tag") or f"sft_top{idx}")
        promoted_ckpts.append(
            {
                "promotion_group": "full",
                "promotion_rank": idx,
                "mode": "full",
                "ckpt_tag": ckpt_tag,
                "checkpoint_dir": str(r["checkpoint_dir"]),
                "base_ckpt_dir": None,
                "step": r.get("step"),
                "denoise": bool(r.get("denoise", rec_denoise)),
                "screen_condition": r.get("condition"),
                "screen_v2_tone_bacc_2class": r.get("v2_tone_bacc_2class"),
                "screen_v2_unit_r": r.get("v2_unit_r"),
                "screen_cer_pct": r.get("cer_pct"),
            }
        )
    promoted_ckpts.append(
        {
            "promotion_group": "zero_shot",
            "promotion_rank": 1,
            "mode": "zero_shot",
            "ckpt_tag": f"zs_s{zs_step}",
            "checkpoint_dir": zs_ckpt,
            "base_ckpt_dir": zs_ckpt,
            "step": zs_step,
            "denoise": zs_denoise,
            "screen_condition": zs_ok[0].get("condition") if zs_ok else None,
            "screen_v2_tone_bacc_2class": zs_ok[0].get("v2_tone_bacc_2class") if zs_ok else None,
            "screen_v2_unit_r": zs_ok[0].get("v2_unit_r") if zs_ok else None,
            "screen_cer_pct": zs_ok[0].get("cer_pct") if zs_ok else None,
        }
    )

    ref_specs = [
        ("twi968", PRIMARY_REF_NAME, str(twi968_wav), B._clean_text(str(twi968_text)), PRIMARY_REF_TARGET_DBFS),
        ("bible", BIBLE_REF_NAME, str(bible_wav), B._clean_text(str(bible_text)), None),
    ]

    conditions: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for pck in promoted_ckpts:
        for ref_short, ref_name, ref_wav, ref_txt, target_db in ref_specs:
            base_name = f"full30_{pck['ckpt_tag']}_{ref_short}"
            cname = base_name
            sfx = 2
            while cname in seen_names:
                cname = f"{base_name}_{sfx}"
                sfx += 1
            seen_names.add(cname)
            conditions.append(
                {
                    "condition": cname,
                    "stage": "stage_b_promote",
                    "eval_split": "locked_30",
                    "ks": locked_ks,
                    "mode": pck["mode"],
                    "ckpt_tag": pck["ckpt_tag"],
                    "checkpoint_dir": pck["checkpoint_dir"],
                    "base_ckpt_dir": pck["base_ckpt_dir"],
                    "step": pck["step"],
                    "ref_name": ref_name,
                    "ref_wav": ref_wav,
                    "ref_text": ref_txt,
                    "ref_target_dbfs": target_db,
                    "language": language,
                    "denoise": pck["denoise"],
                    "clean_trim": True,
                    "speed": float(speed),
                    "num_step": int(num_step),
                    "guidance_scale": float(guidance_scale),
                    "t_shift": float(t_shift),
                    "seed": int(seed),
                }
            )

    return {
        "schema_version": "stage3_wave1_eval_plan.v1",
        "plan_type": "stage_b_promote",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split": "locked_30",
        "ks": locked_ks,
        "sentences_path": str(Path(sentences_path)),
        "out_dir": str(Path(out_dir)),
        "base_ckpt_dir": resolved_base,
        "recommended_denoise": rec_denoise,
        "cer_guardrail_pct": float(cer_guardrail_pct),
        "refs": {
            PRIMARY_REF_NAME: {
                "wav": str(twi968_wav),
                "text": B._clean_text(str(twi968_text)),
                "ref_target_dbfs": PRIMARY_REF_TARGET_DBFS,
            },
            BIBLE_REF_NAME: {
                "wav": str(bible_wav),
                "text": B._clean_text(str(bible_text)),
                "ref_target_dbfs": None,
            },
        },
        "promoted_checkpoints": promoted_ckpts,
        "conditions": conditions,
    }


def build_multiseed_plan(
    *,
    promote_results: dict[str, Any],
    out_dir: Path,
    sentences_path: Path = DEFAULT_SENTENCES,
    seeds: tuple[int, ...] | list[int] = MULTISEED_SEEDS,
    clean_ear_ks: tuple[int, ...] = CLEAN_EAR_6_KS,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> dict[str, Any]:
    """Build Stage C (`multiseed_plan.json`): 3-seed stability check `[42, 137, 2026]` on the
    #1 overall Locked-30 winner evaluated on `clean_ear_6`."""
    conds = list(promote_results.get("conditions") or [])
    ok_conds = sorted(
        [r for r in conds if r.get("status") == "ok"],
        key=lambda r: rank_key_wave1(r, cer_guardrail_pct=cer_guardrail_pct),
    )
    if not ok_conds:
        raise ValueError("No status=='ok' conditions found in promote_results for multiseed plan")

    winner = ok_conds[0]
    ks_list = [int(k) for k in clean_ear_ks]
    seed_list = [int(s) for s in seeds]
    ref_wav = winner.get("ref_wav_source") or winner.get("ref_wav")
    ref_text = winner.get("ref_text")

    ms_conditions: list[dict[str, Any]] = []
    for sd in seed_list:
        ms_conditions.append(
            {
                "condition": f"ms_{winner['condition']}_seed{sd}",
                "stage": "stage_c_multiseed",
                "eval_split": "clean_ear_6",
                "ks": ks_list,
                "mode": str(winner.get("mode") or "full"),
                "ckpt_tag": str(winner.get("ckpt_tag") or ""),
                "checkpoint_dir": str(winner.get("checkpoint_dir") or ""),
                "base_ckpt_dir": winner.get("base_ckpt_dir"),
                "step": winner.get("step"),
                "ref_name": str(winner.get("ref_name") or PRIMARY_REF_NAME),
                "ref_wav": str(ref_wav) if ref_wav else None,
                "ref_text": str(ref_text) if ref_text else None,
                "ref_target_dbfs": winner.get("ref_target_dbfs"),
                "language": str(winner.get("language") or OMNIVOICE_GHANA_LANG),
                "denoise": bool(winner.get("denoise", False)),
                "clean_trim": bool(winner.get("clean_trim", True)),
                "speed": float(winner.get("speed", DEFAULT_SPEED)),
                "num_step": int(winner.get("num_step", DEFAULT_NUM_STEP)),
                "guidance_scale": float(winner.get("guidance_scale", DEFAULT_GUIDANCE)),
                "t_shift": float(winner.get("t_shift", DEFAULT_T_SHIFT)),
                "seed": sd,
                "source_winner_condition": winner["condition"],
            }
        )

    return {
        "schema_version": "stage3_wave1_eval_plan.v1",
        "plan_type": "stage_c_multiseed",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split": "clean_ear_6",
        "ks": ks_list,
        "seeds": seed_list,
        "sentences_path": str(Path(sentences_path)),
        "out_dir": str(Path(out_dir)),
        "source_winner": {
            "condition": winner["condition"],
            "mode": winner.get("mode"),
            "ckpt_tag": winner.get("ckpt_tag"),
            "checkpoint_dir": winner.get("checkpoint_dir"),
            "base_ckpt_dir": winner.get("base_ckpt_dir"),
            "step": winner.get("step"),
            "ref_name": winner.get("ref_name"),
            "v2_tone_bacc_2class": winner.get("v2_tone_bacc_2class"),
            "v2_unit_r": winner.get("v2_unit_r"),
            "cer_pct": winner.get("cer_pct"),
        },
        "conditions": ms_conditions,
    }


# ---------------------------------------------------------------------------
# Resumability Helpers
# ---------------------------------------------------------------------------
def _is_synth_complete(cond_dir: Path, expected_ks: list[int]) -> dict[str, Any] | None:
    meta = B.read_json_safe(cond_dir / "gen_meta.json")
    if meta is None or meta.get("status") != "ok":
        return None
    if int(meta.get("n_clips") or 0) < len(expected_ks):
        return None
    wav_dir = cond_dir / "wavs"
    if not wav_dir.is_dir():
        return None
    for k in expected_ks:
        if not (wav_dir / f"{int(k):03d}.wav").is_file():
            return None
    return meta


def _is_score_complete(
    cond_dir: Path,
    expected_ks: list[int],
    *,
    skip_asr: bool,
) -> dict[str, Any] | None:
    rec = B.read_json_safe(cond_dir / "condition_result.json")
    if rec is None or rec.get("status") != "ok":
        return None
    if int(rec.get("n_scored") or 0) < len(expected_ks):
        return None
    if rec.get("v2_tone_bacc_2class") is None and rec.get("eval_v2") is None:
        return None
    if not skip_asr and (rec.get("cer_pct") is None or str(rec.get("asr_error") or "").strip()):
        return None
    return rec


def _measure_wav_dir_durations(wav_dir: Path, ks: list[int]) -> dict[str, float | None]:
    durs: list[float] = []
    for k in ks:
        p = wav_dir / f"{int(k):03d}.wav"
        if p.is_file():
            try:
                info = sf.info(str(p))
                if info.samplerate > 0:
                    durs.append(info.frames / float(info.samplerate))
            except Exception:
                pass
    if not durs:
        return {"mean_duration_secs": None, "median_duration_secs": None}
    arr = np.asarray(durs, dtype=float)
    return {
        "mean_duration_secs": round(float(np.mean(arr)), 4),
        "median_duration_secs": round(float(np.median(arr)), 4),
    }


# ---------------------------------------------------------------------------
# Generic Resumable Fail-Isolated Plan Runner (`--phase synth | score | all`)
# ---------------------------------------------------------------------------
def run_plan_synth(
    plan: dict[str, Any],
    *,
    out_dir: Path | None = None,
    drive_out_dir: Path | None = None,
    sentences_path: Path | None = None,
    device: str = "cuda",
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
    cu_spent_before: float = 0.0,
    force: bool = False,
    model_loader_fn: Callable[..., tuple[Any, int, float]] | None = None,
    torch_mod: Any = None,
    lang_map_mod: Any = None,
    gen_config_cls: Any = None,
    trim_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute `--phase synth` for any Wave 1 plan, grouping by unique checkpoint."""
    t_session = time.perf_counter()
    resolved_out = Path(out_dir) if out_dir is not None else Path(plan["out_dir"])
    resolved_out.mkdir(parents=True, exist_ok=True)
    if drive_out_dir is not None:
        drive_out_dir = Path(drive_out_dir)
        drive_out_dir.mkdir(parents=True, exist_ok=True)

    sents_path = Path(sentences_path) if sentences_path is not None else Path(plan.get("sentences_path") or DEFAULT_SENTENCES)
    all_sentences = B.load_sentences(sents_path)
    conditions = list(plan.get("conditions") or [])
    loader = model_loader_fn or load_omnivoice_model

    metas_by_name: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    resumed_count = 0

    for cond in conditions:
        cname = str(cond["condition"])
        ks = [int(k) for k in (cond.get("ks") or plan.get("ks") or SCREEN_10_KS)]
        cond_local = resolved_out / cname
        cond_drive = (drive_out_dir / cname) if drive_out_dir is not None else None
        cond_local.mkdir(parents=True, exist_ok=True)

        if not force:
            existing = None
            from_drive = False
            if cond_drive is not None:
                existing = _is_synth_complete(cond_drive, ks)
                if existing is not None:
                    from_drive = True
            if existing is None:
                existing = _is_synth_complete(cond_local, ks)
            if existing is not None:
                if from_drive and cond_drive is not None:
                    B.sync_dir_atomic(cond_drive, cond_local)
                    existing = B.read_json_safe(cond_local / "gen_meta.json") or existing
                elif cond_drive is not None:
                    B.sync_dir_atomic(cond_local, cond_drive)
                existing["wav_dir"] = str(cond_local / "wavs")
                existing["cond_dir"] = str(cond_local)
                metas_by_name[cname] = existing
                resumed_count += 1
                print(f"[resume:synth] skipping completed condition: {cname}", flush=True)
                continue

        pending.append(cond)

    def _cu_now() -> float:
        return float(cu_spent_before) + B._est_cu(time.perf_counter() - t_session, cu_per_hour)

    def _record_non_ok(
        cond: dict[str, Any],
        *,
        status: str,
        error: str,
        error_stage: str,
        tb: str = "",
    ) -> None:
        cname = str(cond["condition"])
        cond_local = resolved_out / cname
        cond_drive = (drive_out_dir / cname) if drive_out_dir is not None else None
        cond_local.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": "stage3_wave1_gen_meta.v1",
            "condition": cname,
            "status": status,
            "error": error[:1000],
            "error_stage": error_stage,
            "stage": str(cond.get("stage") or ""),
            "eval_split": str(cond.get("eval_split") or ""),
            "ks": [int(k) for k in (cond.get("ks") or plan.get("ks") or SCREEN_10_KS)],
            "mode": str(cond.get("mode") or "full"),
            "ckpt_tag": str(cond.get("ckpt_tag") or ""),
            "checkpoint_dir": str(cond.get("checkpoint_dir") or ""),
            "base_ckpt_dir": cond.get("base_ckpt_dir"),
            "step": cond.get("step"),
            "ref_name": str(cond.get("ref_name") or "none"),
            "ref_wav": cond.get("ref_wav"),
            "ref_wav_source": cond.get("ref_wav"),
            "ref_text": cond.get("ref_text"),
            "ref_target_dbfs": cond.get("ref_target_dbfs"),
            "language": str(cond.get("language") or OMNIVOICE_GHANA_LANG),
            "denoise": bool(cond.get("denoise", False)),
            "clean_trim": bool(cond.get("clean_trim", True)),
            "speed": float(cond.get("speed", DEFAULT_SPEED)),
            "seed": int(cond.get("seed", DEFAULT_SEED)),
            "n_clips": 0,
            "expected_n": len(cond.get("ks") or plan.get("ks") or SCREEN_10_KS),
            "wav_dir": str(cond_local / "wavs"),
            "cond_dir": str(cond_local),
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        B.write_json_atomic(cond_local / "gen_meta.json", meta)
        if status == "error":
            B.write_json_atomic(cond_local / "error.json", {**meta, "traceback": tb})
        if cond_drive is not None:
            B.sync_dir_atomic(cond_local, cond_drive)
        metas_by_name[cname] = meta

    n_model_loads = 0
    grouped = group_conditions_by_checkpoint(pending)

    for (mode, ckpt_dir, base_ckpt_dir), grp_conds in grouped:
        cur_cu = _cu_now()
        if cu_cap > 0 and cur_cu >= float(cu_cap):
            msg = f"CU cap reached ({cur_cu:.3f} >= {cu_cap:.2f}); skipping checkpoint group {ckpt_dir}"
            print(f"[budget:synth] {msg}", flush=True)
            for cond in grp_conds:
                _record_non_ok(cond, status="skipped_cu_cap", error=msg, error_stage="cu_cap")
            continue

        lang_code = str(grp_conds[0].get("language") or OMNIVOICE_GHANA_LANG)
        print(
            f"\n=== [synth:load] mode={mode} ckpt={ckpt_dir} ({len(grp_conds)} conditions) ===",
            flush=True,
        )
        model = None
        try:
            load_kw: dict[str, Any] = {
                "mode": mode,
                "base_ckpt_dir": base_ckpt_dir or None,
                "device": device,
                "lang_code": lang_code,
            }
            if B._callable_accepts_param(loader, "torch_mod"):
                load_kw["torch_mod"] = torch_mod
            if B._callable_accepts_param(loader, "lang_map_mod"):
                load_kw["lang_map_mod"] = lang_map_mod
            model, sr, load_secs = loader(ckpt_dir, **load_kw)
            n_model_loads += 1
        except Exception as exc:
            err = repr(exc)
            tb = traceback.format_exc()
            print(f"  [ERROR] checkpoint load failed ({ckpt_dir}): {err} (fail-isolated; continuing)", flush=True)
            for cond in grp_conds:
                _record_non_ok(cond, status="error", error=err, error_stage="model_load", tb=tb)
            _free_model_memory(torch_mod=torch_mod)
            continue

        try:
            for c_idx, cond in enumerate(grp_conds):
                cname = str(cond["condition"])
                cur_cu = _cu_now()
                if cu_cap > 0 and cur_cu >= float(cu_cap):
                    msg = f"CU cap reached ({cur_cu:.3f} >= {cu_cap:.2f}); skipping {cname}"
                    print(f"[budget:synth] {msg}", flush=True)
                    _record_non_ok(cond, status="skipped_cu_cap", error=msg, error_stage="cu_cap")
                    continue

                ks = [int(k) for k in (cond.get("ks") or plan.get("ks") or SCREEN_10_KS)]
                run_sents = W0.filter_sentences_by_ks(all_sentences, ks)
                cond_local = resolved_out / cname
                cond_drive = (drive_out_dir / cname) if drive_out_dir is not None else None
                try:
                    meta = synthesize_condition_with_model(
                        model=model,
                        sr=sr,
                        cond=cond,
                        sentences=run_sents,
                        cond_dir=cond_local,
                        device=device,
                        cu_per_hour=cu_per_hour,
                        model_load_secs=load_secs if c_idx == 0 else 0.0,
                        torch_mod=torch_mod,
                        lang_map_mod=lang_map_mod,
                        gen_config_cls=gen_config_cls,
                        trim_kwargs=trim_kwargs,
                    )
                    metas_by_name[cname] = meta
                    if cond_drive is not None:
                        B.sync_dir_atomic(cond_local, cond_drive)
                except Exception as exc:
                    err = repr(exc)
                    tb = traceback.format_exc()
                    print(f"  [ERROR] synth failed for {cname}: {err} (fail-isolated; continuing)", flush=True)
                    _record_non_ok(cond, status="error", error=err, error_stage="synth", tb=tb)
        finally:
            del model
            _free_model_memory(torch_mod=torch_mod)

    session_wall = time.perf_counter() - t_session
    ordered_metas = [metas_by_name[str(c["condition"])] for c in conditions if str(c["condition"]) in metas_by_name]
    manifest = {
        "schema_version": "stage3_wave1_synth_manifest.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan_type": plan.get("plan_type"),
        "out_dir": str(resolved_out),
        "n_model_loads": n_model_loads,
        "resumed_count": resumed_count,
        "counts": {
            "total": len(ordered_metas),
            "ok": sum(1 for m in ordered_metas if m.get("status") == "ok"),
            "errored": sum(1 for m in ordered_metas if m.get("status") == "error"),
            "skipped": sum(1 for m in ordered_metas if str(m.get("status", "")).startswith("skipped")),
        },
        "compute": {
            "cu_per_hour": float(cu_per_hour),
            "cu_cap": float(cu_cap),
            "cu_spent_before": round(float(cu_spent_before), 4),
            "session_wall_secs": round(session_wall, 2),
            "session_est_cu": B._est_cu(session_wall, cu_per_hour),
            "cumulative_est_cu": round(float(cu_spent_before) + B._est_cu(session_wall, cu_per_hour), 4),
        },
        "conditions": ordered_metas,
    }
    B.write_json_atomic(resolved_out / "synth_manifest.json", manifest)
    if drive_out_dir is not None:
        B.copy_file_atomic(resolved_out / "synth_manifest.json", drive_out_dir / "synth_manifest.json")
    return manifest


def _extract_v2_fields(v2_summary: dict[str, Any]) -> dict[str, Any]:
    """Extract Eval v2 headline + slice + Tier-4 guardrail fields into a flat/structured dict."""
    ov = v2_summary.get("overall") or {}
    t4 = v2_summary.get("tier4_guardrail") or {}
    t4m = t4.get("on_means") or {}
    raw_slices = v2_summary.get("slices") or {}

    slices_compact: dict[str, dict[str, Any]] = {}
    for sname in EVAL_V2_SLICES:
        sl = raw_slices.get(sname)
        if not isinstance(sl, dict):
            continue
        slices_compact[sname] = {
            "n_ok": sl.get("n_ok", 0),
            "expected_n": sl.get("expected_n", 0),
            "tone_bacc_2class_mean": sl.get("tone_bacc_2class_mean"),
            "v2_tone_bacc_3class_mean": sl.get("v2_tone_bacc_3class_mean"),
            "locked_tone_bacc_mean": sl.get("locked_tone_bacc_mean"),
            "unit_r_mean": sl.get("unit_r_mean"),
            "frame_r_mean": sl.get("frame_r_mean"),
            "trans_r_mean": sl.get("trans_r_mean"),
            "big_sign_acc_mean": sl.get("big_sign_acc_mean"),
            "hnr_db_mean": sl.get("hnr_db_mean"),
            "pitch_glitch_rate_mean": sl.get("pitch_glitch_rate_mean"),
            "tier4_clip_all_pass_rate": sl.get("tier4_clip_all_pass_rate"),
        }

    out: dict[str, Any] = {
        "v2_tone_bacc_2class": ov.get("tone_bacc_2class_mean"),
        "v2_tone_bacc_2class_median": ov.get("tone_bacc_2class_median"),
        "v2_tone_bacc_2class_sd": ov.get("tone_bacc_2class_sd"),
        "v2_tone_bacc_3class": ov.get("v2_tone_bacc_3class_mean"),
        "v2_unit_r": ov.get("unit_r_mean"),
        "v2_frame_r": ov.get("frame_r_mean"),
        "v2_trans_r": ov.get("trans_r_mean"),
        "v2_big_sign_acc": ov.get("big_sign_acc_mean"),
        "hnr_db": ov.get("hnr_db_mean"),
        "pitch_glitch_rate": ov.get("pitch_glitch_rate_mean"),
        "artic_rate_nuclei_s": ov.get("artic_rate_nuclei_s_mean"),
        "rf_range_st": ov.get("rf_range_st_mean"),
        "rf_resid_sd": ov.get("rf_resid_sd_mean"),
        "spectral_slope_db_khz": ov.get("spectral_slope_db_khz_mean"),
        "active_rms_dbfs": ov.get("active_rms_dbfs_mean"),
        "tier4_pass_count": t4m.get("tier4_pass_count"),
        "tier4_all_pass": t4m.get("tier4_all_pass"),
        "tier4_clip_pass_rate": t4.get("clip_all_pass_rate"),
        "tier4_clip_mean_pass_count": t4.get("clip_mean_pass_count"),
        "slices": slices_compact,
    }
    for sname in ("asante_clean_18", "asante_normal_9", "clean_ear_6", "strict_clean_4"):
        sl = slices_compact.get(sname) or {}
        out[f"{sname}_tone_bacc_2class"] = sl.get("tone_bacc_2class_mean")
        out[f"{sname}_unit_r"] = sl.get("unit_r_mean")
    return out


def _compute_multiseed_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-seed mean/SD/min/max summary for Stage C multiseed stability runs."""
    ok = [r for r in records if r.get("status") == "ok"]
    metrics = (
        "v2_tone_bacc_2class",
        "v2_unit_r",
        "tone_bacc_mean",
        "cer_pct",
        "wer_pct",
        "hnr_db",
        "pitch_glitch_rate",
        "tier4_clip_pass_rate",
        "mean_duration_secs",
        "rtf",
    )
    stats: dict[str, Any] = {
        "n_seeds_total": len(records),
        "n_seeds_ok": len(ok),
        "seeds": sorted(int(r["seed"]) for r in ok if r.get("seed") is not None),
        "metrics": {},
    }
    for col in metrics:
        vals = [v for v in (_finite_float(r.get(col)) for r in ok) if v is not None]
        if not vals:
            stats["metrics"][col] = {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
        else:
            arr = np.asarray(vals, dtype=float)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            stats["metrics"][col] = {
                "mean": round(float(np.mean(arr)), 4),
                "sd": round(sd, 4),
                "min": round(float(np.min(arr)), 4),
                "max": round(float(np.max(arr)), 4),
                "n": int(len(arr)),
            }
    return stats


def _format_plan_results_markdown(results_obj: dict[str, Any]) -> str:
    """Render a compact Markdown leaderboard for a scored Wave 1 plan."""
    title = str(results_obj.get("plan_type") or "wave1_plan")
    counts = results_obj.get("counts") or {}
    lines = [
        f"# Stage 3 Wave 1 — `{title}` Results",
        "",
        f"Generated: `{results_obj.get('generated_utc')}` | Split: `{results_obj.get('eval_split')}` | "
        f"OK: `{counts.get('ok', 0)}/{counts.get('total', 0)}` | "
        f"CER <= `{results_obj.get('cer_guardrail_pct', CER_GUARDRAIL_PCT)}%`: `{counts.get('cer_guardrail_passed', 0)}`",
        "",
        "| Rank | Condition | Mode | Step | Ref | Denoise | **v2 2-cl `bacc`** | **`unit_r`** | `asante_18` | `normal_9` | `ear_6` | `strict_4` | Legacy `bacc` | Griot CER | HNR (dB) | T4 Clip Pass | Glitch | Dur (s) | RTF |",
        "|---:|---|---|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_obj.get("conditions") or []:
        rank_s = str(r["rank"]) if r.get("rank") is not None else "—"
        step_s = str(r["step"]) if r.get("step") is not None else "—"
        if r.get("status") != "ok":
            lines.append(
                f"| {rank_s} | `{r['condition']}` | {r.get('mode', '—')} | {step_s} | {r.get('ref_name', '—')} | "
                f"{r.get('denoise', '—')} | `{r.get('status', 'error')}` | — | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        t4_rate = _finite_float(r.get("tier4_clip_pass_rate"))
        t4_s = f"{100.0 * t4_rate:.1f}%" if t4_rate is not None else "—"
        lines.append(
            f"| {rank_s} | `{r['condition']}` | {r.get('mode', '—')} | {step_s} | {r.get('ref_name', '—')} | "
            f"{'on' if r.get('denoise') else 'off'} | "
            f"**{B._fmt_num(r.get('v2_tone_bacc_2class'), '.4f')}** | "
            f"**{B._fmt_num(r.get('v2_unit_r'), '.4f')}** | "
            f"{B._fmt_num(r.get('asante_clean_18_tone_bacc_2class'), '.4f')} | "
            f"{B._fmt_num(r.get('asante_normal_9_tone_bacc_2class'), '.4f')} | "
            f"{B._fmt_num(r.get('clean_ear_6_tone_bacc_2class'), '.4f')} | "
            f"{B._fmt_num(r.get('strict_clean_4_tone_bacc_2class'), '.4f')} | "
            f"{B._fmt_num(r.get('tone_bacc_mean'), '.4f')} | "
            f"{B._fmt_num(r.get('cer_pct'), '.2f', '%')} | "
            f"{B._fmt_num(r.get('hnr_db'), '.2f')} | "
            f"{t4_s} | "
            f"{B._fmt_num(r.get('pitch_glitch_rate'), '.4f')} | "
            f"{B._fmt_num(r.get('mean_duration_secs'), '.2f')} | "
            f"{B._fmt_num(r.get('rtf'), '.3f')} |"
        )
    lines.append("")

    ms = results_obj.get("multiseed_stats")
    if isinstance(ms, dict) and ms.get("n_seeds_ok", 0) > 0:
        m = ms["metrics"]
        lines.extend(
            [
                "## 3-Seed Stability Summary",
                "",
                f"- Seeds: `{ms.get('seeds')}` (`{ms['n_seeds_ok']}/{ms['n_seeds_total']}` ok)",
                f"- Eval v2 2-cl `tone_bacc`: `{B._fmt_num(m['v2_tone_bacc_2class']['mean'], '.4f')} ± {B._fmt_num(m['v2_tone_bacc_2class']['sd'], '.4f')}`",
                f"- Eval v2 `unit_r`: `{B._fmt_num(m['v2_unit_r']['mean'], '.4f')} ± {B._fmt_num(m['v2_unit_r']['sd'], '.4f')}`",
                f"- Griot CER: `{B._fmt_num(m['cer_pct']['mean'], '.2f', '%')} ± {B._fmt_num(m['cer_pct']['sd'], '.2f', '%')}`",
                f"- Mean duration: `{B._fmt_num(m['mean_duration_secs']['mean'], '.2f', 's')} ± {B._fmt_num(m['mean_duration_secs']['sd'], '.2f', 's')}`",
                "",
            ]
        )
    return "\n".join(lines)


def run_plan_score(
    plan: dict[str, Any],
    *,
    out_dir: Path | None = None,
    out_results_path: Path | None = None,
    drive_out_dir: Path | None = None,
    sentences_path: Path | None = None,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    asr_device: str = "cpu",
    griot_dir: str | None = None,
    skip_asr: bool = False,
    workers: int = 2,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float | None = None,
    cu_spent_before: float = 0.0,
    force: bool = False,
    asr_transcribe_fn: Callable[[np.ndarray, dict[str, Any]], str] | None = None,
    eval_gate_fn: Callable[..., dict[str, Any]] | None = None,
    eval_v2_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute `--phase score` in base Python (Griot ASR + stage3_eval_gate + stage3_eval_v2)."""
    t_score_start = time.perf_counter()
    gate_runner = eval_gate_fn
    if gate_runner is None:
        import stage3_eval_gate as G

        gate_runner = G.run_eval
    v2_runner = eval_v2_fn
    if v2_runner is None:
        import stage3_eval_v2 as V2

        v2_runner = V2.run_eval_v2

    resolved_out = Path(out_dir) if out_dir is not None else Path(plan["out_dir"])
    resolved_out.mkdir(parents=True, exist_ok=True)
    if drive_out_dir is not None:
        drive_out_dir = Path(drive_out_dir)
        drive_out_dir.mkdir(parents=True, exist_ok=True)

    sents_path = Path(sentences_path) if sentences_path is not None else Path(plan.get("sentences_path") or DEFAULT_SENTENCES)
    all_sentences = B.load_sentences(sents_path)
    conditions = list(plan.get("conditions") or [])

    records: list[dict[str, Any]] = []
    asr_queue: list[tuple[dict[str, Any], list[dict[str, Any]], Path, Path, Path | None]] = []

    for cond in conditions:
        cname = str(cond["condition"])
        ks = [int(k) for k in (cond.get("ks") or plan.get("ks") or SCREEN_10_KS)]
        run_sents = W0.filter_sentences_by_ks(all_sentences, ks)
        eval_split = str(cond.get("eval_split") or plan.get("eval_split") or "screen_10")

        cond_local = resolved_out / cname
        cond_drive = (drive_out_dir / cname) if drive_out_dir is not None else None
        cond_local.mkdir(parents=True, exist_ok=True)

        # Pull synthesized outputs from Drive if local wavs/gen_meta missing
        if cond_drive is not None and not (cond_local / "gen_meta.json").is_file() and (cond_drive / "gen_meta.json").is_file():
            B.sync_dir_atomic(cond_drive, cond_local)

        # Score resumability
        if not force:
            existing = None
            if cond_drive is not None:
                existing = _is_score_complete(cond_drive, ks, skip_asr=skip_asr)
                if existing is not None:
                    B.sync_dir_atomic(cond_drive, cond_local)
                    existing = B.read_json_safe(cond_local / "condition_result.json") or existing
            if existing is None:
                existing = _is_score_complete(cond_local, ks, skip_asr=skip_asr)
            if existing is not None:
                print(f"[resume:score] skipping completed condition: {cname}", flush=True)
                existing["wav_dir"] = str(cond_local / "wavs")
                existing["cond_dir"] = str(cond_local)
                records.append(existing)
                continue

        if cu_cap is not None:
            elapsed_cu = ((time.perf_counter() - t_score_start) / 3600.0) * float(cu_per_hour)
            if (float(cu_spent_before) + elapsed_cu) >= float(cu_cap):
                rec = {
                    "condition": cname,
                    "stage": str(cond.get("stage") or plan.get("plan_type") or ""),
                    "eval_split": eval_split,
                    "ks": ks,
                    "mode": str(cond.get("mode") or "full"),
                    "ckpt_tag": str(cond.get("ckpt_tag") or ""),
                    "checkpoint_dir": str(cond.get("checkpoint_dir") or ""),
                    "base_ckpt_dir": cond.get("base_ckpt_dir"),
                    "step": cond.get("step"),
                    "ref_name": str(cond.get("ref_name") or "none"),
                    "denoise": bool(cond.get("denoise", False)),
                    "clean_trim": bool(cond.get("clean_trim", True)),
                    "speed": float(cond.get("speed", DEFAULT_SPEED)),
                    "seed": int(cond.get("seed", DEFAULT_SEED)),
                    "status": "skipped_cu_cap",
                    "error_stage": "score",
                    "error": f"CU cap reached during score ({float(cu_spent_before) + elapsed_cu:.3f} >= {float(cu_cap):.3f})",
                    "gate_verdict": "SKIPPED",
                    "wav_dir": str(cond_local / "wavs"),
                    "cond_dir": str(cond_local),
                }
                B.write_json_atomic(cond_local / "condition_result.json", rec)
                if cond_drive is not None:
                    B.sync_dir_atomic(cond_local, cond_drive)
                records.append(rec)
                print(f"[cu-cap:score] skipping {cname}: {rec['error']}", flush=True)
                continue

        gen_meta = B.read_json_safe(cond_local / "gen_meta.json") or {}
        if gen_meta and gen_meta.get("status") not in (None, "ok"):
            rec = {
                "condition": cname,
                "stage": str(cond.get("stage") or plan.get("plan_type") or ""),
                "eval_split": eval_split,
                "ks": ks,
                "mode": str(cond.get("mode") or gen_meta.get("mode") or "full"),
                "ckpt_tag": str(cond.get("ckpt_tag") or gen_meta.get("ckpt_tag") or ""),
                "checkpoint_dir": str(cond.get("checkpoint_dir") or gen_meta.get("checkpoint_dir") or ""),
                "base_ckpt_dir": cond.get("base_ckpt_dir") or gen_meta.get("base_ckpt_dir"),
                "step": cond.get("step") if cond.get("step") is not None else gen_meta.get("step"),
                "ref_name": str(cond.get("ref_name") or gen_meta.get("ref_name") or "none"),
                "ref_wav": gen_meta.get("ref_wav") or cond.get("ref_wav"),
                "ref_wav_source": gen_meta.get("ref_wav_source") or cond.get("ref_wav"),
                "ref_text": gen_meta.get("ref_text") or cond.get("ref_text"),
                "ref_target_dbfs": cond.get("ref_target_dbfs"),
                "language": str(cond.get("language") or OMNIVOICE_GHANA_LANG),
                "denoise": bool(cond.get("denoise", gen_meta.get("denoise", False))),
                "clean_trim": bool(cond.get("clean_trim", gen_meta.get("clean_trim", True))),
                "speed": float(cond.get("speed", gen_meta.get("speed", DEFAULT_SPEED))),
                "seed": int(cond.get("seed", gen_meta.get("seed", DEFAULT_SEED))),
                "status": str(gen_meta.get("status")),
                "error_stage": str(gen_meta.get("error_stage") or "synth"),
                "error": str(gen_meta.get("error") or ""),
                "gate_verdict": "SKIPPED" if str(gen_meta.get("status")).startswith("skipped") else "ERROR",
                "wav_dir": str(cond_local / "wavs"),
                "cond_dir": str(cond_local),
            }
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)
            records.append(rec)
            continue

        wav_dir = cond_local / "wavs"
        if not wav_dir.is_dir() or not any(wav_dir.glob("*.wav")):
            err = f"Missing synthesized WAV directory for {cname}: {wav_dir}"
            rec = {
                "condition": cname,
                "stage": str(cond.get("stage") or plan.get("plan_type") or ""),
                "eval_split": eval_split,
                "ks": ks,
                "mode": str(cond.get("mode") or "full"),
                "ckpt_tag": str(cond.get("ckpt_tag") or ""),
                "checkpoint_dir": str(cond.get("checkpoint_dir") or ""),
                "base_ckpt_dir": cond.get("base_ckpt_dir"),
                "step": cond.get("step"),
                "ref_name": str(cond.get("ref_name") or "none"),
                "denoise": bool(cond.get("denoise", False)),
                "clean_trim": bool(cond.get("clean_trim", True)),
                "speed": float(cond.get("speed", DEFAULT_SPEED)),
                "seed": int(cond.get("seed", DEFAULT_SEED)),
                "status": "error",
                "error_stage": "missing_wavs",
                "error": err,
                "gate_verdict": "ERROR",
                "wav_dir": str(wav_dir),
                "cond_dir": str(cond_local),
            }
            B.write_json_atomic(cond_local / "error.json", rec)
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)
            records.append(rec)
            continue

        sub_sents_path = (
            sents_path
            if len(run_sents) == len(all_sentences)
            else B.write_json_atomic(cond_local / "eval_sentences.json", run_sents)
        )

        try:
            gate_summary = gate_runner(
                sentences_path=sub_sents_path,
                cand_dir=wav_dir,
                out_dir=cond_local,
                baseline_csv=Path(baseline_csv),
                baseline_set="f5v2_ref_bible",
                real_parquet=Path(real_parquet) if real_parquet else None,
                real_dir=Path(real_dir) if real_dir else None,
                set_name=cname,
                workers=int(workers),
                synth_meta=gen_meta or None,
                run_griot_asr=False,
            )
            v2_summary = v2_runner(
                cand_dir=wav_dir,
                out_dir=cond_local / "eval_v2",
                sentences_path=sub_sents_path,
                ref_dir=Path(real_dir) if real_dir else None,
                real_parquet=Path(real_parquet) if real_parquet else None,
                set_name=cname,
                workers=int(workers),
                baseline_csv=Path(baseline_csv) if baseline_csv else None,
            )

            v2_fields = _extract_v2_fields(v2_summary)
            sidebar = gate_summary.get("sidebar") or {}
            trimmed = sidebar.get("trimmed_gold_L_ge_3") or {}
            vs_bible = (sidebar.get("vs_f5v2_ref_bible") or {}).get("paired") or gate_summary.get("paired") or {}
            vs_s4 = (sidebar.get("vs_f5v2_ref_waxal_s4") or {}).get("paired") or {}

            is_locked30 = eval_split == "locked_30" and int(gate_summary["expected_n"]) >= 30
            raw_verdict = str((gate_summary.get("gate") or {}).get("verdict") or "FAIL")
            verdict = raw_verdict if is_locked30 else f"SCREEN_{raw_verdict}"

            fallback_durs = (
                _measure_wav_dir_durations(wav_dir, ks)
                if gen_meta.get("mean_duration_secs") is None
                else {}
            )

            rec = {
                "condition": cname,
                "stage": str(cond.get("stage") or plan.get("plan_type") or ""),
                "eval_split": eval_split,
                "ks": ks,
                "mode": str(cond.get("mode") or gen_meta.get("mode") or "full"),
                "ckpt_tag": str(cond.get("ckpt_tag") or gen_meta.get("ckpt_tag") or ""),
                "checkpoint_dir": str(cond.get("checkpoint_dir") or gen_meta.get("checkpoint_dir") or ""),
                "base_ckpt_dir": cond.get("base_ckpt_dir") or gen_meta.get("base_ckpt_dir"),
                "step": cond.get("step") if cond.get("step") is not None else gen_meta.get("step"),
                "ref_name": str(cond.get("ref_name") or gen_meta.get("ref_name") or "none"),
                "ref_wav": gen_meta.get("ref_wav") or cond.get("ref_wav"),
                "ref_wav_source": gen_meta.get("ref_wav_source") or cond.get("ref_wav"),
                "ref_text": gen_meta.get("ref_text") or cond.get("ref_text"),
                "ref_target_dbfs": cond.get("ref_target_dbfs"),
                "language": str(cond.get("language") or gen_meta.get("language") or OMNIVOICE_GHANA_LANG),
                "denoise": bool(cond.get("denoise", gen_meta.get("denoise", False))),
                "clean_trim": bool(cond.get("clean_trim", gen_meta.get("clean_trim", True))),
                "speed": float(cond.get("speed", gen_meta.get("speed", DEFAULT_SPEED))),
                "num_step": int(cond.get("num_step", gen_meta.get("num_step", DEFAULT_NUM_STEP))),
                "guidance_scale": float(cond.get("guidance_scale", gen_meta.get("guidance_scale", DEFAULT_GUIDANCE))),
                "t_shift": float(cond.get("t_shift", gen_meta.get("t_shift", DEFAULT_T_SHIFT))),
                "seed": int(cond.get("seed", gen_meta.get("seed", DEFAULT_SEED))),
                "status": "ok",
                "error": "",
                "n_scored": int(gate_summary["n_scored"]),
                "expected_n": int(gate_summary["expected_n"]),
                # Legacy 3-class stage3_eval_gate metrics
                "tone_bacc_mean": gate_summary["candidate"]["tone_bacc_mean"],
                "tone_bacc_sd": gate_summary["candidate"]["tone_bacc_sd"],
                "tone_bacc_median": gate_summary["candidate"].get("tone_bacc_median"),
                "trimmed_tone_bacc_mean": trimmed.get("tone_bacc_mean"),
                "unit_r_mean": gate_summary["candidate"].get("unit_r_mean"),
                "frame_r_mean": gate_summary["candidate"].get("frame_r_mean"),
                "mean_diff_vs_bible": vs_bible.get("mean_diff"),
                "wilcoxon_p_vs_bible": vs_bible.get("wilcoxon_p"),
                "mean_diff_vs_waxal_s4": vs_s4.get("mean_diff"),
                "wilcoxon_p_vs_waxal_s4": vs_s4.get("wilcoxon_p"),
                "gate_passed": bool((gate_summary.get("gate") or {}).get("passed")) if is_locked30 else False,
                "gate_verdict": verdict,
                # Eval v2 metrics (2-cl H/L, unit_r, slices, HNR, Tier-4, pitch glitch)
                **v2_fields,
                "eval_v2": v2_fields,
                # Griot ASR (populated in single-load pass below)
                "cer_pct": None,
                "wer_pct": None,
                "cer_guardrail_passed": None,
                "asr_error": "",
                # Synthesis timing / duration / VRAM from gen_meta.json
                "mean_duration_secs": gen_meta.get("mean_duration_secs", fallback_durs.get("mean_duration_secs")),
                "median_duration_secs": gen_meta.get("median_duration_secs", fallback_durs.get("median_duration_secs")),
                "mean_raw_duration_secs": gen_meta.get("mean_raw_duration_secs"),
                "median_raw_duration_secs": gen_meta.get("median_raw_duration_secs"),
                "mean_trimmed_secs": gen_meta.get("mean_trimmed_secs"),
                "rtf": gen_meta.get("rtf"),
                "raw_rtf": gen_meta.get("raw_rtf"),
                "total_synth_secs": gen_meta.get("total_synth_secs"),
                "total_audio_secs": gen_meta.get("total_audio_secs"),
                "peak_vram_gb": gen_meta.get("peak_vram_gb"),
                "gpu_name": gen_meta.get("gpu_name"),
                "est_cu": gen_meta.get("est_cu"),
                "sample_rate": gen_meta.get("sample_rate", DEFAULT_SR),
                "wav_dir": str(wav_dir),
                "cond_dir": str(cond_local),
                "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            records.append(rec)
            asr_queue.append((rec, run_sents, wav_dir, cond_local, cond_drive))
        except Exception as exc:
            err = repr(exc)
            rec = {
                "condition": cname,
                "stage": str(cond.get("stage") or plan.get("plan_type") or ""),
                "eval_split": eval_split,
                "ks": ks,
                "mode": str(cond.get("mode") or "full"),
                "ckpt_tag": str(cond.get("ckpt_tag") or ""),
                "checkpoint_dir": str(cond.get("checkpoint_dir") or ""),
                "base_ckpt_dir": cond.get("base_ckpt_dir"),
                "step": cond.get("step"),
                "ref_name": str(cond.get("ref_name") or "none"),
                "denoise": bool(cond.get("denoise", False)),
                "clean_trim": bool(cond.get("clean_trim", True)),
                "speed": float(cond.get("speed", DEFAULT_SPEED)),
                "seed": int(cond.get("seed", DEFAULT_SEED)),
                "status": "error",
                "error_stage": "score",
                "error": err[:500],
                "gate_verdict": "ERROR",
                "wav_dir": str(wav_dir),
                "cond_dir": str(cond_local),
            }
            B.write_json_atomic(cond_local / "error.json", {**rec, "traceback": traceback.format_exc()})
            B.write_json_atomic(cond_local / "condition_result.json", rec)
            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)
            records.append(rec)
            print(f"  [ERROR] scoring failed for {cname}: {err} (fail-isolated; continuing)", flush=True)

    # Single-load Griot-nano-1 ASR across all pending ok conditions
    if not skip_asr and asr_queue:
        W0._score_asr_batch_single_load(
            asr_queue,
            device=asr_device,
            griot_dir=griot_dir,
            asr_transcribe_fn=asr_transcribe_fn,
        )
    elif asr_queue and drive_out_dir is not None:
        for _, _, _, cond_local, cond_drive in asr_queue:
            if cond_drive is not None:
                B.sync_dir_atomic(cond_local, cond_drive)

    # Compute CER guardrail flag and persist updated condition_result.json
    for rec in records:
        if rec.get("status") == "ok":
            rec["cer_guardrail_passed"] = _cer_guardrail_passed(rec, cer_guardrail_pct)
            cdir = Path(str(rec.get("cond_dir") or (resolved_out / rec["condition"])))
            if cdir.is_dir():
                B.write_json_atomic(cdir / "condition_result.json", rec)
                if drive_out_dir is not None:
                    B.copy_file_atomic(cdir / "condition_result.json", drive_out_dir / rec["condition"] / "condition_result.json")

    ranked = sorted(records, key=lambda r: rank_key_wave1(r, cer_guardrail_pct=cer_guardrail_pct))
    rank_i = 0
    for r in ranked:
        if r.get("status") == "ok":
            rank_i += 1
            r["rank"] = rank_i
        else:
            r["rank"] = None

    ok_ranked = [r for r in ranked if r.get("status") == "ok"]
    plan_type = str(plan.get("plan_type") or "wave1_plan")

    results_obj: dict[str, Any] = {
        "schema_version": "stage3_wave1_eval_results.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan_type": plan_type,
        "eval_split": plan.get("eval_split"),
        "ks": plan.get("ks"),
        "out_dir": str(resolved_out),
        "base_ckpt_dir": plan.get("base_ckpt_dir"),
        "recommended_denoise": plan.get("recommended_denoise"),
        "refs": plan.get("refs") or {},
        "cer_guardrail_pct": float(cer_guardrail_pct),
        "counts": {
            "total": len(ranked),
            "ok": len(ok_ranked),
            "errored": sum(1 for r in ranked if r.get("status") == "error"),
            "skipped": sum(1 for r in ranked if str(r.get("status", "")).startswith("skipped")),
            "cer_guardrail_passed": sum(1 for r in ok_ranked if r.get("cer_guardrail_passed")),
        },
        "winner": ok_ranked[0] if ok_ranked else None,
        "conditions": ranked,
        "conditions_by_name": {r["condition"]: r for r in ranked},
    }
    if plan_type == "stage_c_multiseed":
        results_obj["multiseed_stats"] = _compute_multiseed_stats(ranked)
        results_obj["source_winner"] = plan.get("source_winner")

    default_name_map = {
        "stage_a_screen": "screen_results.json",
        "stage_b_promote": "promote_results.json",
        "stage_c_multiseed": "multiseed_results.json",
        "phase0_ablate_zs": "zs_ablation_results.json",
    }
    res_path = (
        Path(out_results_path)
        if out_results_path is not None
        else (resolved_out / default_name_map.get(plan_type, f"{plan_type}_results.json"))
    )
    md_path = res_path.with_suffix(".md")
    md_text = _format_plan_results_markdown(results_obj)
    B.write_json_atomic(res_path, results_obj)
    B.write_text_atomic(md_path, md_text)
    if drive_out_dir is not None:
        B.copy_file_atomic(res_path, drive_out_dir / res_path.name)
        B.copy_file_atomic(md_path, drive_out_dir / md_path.name)
    return results_obj


# ---------------------------------------------------------------------------
# Phase 0 Zero-Shot Ablation Summary Builder
# ---------------------------------------------------------------------------
def build_zs_ablation_summary(
    results_obj: dict[str, Any],
    *,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> dict[str, Any]:
    """Produce `zs_ablation_summary.json` with optimal `denoise` & duration reduction stats."""
    by_name = dict(results_obj.get("conditions_by_name") or {})
    rec_denoise, rec_reason, denoise_cmp = select_recommended_denoise(
        by_name,
        cer_guardrail_pct=cer_guardrail_pct,
    )
    rec_twi968_name = "zs_twi968_denoise_on" if rec_denoise else "zs_twi968_denoise_off"

    raw_rec = by_name.get("zs_waxal_s4_raw") or {}
    rec_rec = by_name.get(rec_twi968_name) or {}
    raw_mean = _finite_float(raw_rec.get("mean_duration_secs"))
    raw_med = _finite_float(raw_rec.get("median_duration_secs"))
    new_mean = _finite_float(rec_rec.get("mean_duration_secs"))
    new_med = _finite_float(rec_rec.get("median_duration_secs"))

    by_cond_dur: dict[str, dict[str, Any]] = {}
    for cname, r in by_name.items():
        cm = _finite_float(r.get("mean_duration_secs"))
        cmed = _finite_float(r.get("median_duration_secs"))
        delta = round(raw_mean - cm, 4) if (raw_mean is not None and cm is not None) else None
        pct = round(100.0 * (raw_mean - cm) / raw_mean, 2) if (raw_mean and cm is not None) else None
        by_cond_dur[cname] = {
            "mean_duration_secs": cm,
            "median_duration_secs": cmed,
            "mean_raw_duration_secs": _finite_float(r.get("mean_raw_duration_secs")),
            "delta_vs_raw_secs": delta,
            "reduction_vs_raw_pct": pct,
        }

    duration_reduction = {
        "baseline_condition": "zs_waxal_s4_raw",
        "recommended_condition": rec_twi968_name,
        "raw_mean_duration_secs": raw_mean,
        "raw_median_duration_secs": raw_med,
        "recommended_mean_duration_secs": new_mean,
        "recommended_median_duration_secs": new_med,
        "mean_reduction_secs": round(raw_mean - new_mean, 4) if (raw_mean is not None and new_mean is not None) else None,
        "mean_reduction_pct": (
            round(100.0 * (raw_mean - new_mean) / raw_mean, 2)
            if (raw_mean and new_mean is not None)
            else None
        ),
        "median_reduction_secs": round(raw_med - new_med, 4) if (raw_med is not None and new_med is not None) else None,
        "median_reduction_pct": (
            round(100.0 * (raw_med - new_med) / raw_med, 2)
            if (raw_med and new_med is not None)
            else None
        ),
        "by_condition": by_cond_dur,
    }

    winner = results_obj.get("winner")
    return {
        "schema_version": "stage3_wave1_zs_ablation.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split": results_obj.get("eval_split"),
        "ks": results_obj.get("ks"),
        "checkpoint_dir": results_obj.get("base_ckpt_dir"),
        "refs": results_obj.get("refs") or {},
        "cer_guardrail_pct": float(cer_guardrail_pct),
        "recommended_denoise": rec_denoise,
        "recommended_denoise_reason": rec_reason,
        "denoise_comparison": denoise_cmp,
        "recommended_ref": PRIMARY_REF_NAME,
        "recommended_twi968_condition": rec_twi968_name,
        "best_zero_shot_condition": winner["condition"] if isinstance(winner, dict) else None,
        "best_zero_shot": winner,
        "duration_reduction": duration_reduction,
        "counts": results_obj.get("counts"),
        "conditions": results_obj.get("conditions") or [],
        "conditions_by_name": by_name,
    }


def _format_zs_ablation_markdown(zs_summary: dict[str, Any]) -> str:
    dr = zs_summary.get("duration_reduction") or {}
    lines = [
        "# Stage 3 Wave 1 — Phase 0 Zero-Shot Inference-Fix Ablation",
        "",
        f"- **Recommended `denoise`**: `{zs_summary['recommended_denoise']}` — {zs_summary['recommended_denoise_reason']}",
        f"- **Recommended primary ref**: `{zs_summary['recommended_ref']}` (`-20 dBFS`, `clean_trim=True`)",
        f"- **Duration reduction** (`zs_waxal_s4_raw` → `{dr.get('recommended_condition')}`): "
        f"`{B._fmt_num(dr.get('raw_mean_duration_secs'), '.2f', 's')}` → "
        f"`{B._fmt_num(dr.get('recommended_mean_duration_secs'), '.2f', 's')}` "
        f"(`-{B._fmt_num(dr.get('mean_reduction_secs'), '.2f', 's')}` / "
        f"`-{B._fmt_num(dr.get('mean_reduction_pct'), '.1f', '%')}`)",
        "",
    ]
    lines.append(_format_plan_results_markdown({"plan_type": "phase0_ablate_zs", **zs_summary}))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Finalize: Unified Wave 1 Summary, Best Model Export, & Paired Ear-Test WAVs
# ---------------------------------------------------------------------------
def _compact_winner_export(role: str, rec: dict[str, Any] | None) -> dict[str, Any] | None:
    if rec is None:
        return None
    return {
        "role": role,
        "condition": rec.get("condition"),
        "mode": rec.get("mode"),
        "ckpt_tag": rec.get("ckpt_tag"),
        "checkpoint_dir": rec.get("checkpoint_dir"),
        "base_ckpt_dir": rec.get("base_ckpt_dir"),
        "step": rec.get("step"),
        "ref_name": rec.get("ref_name"),
        "denoise": rec.get("denoise"),
        "clean_trim": rec.get("clean_trim"),
        "speed": rec.get("speed"),
        "eval_split": rec.get("eval_split"),
        "wav_dir": rec.get("wav_dir"),
        "metrics": {
            "v2_tone_bacc_2class": rec.get("v2_tone_bacc_2class"),
            "v2_unit_r": rec.get("v2_unit_r"),
            "v2_trans_r": rec.get("v2_trans_r"),
            "v2_big_sign_acc": rec.get("v2_big_sign_acc"),
            "locked_tone_bacc_mean": rec.get("tone_bacc_mean"),
            "locked_tone_bacc_median": rec.get("tone_bacc_median"),
            "wilcoxon_p_vs_bible": rec.get("wilcoxon_p_vs_bible"),
            "gate_verdict": rec.get("gate_verdict"),
            "cer_pct": rec.get("cer_pct"),
            "wer_pct": rec.get("wer_pct"),
            "cer_guardrail_passed": rec.get("cer_guardrail_passed"),
            "hnr_db": rec.get("hnr_db"),
            "pitch_glitch_rate": rec.get("pitch_glitch_rate"),
            "tier4_pass_count": rec.get("tier4_pass_count"),
            "tier4_clip_pass_rate": rec.get("tier4_clip_pass_rate"),
            "mean_duration_secs": rec.get("mean_duration_secs"),
            "median_duration_secs": rec.get("median_duration_secs"),
            "rtf": rec.get("rtf"),
            "asante_clean_18_tone_bacc_2class": rec.get("asante_clean_18_tone_bacc_2class"),
            "asante_normal_9_tone_bacc_2class": rec.get("asante_normal_9_tone_bacc_2class"),
            "clean_ear_6_tone_bacc_2class": rec.get("clean_ear_6_tone_bacc_2class"),
            "strict_clean_4_tone_bacc_2class": rec.get("strict_clean_4_tone_bacc_2class"),
        },
    }


def _find_clip_wav(wav_dir: Path, k: int) -> Path | None:
    for cand in (wav_dir / f"{int(k):03d}.wav", wav_dir / f"{int(k)}.wav"):
        if cand.is_file():
            return cand
    matches = sorted(wav_dir.glob(f"{int(k):03d}_*.wav"))
    return matches[0] if matches else None


def export_wave1_ear_test_wavs(
    winners_by_tag: dict[str, dict[str, Any] | None],
    ear_test_dir: Path,
    *,
    ear_test_ks: tuple[int, ...] = EAR_TEST_EXPORT_KS,
) -> dict[str, Any]:
    """Copy `{k}_{tag}.wav` for `best_zero_shot`, `best_lora`, `best_full_sft` into `ear_test_dir`."""
    ear_test_dir = Path(ear_test_dir)
    ear_test_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "ear_test_dir": str(ear_test_dir),
        "ks": [int(k) for k in ear_test_ks],
        "tags": {},
    }
    for tag, rec in winners_by_tag.items():
        if rec is None:
            report["tags"][tag] = {"condition": None, "exported": [], "missing": [int(k) for k in ear_test_ks]}
            continue
        wav_dir_str = rec.get("wav_dir") or (str(Path(rec["cond_dir"]) / "wavs") if rec.get("cond_dir") else "")
        wav_dir = Path(wav_dir_str) if wav_dir_str else None
        exported: list[str] = []
        missing: list[int] = []
        for k in ear_test_ks:
            src = _find_clip_wav(wav_dir, int(k)) if (wav_dir is not None and wav_dir.is_dir()) else None
            if src is None:
                missing.append(int(k))
                continue
            dst = B.copy_file_atomic(src, ear_test_dir / f"{int(k)}_{tag}.wav")
            exported.append(str(dst))
        report["tags"][tag] = {
            "condition": rec.get("condition"),
            "mode": rec.get("mode"),
            "checkpoint_dir": rec.get("checkpoint_dir"),
            "step": rec.get("step"),
            "ref_name": rec.get("ref_name"),
            "source_wav_dir": str(wav_dir) if wav_dir else None,
            "exported": exported,
            "missing": missing,
        }
    B.write_json_atomic(ear_test_dir / "ear_test_manifest.json", report)
    return report


def format_wave1_markdown(summary: dict[str, Any]) -> str:
    """Render unified `wave1_summary.md` across Phase 0 + Stage A + Stage B + Stage C."""
    winners = summary.get("winners") or {}
    lines = [
        "# Stage 3 Wave 1 — OmniVoice-Ghana Fine-Tuning & Evaluation Summary",
        "",
        f"Generated: `{summary['generated_utc']}` | CER guardrail: `<= {summary['cer_guardrail_pct']}%`",
        "",
        "## Headline Winners",
        "",
        "| Role | Condition | Mode | Step | Ref | **v2 2-cl `bacc`** | **`unit_r`** | Legacy `bacc` | Griot CER | HNR (dB) | T4 Clip Pass | Dur (s) | RTF |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role in ("best_overall", "best_lora", "best_full_sft", "best_zero_shot"):
        w = winners.get(role)
        if not w:
            lines.append(f"| `{role}` | *(none)* | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        m = w.get("metrics") or {}
        t4r = _finite_float(m.get("tier4_clip_pass_rate"))
        t4s = f"{100.0 * t4r:.1f}%" if t4r is not None else "—"
        lines.append(
            f"| `{role}` | `{w['condition']}` | {w.get('mode', '—')} | "
            f"{w['step'] if w.get('step') is not None else '—'} | {w.get('ref_name', '—')} | "
            f"**{B._fmt_num(m.get('v2_tone_bacc_2class'), '.4f')}** | "
            f"**{B._fmt_num(m.get('v2_unit_r'), '.4f')}** | "
            f"{B._fmt_num(m.get('locked_tone_bacc_mean'), '.4f')} | "
            f"{B._fmt_num(m.get('cer_pct'), '.2f', '%')} | "
            f"{B._fmt_num(m.get('hnr_db'), '.2f')} | "
            f"{t4s} | "
            f"{B._fmt_num(m.get('mean_duration_secs'), '.2f')} | "
            f"{B._fmt_num(m.get('rtf'), '.3f')} |"
        )
    lines.append("")

    if summary.get("zs_ablation"):
        lines.append(_format_zs_ablation_markdown(summary["zs_ablation"]))
    if summary.get("stage_b_promote"):
        lines.append(_format_plan_results_markdown(summary["stage_b_promote"]))
    if summary.get("stage_a_screen"):
        lines.append(_format_plan_results_markdown(summary["stage_a_screen"]))
    if summary.get("stage_c_multiseed"):
        lines.append(_format_plan_results_markdown(summary["stage_c_multiseed"]))

    ear = summary.get("ear_test_export") or {}
    lines.extend(
        [
            "## Paired Ear-Test WAV Bundle",
            "",
            f"- Clips: `{list(EAR_TEST_EXPORT_KS)}` (`clean_ear_6` = `{list(CLEAN_EAR_6_KS)}` + legacy `[137, 153, 211]`)",
            f"- Directory: `{ear.get('ear_test_dir')}`",
        ]
    )
    for tag, info in (ear.get("tags") or {}).items():
        lines.append(
            f"- `{tag}` (`{info.get('condition')}`): exported `{len(info.get('exported') or [])}` WAVs "
            f"(missing: `{info.get('missing')}`)"
        )
    lines.append("")
    return "\n".join(lines)


def finalize_wave1(
    *,
    out_dir: Path,
    ear_test_dir: Path | None = None,
    drive_out_dir: Path | None = None,
    zs_ablation_summary: dict[str, Any] | None = None,
    screen_results: dict[str, Any] | None = None,
    promote_results: dict[str, Any] | None = None,
    multiseed_results: dict[str, Any] | None = None,
    cer_guardrail_pct: float = CER_GUARDRAIL_PCT,
) -> dict[str, Any]:
    """Combine all Wave 1 stage outputs into `wave1_summary.{json,md}`, `best_model_export.json`,
    and paired ear-test WAVs (`{k}_{tag}.wav`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ear_dir = Path(ear_test_dir) if ear_test_dir is not None else (out_dir / "ear_test_wavs")

    promote_conds = list((promote_results or {}).get("conditions") or [])
    screen_conds = list((screen_results or {}).get("conditions") or [])
    zs_conds = list((zs_ablation_summary or {}).get("conditions") or [])

    def _pick_best(mode: str | None) -> dict[str, Any] | None:
        # Prefer Stage B Locked-30 results; fall back to Stage A / Phase 0 if absent.
        pools = [promote_conds, screen_conds + zs_conds]
        for pool in pools:
            cands = [
                r
                for r in pool
                if r.get("status") == "ok" and (mode is None or str(r.get("mode") or "").lower() == mode)
            ]
            if cands:
                return sorted(cands, key=lambda r: rank_key_wave1(r, cer_guardrail_pct=cer_guardrail_pct))[0]
        return None

    best_overall_rec = _pick_best(None)
    best_lora_rec = _pick_best("lora")
    best_full_sft_rec = _pick_best("full")
    best_zero_shot_rec = _pick_best("zero_shot")

    ear_export = export_wave1_ear_test_wavs(
        {
            "best_zero_shot": best_zero_shot_rec,
            "best_lora": best_lora_rec,
            "best_full_sft": best_full_sft_rec,
        },
        ear_dir,
        ear_test_ks=EAR_TEST_EXPORT_KS,
    )

    winners = {
        "best_overall": _compact_winner_export("best_overall", best_overall_rec),
        "best_lora": _compact_winner_export("best_lora", best_lora_rec),
        "best_full_sft": _compact_winner_export("best_full_sft", best_full_sft_rec),
        "best_zero_shot": _compact_winner_export("best_zero_shot", best_zero_shot_rec),
    }

    best_model_export = {
        "schema_version": "stage3_wave1_best_model_export.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cer_guardrail_pct": float(cer_guardrail_pct),
        **winners,
        "ear_test_export": ear_export,
    }

    wave1_summary = {
        "schema_version": "stage3_wave1_summary.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cer_guardrail_pct": float(cer_guardrail_pct),
        "screen_10_ks": list(SCREEN_10_KS),
        "clean_ear_6_ks": list(CLEAN_EAR_6_KS),
        "ear_test_export_ks": list(EAR_TEST_EXPORT_KS),
        "multiseed_seeds": list(MULTISEED_SEEDS),
        "winners": winners,
        "ear_test_export": ear_export,
        "zs_ablation": zs_ablation_summary,
        "stage_a_screen": screen_results,
        "stage_b_promote": promote_results,
        "stage_c_multiseed": multiseed_results,
    }

    md = format_wave1_markdown(wave1_summary)
    B.write_json_atomic(out_dir / "best_model_export.json", best_model_export)
    B.write_json_atomic(out_dir / "wave1_summary.json", wave1_summary)
    B.write_text_atomic(out_dir / "wave1_summary.md", md)

    if drive_out_dir is not None:
        d_out = Path(drive_out_dir)
        d_out.mkdir(parents=True, exist_ok=True)
        B.copy_file_atomic(out_dir / "best_model_export.json", d_out / "best_model_export.json")
        B.copy_file_atomic(out_dir / "wave1_summary.json", d_out / "wave1_summary.json")
        B.copy_file_atomic(out_dir / "wave1_summary.md", d_out / "wave1_summary.md")
        B.sync_dir_atomic(ear_dir, d_out / "ear_test_wavs")

    return wave1_summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_optional_bool(val: str | None) -> bool | None:
    if val is None:
        return None
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string (true/false), got {val!r}")


def _add_common_eval_args(ap: argparse.ArgumentParser, *, sentences_default: str | None = str(DEFAULT_SENTENCES)) -> None:
    ap.add_argument("--sentences", default=sentences_default, help="Path to eval_sentences_30.json")
    ap.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV), help="Path to F5 v2 baseline CSV")
    ap.add_argument("--real-parquet", default=None, help="Local copy of WAXAL aka-test-00000.parquet")
    ap.add_argument("--real-dir", default=None, help="Local directory of real reference WAVs")
    ap.add_argument("--device", default=None, help="Synthesis device (default: cuda if available else cpu)")
    ap.add_argument("--asr-device", default=None, help="Griot ASR device (default: same as --device or cpu)")
    ap.add_argument("--griot-dir", default=None, help="Optional local snapshot dir for Qlerqly/griot-nano-1")
    ap.add_argument("--skip-asr", action="store_true", help="Skip Griot-nano-1 round-trip ASR scoring")
    ap.add_argument("--workers", type=int, default=2, help="CPU workers for tone/Eval v2 scoring (default: 2)")
    ap.add_argument("--cer-guardrail", type=float, default=CER_GUARDRAIL_PCT, help="CER guardrail %% (default: 15.0)")
    ap.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR, help="GPU CU/hr rate (default: 10.67)")
    ap.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP, help="Hard CU cap (default: 22.0; 0 disables)")
    ap.add_argument("--cu-spent-before", type=float, default=0.0, help="Cumulative CU spent before this invocation")
    ap.add_argument("--force", "--force-rerun", dest="force", action="store_true", help="Ignore completed outputs and re-run")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. ablate-zs
    az = sub.add_parser("ablate-zs", help="Phase 0 zero-shot 5-condition duration/denoise ablation")
    az.add_argument("--phase", choices=("synth", "score", "all"), default="all")
    az.add_argument("--out", required=True, help="Output directory for ablation WAVs, gen_meta, and zs_ablation_summary.json")
    az.add_argument("--drive-out", default=None, help="Optional Google Drive mirror directory")
    az.add_argument("--ckpt-dir", default=OMNIVOICE_GHANA_REPO, help="Local checkpoint-45000 dir or HF repo ID")
    az.add_argument("--full-30", action="store_true", help="Evaluate on all Locked 30 sentences instead of SCREEN_10_KS")
    az.add_argument("--waxal-s4-wav", default=None, help="WAXAL s4 (twi_898) reference WAV")
    az.add_argument("--waxal-s4-txt", default=None, help="WAXAL s4 (twi_898) reference transcript file")
    az.add_argument("--twi968-wav", default=None, help="WAXAL s4 twi_968 reference WAV")
    az.add_argument("--twi968-txt", default=None, help="WAXAL s4 twi_968 reference transcript file")
    az.add_argument("--bible-wav", default=None, help="Locked bible reference WAV")
    az.add_argument("--bible-txt", default=None, help="Locked bible reference transcript file")
    az.add_argument("--ref-manifest", default=None, help="Optional Wave 0 ref_manifest.json fallback")
    az.add_argument("--language", default=OMNIVOICE_GHANA_LANG)
    az.add_argument("--steps", type=int, default=DEFAULT_NUM_STEP)
    az.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    az.add_argument("--t-shift", type=float, default=DEFAULT_T_SHIFT)
    az.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_common_eval_args(az, sentences_default=None)

    # 2. build-plan
    bp = sub.add_parser("build-plan", help="Stage A: discover LoRA & Full SFT checkpoints and write screen_plan.json")
    bp.add_argument("--out-plan", required=True, help="Output path for screen_plan.json")
    bp.add_argument("--out-dir", required=True, help="Condition output directory used by run-plan")
    bp.add_argument("--base-ckpt-dir", required=True, help="Local base checkpoint-45000 dir (required for LoRA merge)")
    bp.add_argument("--lora-snapshots-dir", default=None, help="Dir of LoRA checkpoint subdirs (adapter_config.json)")
    bp.add_argument("--sft-snapshots-dir", default=None, help="Dir of Full SFT checkpoint subdirs (model.safetensors + config.json)")
    bp.add_argument("--zs-ablation-summary", default=None, help="Path to zs_ablation_summary.json for recommended_denoise")
    bp.add_argument("--denoise", type=_parse_optional_bool, default=None, help="Optional true/false override for denoise")
    bp.add_argument("--twi968-wav", default=None, help="WAXAL s4 twi_968 reference WAV")
    bp.add_argument("--twi968-txt", default=None, help="WAXAL s4 twi_968 reference transcript file")
    bp.add_argument("--bible-wav", default=None, help="Locked bible reference WAV")
    bp.add_argument("--bible-txt", default=None, help="Locked bible reference transcript file")
    bp.add_argument("--ref-manifest", default=None, help="Optional Wave 0 ref_manifest.json fallback")
    bp.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    bp.add_argument("--language", default=OMNIVOICE_GHANA_LANG)
    bp.add_argument("--steps", type=int, default=DEFAULT_NUM_STEP)
    bp.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    bp.add_argument("--t-shift", type=float, default=DEFAULT_T_SHIFT)
    bp.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    bp.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # 3. build-promote-plan
    pp = sub.add_parser("build-promote-plan", help="Stage B: promote Top-2 LoRA + Top-2 Full SFT + Best ZS to Locked 30")
    pp.add_argument("--screen-results", required=True, help="Path to scored Stage A screen_results.json")
    pp.add_argument("--zs-ablation-summary", default=None, help="Path to Phase 0 zs_ablation_summary.json")
    pp.add_argument("--out-plan", required=True, help="Output path for promote_plan.json")
    pp.add_argument("--out-dir", required=True, help="Condition output directory used by run-plan for Stage B")
    pp.add_argument("--base-ckpt-dir", default=None, help="Optional base checkpoint-45000 dir override")
    pp.add_argument("--twi968-wav", default=None)
    pp.add_argument("--twi968-txt", default=None)
    pp.add_argument("--bible-wav", default=None)
    pp.add_argument("--bible-txt", default=None)
    pp.add_argument("--ref-manifest", default=None)
    pp.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    pp.add_argument("--top-lora", type=int, default=2)
    pp.add_argument("--top-sft", type=int, default=2)
    pp.add_argument("--cer-guardrail", type=float, default=CER_GUARDRAIL_PCT)
    pp.add_argument("--language", default=OMNIVOICE_GHANA_LANG)
    pp.add_argument("--steps", type=int, default=DEFAULT_NUM_STEP)
    pp.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    pp.add_argument("--t-shift", type=float, default=DEFAULT_T_SHIFT)
    pp.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    pp.add_argument("--seed", type=int, default=DEFAULT_SEED)
    pp.add_argument("--multiseed-out-plan", default=None, help="Optional provisional Stage C multiseed_plan.json path")
    pp.add_argument("--multiseed-out-dir", default=None, help="Output dir for optional provisional Stage C plan")

    # 4. build-multiseed-plan
    mp = sub.add_parser("build-multiseed-plan", help="Stage C: 3-seed stability plan [42, 137, 2026] on #1 Locked-30 winner")
    mp.add_argument("--promote-results", required=True, help="Path to scored Stage B promote_results.json")
    mp.add_argument("--out-plan", required=True, help="Output path for multiseed_plan.json")
    mp.add_argument("--out-dir", required=True, help="Condition output directory used by run-plan for Stage C")
    mp.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    mp.add_argument("--seeds", type=int, nargs="+", default=list(MULTISEED_SEEDS))
    mp.add_argument("--cer-guardrail", type=float, default=CER_GUARDRAIL_PCT)

    # 5. run-plan
    rp = sub.add_parser("run-plan", help="Generic resumable, fail-isolated runner for Wave 1 eval plans")
    rp.add_argument("--plan", required=True, help="Path to screen_plan.json / promote_plan.json / multiseed_plan.json")
    rp.add_argument("--phase", choices=("synth", "score", "all"), required=True)
    rp.add_argument("--out", default=None, help="Optional override for plan['out_dir']")
    rp.add_argument("--out-results", default=None, help="Optional explicit output JSON path for --phase score/all")
    rp.add_argument("--drive-out", default=None, help="Optional Google Drive mirror directory")
    _add_common_eval_args(rp, sentences_default=None)

    # 6. finalize
    fn = sub.add_parser("finalize", help="Combine all Wave 1 stages, export best_model_export.json & paired ear-test WAVs")
    fn.add_argument("--out", required=True, help="Output directory for wave1_summary.{json,md} & best_model_export.json")
    fn.add_argument("--ear-test-dir", default=None, help="Target dir for {k}_{tag}.wav (default: <out>/ear_test_wavs)")
    fn.add_argument("--drive-out", default=None, help="Optional Google Drive mirror directory")
    fn.add_argument("--zs-ablation-summary", default=None, help="Path to Phase 0 zs_ablation_summary.json")
    fn.add_argument("--screen-results", default=None, help="Path to Stage A screen_results.json")
    fn.add_argument("--promote-results", default=None, help="Path to Stage B promote_results.json")
    fn.add_argument("--multiseed-results", default=None, help="Path to Stage C multiseed_results.json")
    fn.add_argument("--cer-guardrail", type=float, default=CER_GUARDRAIL_PCT)
    return ap


def _default_device(explicit: str | None) -> str:
    if explicit:
        return str(explicit)
    return "cuda" if B._gpu_info()[1] else "cpu"


def _load_optional_json(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Expected JSON file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "ablate-zs":
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        drive_out = Path(args.drive_out) if args.drive_out else None
        plan_path = out_dir / "ablate_zs_plan.json"

        plan: dict[str, Any] | None = None
        if args.phase == "score" and plan_path.is_file():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        elif args.phase == "score" and drive_out is not None and (drive_out / "ablate_zs_plan.json").is_file():
            plan = json.loads((drive_out / "ablate_zs_plan.json").read_text(encoding="utf-8"))
            B.write_json_atomic(plan_path, plan)

        sents_for_ablate = Path(args.sentences) if args.sentences else (
            Path(plan["sentences_path"]) if (plan and plan.get("sentences_path")) else DEFAULT_SENTENCES
        )

        if plan is None:
            manifest = _load_optional_json(args.ref_manifest)
            s4 = _resolve_ref_from_args_or_manifest(
                ref_key=WAVE0_REF_NAME,
                wav_arg=args.waxal_s4_wav,
                txt_arg=args.waxal_s4_txt,
                ref_manifest=manifest,
                prefer_norm=False,
            )
            r968 = _resolve_ref_from_args_or_manifest(
                ref_key=PRIMARY_REF_NAME,
                wav_arg=args.twi968_wav,
                txt_arg=args.twi968_txt,
                ref_manifest=manifest,
                prefer_norm=False,
            )
            bib = _resolve_ref_from_args_or_manifest(
                ref_key=BIBLE_REF_NAME,
                wav_arg=args.bible_wav,
                txt_arg=args.bible_txt,
                ref_manifest=manifest,
                prefer_norm=False,
            )
            if args.phase in ("synth", "all") and (s4 is None or r968 is None or bib is None):
                raise SystemExit(
                    "error: ablate-zs synth/all requires --waxal-s4-wav/txt, --twi968-wav/txt, and "
                    "--bible-wav/txt (or --ref-manifest containing all three)"
                )
            plan = build_ablate_zs_plan(
                ckpt_dir=args.ckpt_dir,
                out_dir=out_dir,
                waxal_s4_wav=s4[0] if s4 else "",
                waxal_s4_text=s4[1] if s4 else "",
                twi968_wav=r968[0] if r968 else "",
                twi968_text=r968[1] if r968 else "",
                bible_wav=bib[0] if bib else "",
                bible_text=bib[1] if bib else "",
                sentences_path=sents_for_ablate,
                full_30=bool(args.full_30),
                language=args.language,
                num_step=args.steps,
                guidance_scale=args.guidance,
                t_shift=args.t_shift,
                seed=args.seed,
            )
            B.write_json_atomic(plan_path, plan)
            if drive_out is not None:
                B.copy_file_atomic(plan_path, drive_out / "ablate_zs_plan.json")

        device = _default_device(args.device)
        if args.phase in ("synth", "all"):
            synth_manifest = run_plan_synth(
                plan,
                out_dir=out_dir,
                drive_out_dir=drive_out,
                sentences_path=sents_for_ablate,
                device=device,
                cu_per_hour=args.cu_per_hour,
                cu_cap=args.cu_cap,
                cu_spent_before=args.cu_spent_before,
                force=bool(args.force),
            )
            print(f"\n[ablate-zs:synth] counts={synth_manifest['counts']} loads={synth_manifest['n_model_loads']}", flush=True)

        if args.phase in ("score", "all"):
            results = run_plan_score(
                plan,
                out_dir=out_dir,
                drive_out_dir=drive_out,
                sentences_path=sents_for_ablate,
                baseline_csv=Path(args.baseline_csv),
                real_parquet=Path(args.real_parquet) if args.real_parquet else None,
                real_dir=Path(args.real_dir) if args.real_dir else None,
                asr_device=args.asr_device or device,
                griot_dir=args.griot_dir,
                skip_asr=bool(args.skip_asr),
                workers=args.workers,
                cer_guardrail_pct=args.cer_guardrail,
                cu_per_hour=args.cu_per_hour,
                cu_cap=args.cu_cap,
                cu_spent_before=args.cu_spent_before,
                force=bool(args.force),
            )
            zs_sum = build_zs_ablation_summary(results, cer_guardrail_pct=args.cer_guardrail)
            md = _format_zs_ablation_markdown(zs_sum)
            B.write_json_atomic(out_dir / "zs_ablation_summary.json", zs_sum)
            B.write_text_atomic(out_dir / "zs_ablation_summary.md", md)
            if drive_out is not None:
                B.copy_file_atomic(out_dir / "zs_ablation_summary.json", drive_out / "zs_ablation_summary.json")
                B.copy_file_atomic(out_dir / "zs_ablation_summary.md", drive_out / "zs_ablation_summary.md")
            print("\n" + md, flush=True)
        return 0

    if args.cmd == "build-plan":
        manifest = _load_optional_json(args.ref_manifest)
        zs_sum = _load_optional_json(args.zs_ablation_summary)
        r968 = _resolve_ref_from_args_or_manifest(
            ref_key=PRIMARY_REF_NAME,
            wav_arg=args.twi968_wav,
            txt_arg=args.twi968_txt,
            ref_manifest=manifest,
            prefer_norm=False,
        )
        bib = _resolve_ref_from_args_or_manifest(
            ref_key=BIBLE_REF_NAME,
            wav_arg=args.bible_wav,
            txt_arg=args.bible_txt,
            ref_manifest=manifest,
            prefer_norm=False,
        )
        if r968 is None or bib is None:
            raise SystemExit("error: build-plan requires --twi968-wav/txt and --bible-wav/txt (or --ref-manifest)")
        plan = build_screen_plan(
            out_dir=Path(args.out_dir),
            base_ckpt_dir=args.base_ckpt_dir,
            twi968_wav=r968[0],
            twi968_text=r968[1],
            bible_wav=bib[0],
            bible_text=bib[1],
            lora_snapshots_dir=args.lora_snapshots_dir,
            sft_snapshots_dir=args.sft_snapshots_dir,
            zs_ablation_summary=zs_sum,
            denoise_override=args.denoise,
            sentences_path=Path(args.sentences),
            language=args.language,
            num_step=args.steps,
            guidance_scale=args.guidance,
            t_shift=args.t_shift,
            speed=args.speed,
            seed=args.seed,
        )
        B.write_json_atomic(Path(args.out_plan), plan)
        print(
            json.dumps(
                {
                    "out_plan": str(args.out_plan),
                    "recommended_denoise": plan["recommended_denoise"],
                    "n_lora_ckpts": len(plan["discovered_checkpoints"]["lora"]),
                    "n_sft_ckpts": len(plan["discovered_checkpoints"]["full"]),
                    "n_conditions": len(plan["conditions"]),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.cmd == "build-promote-plan":
        screen_res = json.loads(Path(args.screen_results).read_text(encoding="utf-8"))
        zs_sum = _load_optional_json(args.zs_ablation_summary)
        manifest = _load_optional_json(args.ref_manifest)
        r968 = _resolve_ref_from_args_or_manifest(
            ref_key=PRIMARY_REF_NAME,
            wav_arg=args.twi968_wav,
            txt_arg=args.twi968_txt,
            ref_manifest=manifest,
        )
        bib = _resolve_ref_from_args_or_manifest(
            ref_key=BIBLE_REF_NAME,
            wav_arg=args.bible_wav,
            txt_arg=args.bible_txt,
            ref_manifest=manifest,
        )
        plan = build_promote_plan(
            screen_results=screen_res,
            out_dir=Path(args.out_dir),
            zs_ablation_summary=zs_sum,
            base_ckpt_dir=args.base_ckpt_dir,
            twi968_wav=r968[0] if r968 else None,
            twi968_text=r968[1] if r968 else None,
            bible_wav=bib[0] if bib else None,
            bible_text=bib[1] if bib else None,
            sentences_path=Path(args.sentences),
            top_lora=args.top_lora,
            top_sft=args.top_sft,
            cer_guardrail_pct=args.cer_guardrail,
            language=args.language,
            num_step=args.steps,
            guidance_scale=args.guidance,
            t_shift=args.t_shift,
            speed=args.speed,
            seed=args.seed,
        )
        B.write_json_atomic(Path(args.out_plan), plan)
        out_info: dict[str, Any] = {
            "out_plan": str(args.out_plan),
            "promoted_checkpoints": [p["ckpt_tag"] for p in plan["promoted_checkpoints"]],
            "n_conditions": len(plan["conditions"]),
        }
        if args.multiseed_out_plan:
            ms_dir = Path(args.multiseed_out_dir) if args.multiseed_out_dir else (Path(args.out_dir).parent / "stage_c_multiseed")
            ms_plan = build_multiseed_plan(
                promote_results=screen_res,
                out_dir=ms_dir,
                sentences_path=Path(args.sentences),
                cer_guardrail_pct=args.cer_guardrail,
            )
            B.write_json_atomic(Path(args.multiseed_out_plan), ms_plan)
            out_info["multiseed_out_plan"] = str(args.multiseed_out_plan)
        print(json.dumps(out_info, indent=2), flush=True)
        return 0

    if args.cmd == "build-multiseed-plan":
        promote_res = json.loads(Path(args.promote_results).read_text(encoding="utf-8"))
        ms_plan = build_multiseed_plan(
            promote_results=promote_res,
            out_dir=Path(args.out_dir),
            sentences_path=Path(args.sentences),
            seeds=tuple(int(s) for s in args.seeds),
            cer_guardrail_pct=args.cer_guardrail,
        )
        B.write_json_atomic(Path(args.out_plan), ms_plan)
        print(
            json.dumps(
                {
                    "out_plan": str(args.out_plan),
                    "source_winner": ms_plan["source_winner"]["condition"],
                    "seeds": ms_plan["seeds"],
                    "ks": ms_plan["ks"],
                    "n_conditions": len(ms_plan["conditions"]),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.cmd == "run-plan":
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        out_dir = Path(args.out) if args.out else Path(plan["out_dir"])
        drive_out = Path(args.drive_out) if args.drive_out else None
        sents_path = Path(args.sentences) if args.sentences else Path(plan.get("sentences_path") or DEFAULT_SENTENCES)
        device = _default_device(args.device)

        if args.phase in ("synth", "all"):
            synth_manifest = run_plan_synth(
                plan,
                out_dir=out_dir,
                drive_out_dir=drive_out,
                sentences_path=sents_path,
                device=device,
                cu_per_hour=args.cu_per_hour,
                cu_cap=args.cu_cap,
                cu_spent_before=args.cu_spent_before,
                force=bool(args.force),
            )
            print(
                f"\n[run-plan:synth] plan={plan.get('plan_type')} counts={synth_manifest['counts']} "
                f"loads={synth_manifest['n_model_loads']}",
                flush=True,
            )

        if args.phase in ("score", "all"):
            results = run_plan_score(
                plan,
                out_dir=out_dir,
                out_results_path=Path(args.out_results) if args.out_results else None,
                drive_out_dir=drive_out,
                sentences_path=sents_path,
                baseline_csv=Path(args.baseline_csv),
                real_parquet=Path(args.real_parquet) if args.real_parquet else None,
                real_dir=Path(args.real_dir) if args.real_dir else None,
                asr_device=args.asr_device or device,
                griot_dir=args.griot_dir,
                skip_asr=bool(args.skip_asr),
                workers=args.workers,
                cer_guardrail_pct=args.cer_guardrail,
                cu_per_hour=args.cu_per_hour,
                cu_cap=args.cu_cap,
                cu_spent_before=args.cu_spent_before,
                force=bool(args.force),
            )
            print("\n" + _format_plan_results_markdown(results), flush=True)
        return 0

    # cmd == "finalize"
    summary = finalize_wave1(
        out_dir=Path(args.out),
        ear_test_dir=Path(args.ear_test_dir) if args.ear_test_dir else None,
        drive_out_dir=Path(args.drive_out) if args.drive_out else None,
        zs_ablation_summary=_load_optional_json(args.zs_ablation_summary),
        screen_results=_load_optional_json(args.screen_results),
        promote_results=_load_optional_json(args.promote_results),
        multiseed_results=_load_optional_json(args.multiseed_results),
        cer_guardrail_pct=args.cer_guardrail,
    )
    print("\n" + format_wave1_markdown(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
