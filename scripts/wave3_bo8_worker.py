#!/usr/bin/env python3
"""Stage 3 Wave 3 Step 3.0 — Single-Load OmniVoice Batch & (8, T) Higgs Token Capture Worker.

Designed to run inside the isolated OmniVoice Py3.13 venv (`/content/venvs/omnivoice/bin/python`)
so `OmniVoice` is loaded ONCE per invocation while supporting:
  1. Multi-reference hot-swap with per-`ref_id` cached `voice_clone_prompt` (1-sentence split,
     `-20.0 dBFS` active RMS matching, V3 2-class toned `ref_text`, `preprocess_prompt=True`).
  2. Full decoding knob exposure (`num_step`, `guidance_scale`, `t_shift`, `speed`,
     `class_temperature`, `position_temperature`, `layer_penalty_factor`, `denoise=False`
     locked by default) forwarded safely via `inspect.signature(model.generate)` /
     `OmniVoiceGenerationConfig`.
  3. Duration floor & override policy (`duration_override` or `est_s < min_duration_s`, e.g.
     `2.8 s` for CF-40 short prompts) plus optional low-voiced-fraction retry.
  4. Direct `(8, T)` `int16` Higgs token capture via a forward pre-hook / wrapper on
     `model.audio_tokenizer.decode` (removed in `finally`), avoiding WAV -> Higgs round-tripping.
  5. Wave 3 relaxed trimmer (`480/340 ms` internal pauses + `soften_tail_cliff=True`),
     atomic PCM-16 WAV & `.npy` writes, per-job `worker_telemetry.jsonl` append, and
     resume-safety (skips valid existing WAV + `.npy`).

All heavy ML imports (`torch`, `omnivoice`) are strictly lazy so `run_bo8_manifest(...)`
can be unit-tested on CPU with injected mock models and tokenizers.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import gc
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_toned_tts as W2  # noqa: E402


DEFAULT_HIGGS_FRAME_RATE: float = 25.0
DEFAULT_HIGGS_NUM_CODEBOOKS: int = 8
DEFAULT_DENOISE: bool = False


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _seed_all(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


def _inference_ctx() -> Any:
    try:
        import torch

        return torch.inference_mode()
    except ImportError:
        return nullcontext()


def _write_wav_pcm16_atomic(path: Path | str, wav: np.ndarray, sr: int) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.tmp.{os.getpid()}.wav")
    sf.write(str(tmp), np.asarray(wav, dtype=np.float32).reshape(-1), int(sr), subtype="PCM_16")
    os.replace(tmp, dst)
    return dst


def _write_npy_atomic(path: Path | str, arr: np.ndarray) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.save(fh, np.asarray(arr))
    os.replace(tmp, dst)
    return dst


def _append_jsonl(path: Path | str, record: Mapping[str, Any]) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(W2._json_safe(dict(record)), ensure_ascii=False, allow_nan=False) + "\n"
    with open(dst, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def is_valid_wav_file(path: Path | str | None) -> bool:
    """Return True if `path` exists and is a readable, non-empty WAV file."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 44:
        return False
    try:
        info = sf.info(str(p))
        return int(info.frames) > 0 and int(info.samplerate) > 0
    except Exception:
        return False


def is_valid_token_npy(path: Path | str | None, *, expected_codebooks: int = DEFAULT_HIGGS_NUM_CODEBOOKS) -> bool:
    """Return True if `path` exists and is a readable 2D `(8, T)` non-empty `.npy` array."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        arr = np.load(str(p), allow_pickle=False)
        return (
            isinstance(arr, np.ndarray)
            and arr.ndim == 2
            and int(arr.shape[0]) == int(expected_codebooks)
            and int(arr.shape[1]) > 0
        )
    except Exception:
        return False


def _estimate_fast_voiced_frac(wav: np.ndarray, sr: int) -> float:
    """Fast voicing-fraction check usable inside `/content/venvs/omnivoice` (parselmouth if
    available, else pure-NumPy short-time autocorrelation periodicity in 65–400 Hz)."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(y) < int(0.05 * sr) or sr <= 0 or not np.any(np.abs(y) > 1e-5):
        return 0.0
    try:
        import parselmouth  # type: ignore[import-not-found]

        snd = parselmouth.Sound(y.astype(np.float64), float(sr))
        p = snd.to_pitch_ac(time_step=0.01, pitch_floor=65.0, pitch_ceiling=400.0)
        f = p.selected_array["frequency"]
        if len(f) == 0:
            return 0.0
        return float(np.mean(f > 0.0))
    except Exception:
        pass

    # Pure-NumPy fallback: 30 ms frame, 10 ms hop, normalized autocorrelation peak in [65, 400] Hz
    hop = max(1, int(round(sr * 0.010)))
    win = max(4, int(round(sr * 0.030)))
    min_lag = max(1, int(math.floor(sr / 400.0)))
    max_lag = min(win - 2, int(math.ceil(sr / 65.0)))
    if len(y) < win or max_lag <= min_lag:
        return 0.0
    rms_all = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    if rms_all < 1e-5:
        return 0.0
    thresh = max(1e-4, rms_all * 0.15)
    n_frames = 1 + (len(y) - win) // hop
    voiced = 0
    for i in range(n_frames):
        seg = y[i * hop : i * hop + win].astype(np.float64)
        seg = seg - float(np.mean(seg))
        e0 = float(np.dot(seg, seg))
        if math.sqrt(e0 / win) < thresh or e0 <= 1e-12:
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        peak = float(np.max(ac[min_lag : max_lag + 1])) / e0
        if peak >= 0.35:
            voiced += 1
    return float(voiced / max(1, n_frames))


def _extract_tensor_from_decode_call(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any | None:
    """Extract the discrete token tensor/array passed into `audio_tokenizer.decode(...)`."""
    for key in ("vq_code", "tokens", "codes", "audio_tokens", "x", "input_ids"):
        if key in kwargs and kwargs[key] is not None:
            return kwargs[key]
    for a in args:
        if a is not None and (hasattr(a, "shape") or isinstance(a, (np.ndarray, list, tuple))):
            return a
    return None


def _normalize_captured_higgs_tokens(
    raw_obj: Any,
    *,
    num_codebooks: int = DEFAULT_HIGGS_NUM_CODEBOOKS,
    ref_token_frames: int | None = None,
    raw_wav_len: int | None = None,
    sr: int = W2.OMNIVOICE_SR,
    frame_rate: float = DEFAULT_HIGGS_FRAME_RATE,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Convert captured decode input into `(8, T)` `int16` array with target-only sanity check."""
    if raw_obj is None:
        return None, {"raw_shape": None, "transposed": False, "stripped_prompt_frames": 0}
    arr_obj = raw_obj
    if hasattr(arr_obj, "detach"):
        arr_obj = arr_obj.detach()
    if hasattr(arr_obj, "cpu"):
        arr_obj = arr_obj.cpu()
    if hasattr(arr_obj, "numpy"):
        arr_obj = arr_obj.numpy()
    arr = np.asarray(arr_obj)
    raw_shape = [int(d) for d in arr.shape]

    # Squeeze batch dimension if (B, 8, T) or (B, T, 8)
    if arr.ndim == 3:
        arr = arr[0]
    elif arr.ndim == 1:
        return None, {"raw_shape": raw_shape, "transposed": False, "stripped_prompt_frames": 0}
    elif arr.ndim > 3:
        arr = np.squeeze(arr)
        if arr.ndim == 3:
            arr = arr[0]

    if arr.ndim != 2:
        return None, {"raw_shape": raw_shape, "transposed": False, "stripped_prompt_frames": 0}

    transposed = False
    if int(arr.shape[0]) != int(num_codebooks) and int(arr.shape[1]) == int(num_codebooks):
        arr = arr.T
        transposed = True

    if int(arr.shape[0]) != int(num_codebooks) or int(arr.shape[1]) <= 0:
        return None, {"raw_shape": raw_shape, "transposed": transposed, "stripped_prompt_frames": 0}

    # Check if prompt tokens were prepended before decode (k2-fsa/OmniVoice@e3c7218c3b passes
    # target-only tokens, but guard defensively in case a custom/future wrapper passes prompt+target).
    stripped_prompt_frames = 0
    if (
        ref_token_frames is not None
        and ref_token_frames > 0
        and raw_wav_len is not None
        and raw_wav_len > 0
        and sr > 0
        and frame_rate > 0
    ):
        est_target_frames = int(round((float(raw_wav_len) / float(sr)) * float(frame_rate)))
        t_cur = int(arr.shape[1])
        if (
            t_cur > ref_token_frames
            and abs((t_cur - ref_token_frames) - est_target_frames) <= 3
            and abs(t_cur - est_target_frames) > abs((t_cur - ref_token_frames) - est_target_frames) + 4
        ):
            arr = arr[:, int(ref_token_frames) :]
            stripped_prompt_frames = int(ref_token_frames)

    arr_i16 = np.ascontiguousarray(arr, dtype=np.int16)
    return arr_i16, {
        "raw_shape": raw_shape,
        "transposed": transposed,
        "stripped_prompt_frames": stripped_prompt_frames,
    }


def _assemble_captured_higgs_tokens(
    captured_list: Sequence[Any],
    *,
    num_codebooks: int = DEFAULT_HIGGS_NUM_CODEBOOKS,
    ref_token_frames: int | None = None,
    raw_wav_len: int | None = None,
    sr: int = W2.OMNIVOICE_SR,
    frame_rate: float = DEFAULT_HIGGS_FRAME_RATE,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Normalize and assemble captured `audio_tokenizer.decode` tensors into one `(8, T)` `int16` array.

    If `model.generate()` decodes multiple chunks (`len(captured_list) > 1`), all valid `(8, T_i)`
    chunks are concatenated along axis 1 in order instead of dropping earlier chunks.
    """
    if not captured_list:
        return None, {"raw_shape": None, "transposed": False, "stripped_prompt_frames": 0, "token_chunks": 0}

    if len(captured_list) == 1:
        arr, meta = _normalize_captured_higgs_tokens(
            captured_list[0],
            num_codebooks=num_codebooks,
            ref_token_frames=ref_token_frames,
            raw_wav_len=raw_wav_len,
            sr=sr,
            frame_rate=frame_rate,
        )
        return arr, {**meta, "token_chunks": 1 if arr is not None else 0}

    valid_chunks: list[np.ndarray] = []
    chunk_shapes: list[list[int]] = []
    any_transposed = False
    for raw_chunk in captured_list:
        c_arr, c_meta = _normalize_captured_higgs_tokens(
            raw_chunk,
            num_codebooks=num_codebooks,
            ref_token_frames=None,
            raw_wav_len=None,
            sr=sr,
            frame_rate=frame_rate,
        )
        if c_arr is not None:
            valid_chunks.append(c_arr)
            chunk_shapes.append([int(d) for d in c_arr.shape])
            any_transposed = any_transposed or bool(c_meta.get("transposed"))

    if not valid_chunks:
        return None, {"raw_shape": None, "transposed": False, "stripped_prompt_frames": 0, "token_chunks": 0}

    combined = (
        valid_chunks[0]
        if len(valid_chunks) == 1
        else np.ascontiguousarray(np.concatenate(valid_chunks, axis=1), dtype=np.int16)
    )
    arr_final, final_meta = _normalize_captured_higgs_tokens(
        combined,
        num_codebooks=num_codebooks,
        ref_token_frames=ref_token_frames,
        raw_wav_len=raw_wav_len,
        sr=sr,
        frame_rate=frame_rate,
    )
    return arr_final, {
        **final_meta,
        "transposed": bool(any_transposed or final_meta.get("transposed")),
        "token_chunks": int(len(valid_chunks)),
        "chunk_shapes": chunk_shapes,
    }


@contextmanager
def capture_decode_tokens(model: Any) -> Iterator[dict[str, Any]]:
    """Attach a pre-hook (or temporary wrapper for bound methods) on `model.audio_tokenizer.decode`.

    Always removes the hook / restores the original `decode` method in `finally`, even if
    `model.generate()` raises an exception.
    """
    state: dict[str, Any] = {
        "captured": [],
        "mode": "none",
    }
    audio_tok = getattr(model, "audio_tokenizer", None)
    decode_attr = getattr(audio_tok, "decode", None) if audio_tok is not None else None

    if audio_tok is None or decode_attr is None:
        yield state
        return

    # Case 1: `audio_tokenizer.decode` itself is an nn.Module / hookable object
    if hasattr(decode_attr, "register_forward_pre_hook") and callable(decode_attr.register_forward_pre_hook):
        state["mode"] = "pre_hook"
        sig_hook = None
        try:
            sig_hook = inspect.signature(decode_attr.register_forward_pre_hook)
        except (TypeError, ValueError):
            sig_hook = None

        if sig_hook is not None and "with_kwargs" in sig_hook.parameters:
            def _pre_hook_kw(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                tok = _extract_tensor_from_decode_call(args, kwargs)
                if tok is not None:
                    state["captured"].append(tok)

            handle = decode_attr.register_forward_pre_hook(_pre_hook_kw, with_kwargs=True)
        else:
            def _pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
                tok = _extract_tensor_from_decode_call(args, {})
                if tok is not None:
                    state["captured"].append(tok)

            handle = decode_attr.register_forward_pre_hook(_pre_hook)

        try:
            yield state
        finally:
            try:
                handle.remove()
            except Exception:
                pass
        return

    # Case 2: Standard `k2-fsa/OmniVoice@e3c7218c3b` HiggsAudioTokenizer.decode bound method
    state["mode"] = "method_wrapper"
    orig_decode = audio_tok.decode

    def _wrapped_decode(*args: Any, **kwargs: Any) -> Any:
        tok = _extract_tensor_from_decode_call(args, kwargs)
        if tok is not None:
            state["captured"].append(tok)
        return orig_decode(*args, **kwargs)

    audio_tok.decode = _wrapped_decode
    try:
        yield state
    finally:
        audio_tok.decode = orig_decode


def _extract_ref_token_frames_and_dur(
    vc_prompt: Any,
    model: Any,
    fallback_wav_path: Path | str | None = None,
) -> tuple[int | None, float | None]:
    """Read `(n_ref_frames, ref_dur_s)` from `voice_clone_prompt`, falling back to WAV length."""
    n_frames: int | None = None
    ref_dur_s: float | None = None
    if vc_prompt is not None:
        vp = vc_prompt[0] if isinstance(vc_prompt, (list, tuple)) and len(vc_prompt) > 0 else vc_prompt
        if isinstance(vp, Mapping):
            tok_obj = W2._first_not_none(vp.get("ref_audio_tokens"), vp.get("audio_tokens"))
            vp_fr = vp.get("frame_rate")
        else:
            tok_obj = W2._first_not_none(
                getattr(vp, "ref_audio_tokens", None),
                getattr(vp, "audio_tokens", None),
            )
            vp_fr = getattr(vp, "frame_rate", None)
        if tok_obj is not None:
            if hasattr(tok_obj, "shape") and len(tok_obj.shape) >= 1:
                n_frames = int(tok_obj.shape[-1])
            elif isinstance(tok_obj, (list, tuple)) and len(tok_obj) > 0:
                inner: Any = tok_obj
                while isinstance(inner, (list, tuple)) and len(inner) > 0 and isinstance(inner[0], (list, tuple)):
                    inner = inner[0]
                n_frames = len(inner)
            fr_val = W2._first_not_none(
                vp_fr,
                getattr(model, "frame_rate", None),
                getattr(getattr(model, "audio_tokenizer", None), "frame_rate", None),
                DEFAULT_HIGGS_FRAME_RATE,
            )
            try:
                fr_f = float(fr_val)
                if n_frames is not None and n_frames > 0 and fr_f > 0:
                    ref_dur_s = float(n_frames / fr_f)
            except (TypeError, ValueError):
                pass
    if ref_dur_s is None and fallback_wav_path:
        try:
            info = sf.info(str(fallback_wav_path))
            if info.samplerate > 0:
                ref_dur_s = float(info.frames / float(info.samplerate))
        except Exception:
            pass
    return n_frames, ref_dur_s


def _resolve_generation_config_cls(explicit_cls: Any | None = None) -> Any | None:
    if explicit_cls is not None:
        return explicit_cls
    for mod_name in ("omnivoice.models.omnivoice", "omnivoice"):
        try:
            mod = __import__(mod_name, fromlist=["OmniVoiceGenerationConfig"])
            cls = getattr(mod, "OmniVoiceGenerationConfig", None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return None


def build_omnivoice_generate_kwargs(
    model: Any,
    *,
    text: str,
    vc_prompt: Any,
    language: str = W2.OMNIVOICE_LANG_ID,
    num_step: int = 32,
    guidance_scale: float = 2.0,
    t_shift: float = 0.1,
    speed: float = 1.0,
    class_temperature: float = 0.0,
    position_temperature: float = 5.0,
    layer_penalty_factor: float = 5.0,
    denoise: bool = DEFAULT_DENOISE,
    duration: float | None = None,
    generation_config_cls: Any | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Safely build kwargs for `model.generate(...)` via `inspect.signature` / `OmniVoiceGenerationConfig`."""
    sig = inspect.signature(model.generate)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    core_kw: dict[str, Any] = {
        "text": str(text),
        "language": str(language),
        "voice_clone_prompt": vc_prompt,
        "speed": float(speed),
        "postprocess_output": False,
        "pad_duration": 0.0,
        "fade_duration": 0.0,
    }
    if duration is not None:
        core_kw["duration"] = float(duration)

    sampling_knobs: dict[str, Any] = {
        "num_step": int(num_step),
        "guidance_scale": float(guidance_scale),
        "t_shift": float(t_shift),
        "class_temperature": float(class_temperature),
        "position_temperature": float(position_temperature),
        "layer_penalty_factor": float(layer_penalty_factor),
        "denoise": bool(denoise),
    }

    final_kw: dict[str, Any] = {}
    dropped: list[str] = []

    for k, v in core_kw.items():
        if k in params or has_var_kw:
            final_kw[k] = v
        else:
            dropped.append(k)

    # Check if sampling knobs fit directly or via `**kwargs`; otherwise route into `generation_config`
    unmatched_knobs: dict[str, Any] = {}
    for k, v in sampling_knobs.items():
        if k in params or has_var_kw:
            final_kw[k] = v
        else:
            unmatched_knobs[k] = v

    if unmatched_knobs:
        if "generation_config" in params:
            cfg_cls = _resolve_generation_config_cls(generation_config_cls)
            if cfg_cls is not None:
                try:
                    cfg_sig = inspect.signature(cfg_cls)
                    cfg_has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cfg_sig.parameters.values())
                    cfg_kw = {}
                    for k, v in unmatched_knobs.items():
                        if k in cfg_sig.parameters or cfg_has_var:
                            cfg_kw[k] = v
                        else:
                            dropped.append(k)
                    final_kw["generation_config"] = cfg_cls(**cfg_kw)
                except Exception:
                    dropped.extend(unmatched_knobs.keys())
            else:
                dropped.extend(unmatched_knobs.keys())
        else:
            dropped.extend(unmatched_knobs.keys())

    return final_kw, sorted(set(dropped))


def _load_manifest_and_refs(
    manifest_path: Path | str,
    refs_json_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    refs: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        jobs = list(raw.get("jobs") or [])
        for rid, rinfo in (raw.get("refs") or {}).items():
            refs[str(rid)] = dict(rinfo)
    elif isinstance(raw, list):
        jobs = [dict(j) for j in raw]
    else:
        raise ValueError(f"Unsupported manifest JSON format in {manifest_path}")

    if refs_json_path is not None:
        ref_raw = json.loads(Path(refs_json_path).read_text(encoding="utf-8"))
        if isinstance(ref_raw, dict):
            if "refs" in ref_raw and isinstance(ref_raw["refs"], Mapping):
                for rid, rinfo in ref_raw["refs"].items():
                    refs[str(rid)] = dict(rinfo)
            else:
                for rid, rinfo in ref_raw.items():
                    if isinstance(rinfo, Mapping):
                        refs[str(rid)] = dict(rinfo)
        elif isinstance(ref_raw, list):
            for rinfo in ref_raw:
                rid = str(rinfo.get("ref_id") or rinfo.get("id"))
                refs[rid] = dict(rinfo)
    return jobs, refs


def _prepare_ref_entry(
    ref_id: str,
    ref_spec: Mapping[str, Any],
    *,
    model: Any,
    cache_dir: Path,
    tone_style: str = "unicode",
    strip_downstep: bool = True,
) -> dict[str, Any]:
    """Ensure 1-sentence ref, match to `-20.0 dBFS`, validate toned `ref_text`, and build `voice_clone_prompt`."""
    ref_wav = ref_spec.get("ref_wav") or ref_spec.get("wav_path") or ref_spec.get("wav")
    ref_text = ref_spec.get("ref_text") or ref_spec.get("text")
    if not ref_text and ref_spec.get("ref_txt"):
        ref_text = Path(str(ref_spec["ref_txt"])).read_text(encoding="utf-8").strip()
    if not ref_wav:
        raise ValueError(f"Ref {ref_id!r} missing ref_wav")
    if not ref_text:
        raise ValueError(f"Ref {ref_id!r} missing ref_text")

    norm_ref_text = W2.normalize_toned_text(str(ref_text).strip(), strip_downstep=strip_downstep)
    W2.validate_toned_text(norm_ref_text, expected_style=tone_style, label=f"ref:{ref_id}")

    ref_work = cache_dir / f"ref_{ref_id}"
    ref_work.mkdir(parents=True, exist_ok=True)
    split_res = W2.ensure_single_sentence_ref(
        ref_wav=Path(str(ref_wav)),
        ref_text=norm_ref_text,
        out_dir=ref_work,
        target_rms_dbfs=W2.OMNIVOICE_REF_TARGET_DBFS,
    )
    active_wav = Path(split_res["ref_wav"])
    active_text = str(split_res["ref_text"])

    norm_wav = ref_work / f"{ref_id}_n20db.wav"
    lm_info = W2.write_loudness_matched_wav(active_wav, norm_wav, target_rms_dbfs=W2.OMNIVOICE_REF_TARGET_DBFS)

    preprocess_prompt = bool(ref_spec.get("preprocess_prompt", True))
    vcp_sig = inspect.signature(model.create_voice_clone_prompt)
    vcp_kw: dict[str, Any] = {
        "ref_audio": str(norm_wav),
        "ref_text": active_text,
    }
    if "preprocess_prompt" in vcp_sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in vcp_sig.parameters.values()
    ):
        vcp_kw["preprocess_prompt"] = preprocess_prompt

    with _inference_ctx():
        vc_prompt = model.create_voice_clone_prompt(**vcp_kw)

    ref_frames, ref_dur_s = _extract_ref_token_frames_and_dur(vc_prompt, model, fallback_wav_path=norm_wav)
    return {
        "ref_id": ref_id,
        "vc_prompt": vc_prompt,
        "ref_wav": str(norm_wav),
        "ref_text": active_text,
        "ref_text_stripped_len": len(W2.strip_surface_tones(active_text)),
        "ref_frames": ref_frames,
        "ref_dur_s": ref_dur_s,
        "was_split": bool(split_res["was_split"]),
        "preprocess_prompt": preprocess_prompt,
        "loudness_info": lm_info,
    }


def run_bo8_manifest(
    jobs: Sequence[Mapping[str, Any]],
    refs: Mapping[str, Mapping[str, Any]],
    *,
    ckpt_dir: str | Path | None = None,
    device: str = "cuda",
    telemetry_path: Path | str | None = None,
    work_dir: Path | str | None = None,
    force: bool = False,
    tone_style: str = "unicode",
    strip_downstep: bool = True,
    max_internal_pause_ms: float = W2.WAVE3_MAX_INTERNAL_PAUSE_MS,
    target_internal_pause_ms: float = W2.WAVE3_TARGET_INTERNAL_PAUSE_MS,
    soften_tail_cliff: bool = W2.WAVE3_SOFTEN_TAIL_CLIFF,
    tail_cliff_drop_db: float = 25.0,
    tail_cliff_fade_ms: float = 25.0,
    # Test injection hooks (CPU pytest without GPU / omnivoice package)
    model: Any | None = None,
    lang_ids: set[str] | None = None,
    generation_config_cls: Any | None = None,
) -> dict[str, Any]:
    """Execute a Wave 3 Step 3.0 manifest with single model load, cached refs, and `(8, T)` capture."""
    wdir = Path(work_dir) if work_dir is not None else Path(".")
    wdir.mkdir(parents=True, exist_ok=True)
    tel_p = Path(telemetry_path) if telemetry_path is not None else (wdir / "worker_telemetry.jsonl")

    # Fast check: if all jobs are already valid on disk and not force, avoid even loading model
    pending_indices: list[int] = []
    skipped_jobs: list[str] = []
    for idx, job in enumerate(jobs):
        wav_ok = is_valid_wav_file(job.get("wav_path"))
        save_tok = bool(job.get("save_tokens", False))
        tok_ok = (not save_tok) or is_valid_token_npy(job.get("token_path"))
        if (not force) and wav_ok and tok_ok:
            skipped_jobs.append(str(job.get("job_id") or idx))
        else:
            pending_indices.append(idx)

    t_start = time.perf_counter()
    model_load_secs = 0.0
    owns_model = False
    active_model = model

    if pending_indices and active_model is None:
        if not ckpt_dir:
            raise ValueError("ckpt_dir is required when no model instance is injected")
        import torch
        from omnivoice import OmniVoice
        from omnivoice.utils import lang_map

        lang_map.LANG_IDS.add(W2.OMNIVOICE_LANG_ID)
        t_ld = time.perf_counter()
        dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32
        active_model = OmniVoice.from_pretrained(
            str(ckpt_dir),
            device_map=device,
            dtype=dtype,
            load_asr=False,
        )
        model_load_secs = time.perf_counter() - t_ld
        owns_model = True
    elif lang_ids is not None:
        lang_ids.add(W2.OMNIVOICE_LANG_ID)
    else:
        try:
            from omnivoice.utils import lang_map

            lang_map.LANG_IDS.add(W2.OMNIVOICE_LANG_ID)
        except ImportError:
            pass

    ref_cache: dict[str, dict[str, Any]] = {}
    ref_cache_dir = wdir / "_ref_cache"
    n_completed = 0
    n_failed = 0
    n_token_captured = 0
    n_retries_total = 0
    results: list[dict[str, Any]] = []

    try:
        sr = int(getattr(active_model, "sampling_rate", W2.OMNIVOICE_SR) or W2.OMNIVOICE_SR) if active_model is not None else W2.OMNIVOICE_SR
        frame_rate = float(
            W2._first_not_none(
                getattr(active_model, "frame_rate", None),
                getattr(getattr(active_model, "audio_tokenizer", None), "frame_rate", None),
                DEFAULT_HIGGS_FRAME_RATE,
            )
        ) if active_model is not None else DEFAULT_HIGGS_FRAME_RATE

        for idx in pending_indices:
            job = jobs[idx]
            job_id = str(job.get("job_id") or f"job_{idx:04d}")
            phase = str(job.get("phase") or "unknown")
            prompt_id = str(job.get("prompt_id") or job_id)
            ref_id = str(job.get("ref_id") or "")
            base_seed = int(job.get("seed", 42))
            num_step = int(job.get("num_step", 32))
            guidance_scale = float(job.get("guidance_scale", 2.0))
            t_shift = float(job.get("t_shift", 0.1))
            speed = float(job.get("speed", 1.0))
            class_temperature = float(job.get("class_temperature", 0.0))
            position_temperature = float(job.get("position_temperature", 5.0))
            layer_penalty_factor = float(job.get("layer_penalty_factor", 5.0))
            denoise = bool(job.get("denoise", DEFAULT_DENOISE))
            min_duration_s = float(job["min_duration_s"]) if job.get("min_duration_s") is not None else None
            duration_override = float(job["duration_override"]) if job.get("duration_override") is not None else None
            save_tokens = bool(job.get("save_tokens", False))
            wav_path = Path(str(job["wav_path"]))
            token_path = Path(str(job["token_path"])) if job.get("token_path") else None
            min_voiced_frac = float(job["min_voiced_frac"]) if job.get("min_voiced_frac") is not None else None
            max_retries = max(0, int(job.get("max_retries", 2 if min_voiced_frac is not None else 0)))
            job_strip_ds = bool(job.get("strip_downstep", strip_downstep))
            job_tone_style = str(job.get("tone_style", tone_style))

            # Build/reuse cached voice_clone_prompt per ref_id
            if ref_id not in ref_cache:
                if ref_id not in refs:
                    raise KeyError(f"Job {job_id!r} references unknown ref_id {ref_id!r}")
                ref_cache[ref_id] = _prepare_ref_entry(
                    ref_id,
                    refs[ref_id],
                    model=active_model,
                    cache_dir=ref_cache_dir,
                    tone_style=job_tone_style,
                    strip_downstep=job_strip_ds,
                )
            ref_entry = ref_cache[ref_id]

            # Validate & normalize prompt text
            norm_text = W2.normalize_toned_text(str(job["text"]), strip_downstep=job_strip_ds)
            W2.validate_toned_text(norm_text, expected_style=job_tone_style, label=f"job:{job_id}")

            # Duration floor / override policy
            est_s: float | None = None
            passed_duration: float | None = None
            if duration_override is not None:
                passed_duration = float(duration_override)
            elif min_duration_s is not None and ref_entry["ref_dur_s"] is not None and ref_entry["ref_text_stripped_len"] > 0:
                prompt_stripped_len = len(W2.strip_surface_tones(norm_text))
                est_s = (
                    (float(prompt_stripped_len) / float(ref_entry["ref_text_stripped_len"]))
                    * float(ref_entry["ref_dur_s"])
                    / max(speed, 1e-6)
                )
                if est_s < min_duration_s:
                    passed_duration = float(min_duration_s)

            # Generate with optional low-voiced-frac retry (e.g. CF-40 short prompts)
            t_job = time.perf_counter()
            attempt = 0
            best_wav: np.ndarray | None = None
            best_raw_dur = 0.0
            best_raw_cliff: dict[str, Any] | None = None
            best_tok: np.ndarray | None = None
            best_tok_meta: dict[str, Any] = {}
            best_cap_mode = "none"
            best_voiced_frac: float | None = None
            best_seed = base_seed
            dropped_knobs: list[str] = []
            err_msg = ""

            try:
                while True:
                    cur_seed = base_seed + attempt * 1009
                    _seed_all(cur_seed)
                    gen_kw, dropped_knobs = build_omnivoice_generate_kwargs(
                        active_model,
                        text=norm_text,
                        vc_prompt=ref_entry["vc_prompt"],
                        language=W2.OMNIVOICE_LANG_ID,
                        num_step=num_step,
                        guidance_scale=guidance_scale,
                        t_shift=t_shift,
                        speed=speed,
                        class_temperature=class_temperature,
                        position_temperature=position_temperature,
                        layer_penalty_factor=layer_penalty_factor,
                        denoise=denoise,
                        duration=passed_duration,
                        generation_config_cls=generation_config_cls,
                    )

                    if save_tokens:
                        with capture_decode_tokens(active_model) as cap_state:
                            with _inference_ctx():
                                out = active_model.generate(**gen_kw)
                    else:
                        cap_state = {"captured": [], "mode": "none"}
                        with _inference_ctx():
                            out = active_model.generate(**gen_kw)

                    raw_wav = W2._to_f32_mono(out)
                    raw_dur = float(len(raw_wav) / float(sr)) if sr > 0 else 0.0
                    raw_cliff = W2.measure_tail_cliff_db(raw_wav, sr, drop_threshold_db=float(tail_cliff_drop_db))
                    trimmed_wav = W2.trim_generated_audio_f32(
                        raw_wav,
                        sr,
                        max_internal_pause_ms=float(max_internal_pause_ms),
                        target_internal_pause_ms=float(target_internal_pause_ms),
                        soften_tail_cliff=bool(soften_tail_cliff),
                        tail_cliff_drop_db=float(tail_cliff_drop_db),
                        tail_cliff_fade_ms=float(tail_cliff_fade_ms),
                    )

                    tok_arr: np.ndarray | None = None
                    tok_meta: dict[str, Any] = {"token_chunks": 0}
                    if save_tokens and cap_state["captured"]:
                        tok_arr, tok_meta = _assemble_captured_higgs_tokens(
                            cap_state["captured"],
                            num_codebooks=DEFAULT_HIGGS_NUM_CODEBOOKS,
                            ref_token_frames=ref_entry["ref_frames"],
                            raw_wav_len=len(raw_wav),
                            sr=sr,
                            frame_rate=frame_rate,
                        )

                    vf = _estimate_fast_voiced_frac(trimmed_wav, sr) if min_voiced_frac is not None else None
                    if best_wav is None or (vf is not None and (best_voiced_frac is None or vf > best_voiced_frac)):
                        best_wav = trimmed_wav
                        best_raw_dur = raw_dur
                        best_raw_cliff = raw_cliff
                        best_tok = tok_arr
                        best_tok_meta = tok_meta
                        best_cap_mode = str(cap_state["mode"])
                        best_voiced_frac = vf
                        best_seed = cur_seed

                    if min_voiced_frac is None or (vf is not None and vf >= min_voiced_frac) or attempt >= max_retries:
                        break
                    attempt += 1
                    n_retries_total += 1

                assert best_wav is not None
                _write_wav_pcm16_atomic(wav_path, best_wav, sr)
                trimmed_dur = float(len(best_wav) / float(sr)) if sr > 0 else 0.0
                trim_removed_s = round(max(0.0, best_raw_dur - trimmed_dur), 4)
                trim_kept_ratio = round(trimmed_dur / max(best_raw_dur, 1e-6), 4)
                cliff_post = W2.measure_tail_cliff_db(best_wav, sr, drop_threshold_db=float(tail_cliff_drop_db))
                raw_cliff_final = best_raw_cliff or {
                    "tail_max_20ms_drop_db": 0.0,
                    "is_hard_tail_cliff": False,
                }

                token_capture_ok = False
                token_shape: list[int] | None = None
                if save_tokens and token_path is not None and best_tok is not None:
                    _write_npy_atomic(token_path, best_tok)
                    token_capture_ok = True
                    token_shape = [int(d) for d in best_tok.shape]
                    n_token_captured += 1

                n_completed += 1
                row = {
                    "job_id": job_id,
                    "phase": phase,
                    "prompt_id": prompt_id,
                    "ref_id": ref_id,
                    "status": "ok",
                    "seed_requested": base_seed,
                    "seed_used": best_seed,
                    "retry_count": attempt,
                    "num_step": num_step,
                    "guidance_scale": guidance_scale,
                    "t_shift": t_shift,
                    "speed": speed,
                    "class_temperature": class_temperature,
                    "position_temperature": position_temperature,
                    "layer_penalty_factor": layer_penalty_factor,
                    "denoise": denoise,
                    "min_duration_s": min_duration_s,
                    "duration_override": duration_override,
                    "estimated_duration_s": round(est_s, 4) if est_s is not None else None,
                    "passed_duration_s": round(passed_duration, 4) if passed_duration is not None else None,
                    "raw_duration_s": round(best_raw_dur, 4),
                    "trimmed_duration_s": round(trimmed_dur, 4),
                    "trim_removed_s": trim_removed_s,
                    "trim_kept_ratio": trim_kept_ratio,
                    "voiced_frac_check": round(best_voiced_frac, 4) if best_voiced_frac is not None else None,
                    "raw_tail_max_20ms_drop_db": raw_cliff_final["tail_max_20ms_drop_db"],
                    "raw_is_hard_tail_cliff": bool(raw_cliff_final["is_hard_tail_cliff"]),
                    "tail_max_20ms_drop_db": cliff_post["tail_max_20ms_drop_db"],
                    "is_hard_tail_cliff": cliff_post["is_hard_tail_cliff"],
                    "save_tokens": save_tokens,
                    "token_capture_ok": token_capture_ok,
                    "token_chunks": int(best_tok_meta.get("token_chunks", 0)),
                    "token_shape": token_shape,
                    "token_dtype": str(best_tok.dtype) if best_tok is not None else None,
                    "token_capture_mode": best_cap_mode,
                    "token_meta": best_tok_meta,
                    "dropped_knobs": dropped_knobs,
                    "wav_path": str(wav_path),
                    "token_path": str(token_path) if token_path is not None else None,
                    "synth_secs": round(time.perf_counter() - t_job, 4),
                    "utc": _utc_now(),
                }
            except Exception as exc:
                n_failed += 1
                err_msg = repr(exc)[:400]
                row = {
                    "job_id": job_id,
                    "phase": phase,
                    "prompt_id": prompt_id,
                    "ref_id": ref_id,
                    "status": "error",
                    "error": err_msg,
                    "raw_tail_max_20ms_drop_db": None,
                    "raw_is_hard_tail_cliff": None,
                    "trim_removed_s": None,
                    "trim_kept_ratio": None,
                    "wav_path": str(wav_path),
                    "token_path": str(token_path) if token_path is not None else None,
                    "synth_secs": round(time.perf_counter() - t_job, 4),
                    "utc": _utc_now(),
                }
            _append_jsonl(tel_p, row)
            results.append(row)
    finally:
        if owns_model and active_model is not None:
            del active_model
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    ok_rows = [r for r in results if r.get("status") == "ok"]
    raw_drop_vals = [float(r["raw_tail_max_20ms_drop_db"]) for r in ok_rows if r.get("raw_tail_max_20ms_drop_db") is not None and math.isfinite(float(r["raw_tail_max_20ms_drop_db"]))]
    trim_rem_vals = [float(r["trim_removed_s"]) for r in ok_rows if r.get("trim_removed_s") is not None and math.isfinite(float(r["trim_removed_s"]))]
    trim_kept_vals = [float(r["trim_kept_ratio"]) for r in ok_rows if r.get("trim_kept_ratio") is not None and math.isfinite(float(r["trim_kept_ratio"]))]
    n_raw_hard_tail_cliff = sum(1 for r in ok_rows if bool(r.get("raw_is_hard_tail_cliff")))

    return {
        "n_total": len(jobs),
        "n_skipped_cached": len(skipped_jobs),
        "n_completed": n_completed,
        "n_failed": n_failed,
        "n_token_captured": n_token_captured,
        "n_retries_total": n_retries_total,
        "raw_tail_max_20ms_drop_db": round(float(np.mean(raw_drop_vals)), 4) if raw_drop_vals else None,
        "raw_is_hard_tail_cliff": bool(n_raw_hard_tail_cliff > 0),
        "n_raw_hard_tail_cliff": int(n_raw_hard_tail_cliff),
        "trim_removed_s": round(float(np.mean(trim_rem_vals)), 4) if trim_rem_vals else None,
        "trim_kept_ratio": round(float(np.mean(trim_kept_vals)), 4) if trim_kept_vals else None,
        "refs_cached": sorted(ref_cache.keys()),
        "model_load_secs": round(model_load_secs, 3),
        "wall_secs": round(time.perf_counter() - t_start, 3),
        "telemetry_path": str(tel_p),
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 3 Step 3.0 single-load OmniVoice batch & (8, T) token worker")
    p.add_argument("--manifest", required=True, help="JSON manifest containing refs + jobs list")
    p.add_argument("--refs-json", default=None, help="Optional separate refs JSON mapping ref_id -> {ref_wav, ref_text}")
    p.add_argument("--ckpt-dir", required=True, help="OmniVoice checkpoint directory (e.g. arm_d_v3_adapt400_s300)")
    p.add_argument("--device", default="cuda", help="Target device (cuda or cpu)")
    p.add_argument("--work-dir", default=None, help="Working directory for ref cache & telemetry")
    p.add_argument("--telemetry-jsonl", default=None, help="Path to append worker_telemetry.jsonl")
    p.add_argument("--summary-json", default=None, help="Optional path to write run summary JSON")
    p.add_argument("--tone-style", default="unicode", choices=("unicode", "ascii"))
    p.add_argument("--no-strip-downstep", action="store_true", help="Do not strip downstep markers")
    p.add_argument("--max-internal-pause-ms", type=float, default=W2.WAVE3_MAX_INTERNAL_PAUSE_MS)
    p.add_argument("--target-internal-pause-ms", type=float, default=W2.WAVE3_TARGET_INTERNAL_PAUSE_MS)
    p.add_argument("--no-soften-tail-cliff", action="store_true")
    p.add_argument("--tail-cliff-drop-db", type=float, default=25.0)
    p.add_argument("--tail-cliff-fade-ms", type=float, default=25.0)
    p.add_argument("--force", action="store_true", help="Overwrite existing valid WAVs and token files")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    jobs, refs = _load_manifest_and_refs(args.manifest, args.refs_json)
    work_dir = Path(args.work_dir) if args.work_dir else Path(args.manifest).resolve().parent
    tel_p = Path(args.telemetry_jsonl) if args.telemetry_jsonl else (work_dir / "worker_telemetry.jsonl")
    summary = run_bo8_manifest(
        jobs,
        refs,
        ckpt_dir=args.ckpt_dir,
        device=args.device,
        telemetry_path=tel_p,
        work_dir=work_dir,
        force=bool(args.force),
        tone_style=args.tone_style,
        strip_downstep=not bool(args.no_strip_downstep),
        max_internal_pause_ms=args.max_internal_pause_ms,
        target_internal_pause_ms=args.target_internal_pause_ms,
        soften_tail_cliff=not bool(args.no_soften_tail_cliff),
        tail_cliff_drop_db=args.tail_cliff_drop_db,
        tail_cliff_fade_ms=args.tail_cliff_fade_ms,
    )
    if args.summary_json:
        W2.write_json_atomic(args.summary_json, summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "results"},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0 if summary["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
