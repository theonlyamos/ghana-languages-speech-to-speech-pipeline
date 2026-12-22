#!/usr/bin/env python3
"""Stage 3 Round 2 zero-shot Twi TTS backbone bake-off (Colab L4 or CPU tests).

Evaluates candidate zero-shot / pretrained Twi TTS backbones on the locked 30 WAXAL
sentences (`results/stage3_voice_round1/eval_sentences_30.json`):
  - `omnivoice_waxal_s4`:      k2-fsa/OmniVoice + waxal_s4 ref + language="tw"
  - `omnivoice_bible`:         k2-fsa/OmniVoice + locked bible ref + language="tw"
  - `omnivoice_auto`:          k2-fsa/OmniVoice prompt-free + language="tw"
  - `voxcpm_ghana72k_waxal_s4`: ghananlpcommunity/ghana-tts-72k + waxal_s4 prompt
  - `voxcpm_ghana72k_bible`:    ghananlpcommunity/ghana-tts-72k + locked bible prompt
  - `voxcpm_ghana72k_native`:   ghananlpcommunity/ghana-tts-72k + Space native Asante Twi prompt
  - `f5_r1_waxal_s4` (opt.):   Stage 3 Round 1 F5 checkpoint + waxal_s4 ref

Verified upstream contracts:
  - OmniVoice (`omnivoice>=0.2.1`, requires `transformers>=5.3.0`):
      OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=..., dtype=torch.float16, load_asr=False)
      Canonical Twi language ID in `omnivoice/utils/lang_map.py` is `"tw"`.
      `model.create_voice_clone_prompt(ref_audio=..., ref_text=..., preprocess_prompt=True)`
      returns a reusable VoiceClonePrompt (avoids Whisper auto-transcription when ref_text is set).
      `model.generate(text=..., language="tw", voice_clone_prompt=...)` returns `list[np.ndarray]`
      at `model.sampling_rate` (24 kHz).
  - Ghana TTS 72k (`voxcpm>=2.0.3`, VoxCPM v1 architecture):
      Download `ghananlpcommunity/ghana-tts-72k` ignoring `optimizer.pth` (5.2 GB),
      `scheduler.pth`, `training_state.json`, and `prompt_audio/*` (0.1 s placeholders; no twi-asante).
      Real native Asante Twi prompts live in the companion Space `ghananlpcommunity/ghana-tts`
      (`prompts/manifest.json`, `prompts/real/twi-asante_0.wav`).
      Set `TORCHDYNAMO_DISABLE=1` and monkeypatch `torchaudio.load` with `soundfile` to avoid
      `torchcodec` CUDA-coupling errors.
      Load via `VoxCPM(voxcpm_model_path=..., enable_denoiser=False, optimize=False, device=...)`.
      Exact language-tag rule (`ghananlpcommunity/ghana-tts/app.py`):
        With prompt:    `prompt_text = "<|lang:twi-asante|> " + transcript + " "`, `text = target`
        Without prompt: `text = "<|lang:twi-asante|> " + target`
      `cfg_value=2.0`, `inference_timesteps=10`, `normalize=False`; output sr = `model.tts_model.sample_rate` (16 kHz).

Dependency isolation:
  Each synthesis condition can run in a separate backend-specific Python venv
  (`--omnivoice-python`, `--voxcpm-python`, `--f5-python`) via the `synth-worker`
  subcommand so `omnivoice` (`transformers>=5.3.0`), `voxcpm` (`datasets>=3,<4`),
  `f5-tts`, and the base eval/Griot-ASR environment never conflict, GPU VRAM is
  fully released between models, and crashes stay isolated per condition.
"""
from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

DEFAULT_SENTENCES = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_BASELINE_CSV = REPO_ROOT / "results" / "stage3_voice_round1" / "baseline_f5v2_per_clip.csv"
WAXAL_REPO = "google/WaxalNLP"
EAR_TEST_KS = (137, 153, 172, 211)

DEFAULT_CU_PER_HOUR = 2.73  # Measured Colab L4 billing rate
DEFAULT_CU_CAP = 8.0

OMNIVOICE_MODEL_ID = "k2-fsa/OmniVoice"
OMNIVOICE_LANG_CODE = "tw"  # Canonical ID in k2-fsa/OmniVoice/omnivoice/utils/lang_map.py

VOXCPM_MODEL_ID = "ghananlpcommunity/ghana-tts-72k"
VOXCPM_SPACE_ID = "ghananlpcommunity/ghana-tts"
VOXCPM_LANG_TAG = "twi-asante"
VOXCPM_CFG = 2.0
VOXCPM_STEPS = 10
VOXCPM_IGNORE_PATTERNS = (
    "optimizer.pth",
    "scheduler.pth",
    "training_state.json",
    "prompt_audio/*",
)

WAXAL_TWI_TTS_PARQUET = "data/TTS/twi/twi-test-00000.parquet"
WAXAL_S4_EXPECTED_TEXT = "Wiem nsakraeɛ ho nkaebɔ a ɛfa da a wiem bɛyɛ hye kɛse pa ara ho."

REFERENCE_BASELINES = (
    {
        "name": "real_warp (ceiling)",
        "tone_bacc_mean": 0.921,
        "tone_bacc_median": 0.930,
        "cer_pct": None,
        "notes": "PSOLA +4 st / tempo warp ceiling (n=30)",
    },
    {
        "name": "f5v2_ref_bible (gate baseline)",
        "tone_bacc_mean": 0.5182,
        "tone_bacc_median": 0.5220,
        "cer_pct": None,
        "notes": "Locked Stage 3 baseline (bible ref)",
    },
    {
        "name": "stage3_r1_ref_bible",
        "tone_bacc_mean": 0.5081,
        "tone_bacc_median": 0.5176,
        "cer_pct": None,
        "notes": "Round 1 F5 retrain (FAIL, p=0.984)",
    },
    {
        "name": "f5v2_ref_waxal_s4",
        "tone_bacc_mean": 0.4987,
        "tone_bacc_median": 0.5240,
        "cer_pct": None,
        "notes": "F5 v2 with waxal_s4 ref",
    },
    {
        "name": "mms_tts",
        "tone_bacc_mean": 0.413,
        "tone_bacc_median": None,
        "cer_pct": None,
        "notes": "MMS-VITS Twi baseline",
    },
)


# ---------------------------------------------------------------------------
# Atomic I/O & Drive sync helpers (no parselmouth/pandas required in worker)
# ---------------------------------------------------------------------------
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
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


def write_json_atomic(path: Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def write_rows_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return path


def write_csv_atomic(path: Path, df: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def load_sentences(path: Path) -> list[dict]:
    sents = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(sents, list) or not sents:
        raise ValueError(f"Empty or invalid eval sentences JSON: {path}")
    return sents


def _import_eval_gate():
    import stage3_eval_gate as G

    return G


def _import_compare_asr():
    import compare_asr as ASR

    return ASR


def write_text_atomic(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_wav_atomic(path: Path, wav: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(tmp, np.asarray(wav, dtype=np.float32).reshape(-1), int(sr))
    os.replace(tmp, path)
    return path


def copy_file_atomic(src: Path, dst: Path) -> Path:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst


def sync_dir_atomic(src_dir: Path, dst_dir: Path) -> int:
    """Recursively copy files from `src_dir` to `dst_dir` atomically. Returns copied count."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    if not src_dir.exists() or src_dir.resolve() == dst_dir.resolve():
        return 0
    copied = 0
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and not p.name.endswith(".tmp") and not p.name.endswith(".tmp.wav"):
            rel = p.relative_to(src_dir)
            copy_file_atomic(p, dst_dir / rel)
            copied += 1
    return copied


def read_json_safe(path: Path) -> dict | None:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _clean_text(text: str) -> str:
    return " ".join((text or "").split())


def _est_cu(secs: float, cu_per_hour: float) -> float:
    return round(float(secs) / 3600.0 * float(cu_per_hour), 4)


def _gpu_info() -> tuple[str, bool]:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0)), True
    except Exception:
        pass
    return "cpu", False


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Condition specification
# ---------------------------------------------------------------------------
@dataclass
class ConditionSpec:
    name: str
    backend: str  # "omnivoice" | "voxcpm" | "f5"
    ref_name: str  # "waxal_s4" | "bible" | "native_asante" | "none"
    model_id: str
    ref_wav: str | None = None
    ref_text: str | None = None
    vocab_path: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConditionSpec":
        return cls(**data)


def _read_ref_text(path: Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    val = p.read_text(encoding="utf-8").strip()
    return val or None


def build_conditions(
    *,
    waxal_s4_wav: Path | None = None,
    waxal_s4_txt: Path | None = None,
    bible_wav: Path | None = None,
    bible_txt: Path | None = None,
    voxcpm_native_wav: Path | None = None,
    voxcpm_native_txt: Path | None = None,
    f5_r1_ckpt: Path | None = None,
    f5_r1_vocab: Path | None = None,
    include_voxcpm_native: bool = True,
    include_f5_r1: bool = True,
    omnivoice_model: str = OMNIVOICE_MODEL_ID,
    omnivoice_lang: str = OMNIVOICE_LANG_CODE,
    voxcpm_model: str = VOXCPM_MODEL_ID,
    voxcpm_lang_tag: str = VOXCPM_LANG_TAG,
    only_conditions: list[str] | None = None,
) -> list[ConditionSpec]:
    """Assemble the ordered Stage 3 Round 2 bake-off condition list."""
    s4_text = _read_ref_text(waxal_s4_txt)
    bible_text = _read_ref_text(bible_txt)
    native_text = _read_ref_text(voxcpm_native_txt)

    conds: list[ConditionSpec] = [
        ConditionSpec(
            name="omnivoice_waxal_s4",
            backend="omnivoice",
            ref_name="waxal_s4",
            model_id=omnivoice_model,
            ref_wav=str(waxal_s4_wav) if waxal_s4_wav else None,
            ref_text=s4_text,
            params={
                "language": omnivoice_lang,
                "num_step": 32,
                "guidance_scale": 2.0,
                "speed": 1.0,
                "t_shift": 0.1,
                "denoise": True,
                "preprocess_prompt": True,
                "postprocess_output": True,
            },
        ),
        ConditionSpec(
            name="omnivoice_bible",
            backend="omnivoice",
            ref_name="bible",
            model_id=omnivoice_model,
            ref_wav=str(bible_wav) if bible_wav else None,
            ref_text=bible_text,
            params={
                "language": omnivoice_lang,
                "num_step": 32,
                "guidance_scale": 2.0,
                "speed": 1.0,
                "t_shift": 0.1,
                "denoise": True,
                "preprocess_prompt": True,
                "postprocess_output": True,
            },
        ),
        ConditionSpec(
            name="omnivoice_auto",
            backend="omnivoice",
            ref_name="none",
            model_id=omnivoice_model,
            ref_wav=None,
            ref_text=None,
            params={
                "language": omnivoice_lang,
                "num_step": 32,
                "guidance_scale": 2.0,
                "speed": 1.0,
                "t_shift": 0.1,
                "denoise": True,
                "postprocess_output": True,
            },
        ),
        ConditionSpec(
            name="voxcpm_ghana72k_waxal_s4",
            backend="voxcpm",
            ref_name="waxal_s4",
            model_id=voxcpm_model,
            ref_wav=str(waxal_s4_wav) if waxal_s4_wav else None,
            ref_text=s4_text,
            params={
                "lang_tag": voxcpm_lang_tag,
                "cfg_value": VOXCPM_CFG,
                "inference_timesteps": VOXCPM_STEPS,
                "normalize": False,
            },
        ),
        ConditionSpec(
            name="voxcpm_ghana72k_bible",
            backend="voxcpm",
            ref_name="bible",
            model_id=voxcpm_model,
            ref_wav=str(bible_wav) if bible_wav else None,
            ref_text=bible_text,
            params={
                "lang_tag": voxcpm_lang_tag,
                "cfg_value": VOXCPM_CFG,
                "inference_timesteps": VOXCPM_STEPS,
                "normalize": False,
            },
        ),
    ]

    if include_voxcpm_native:
        conds.append(
            ConditionSpec(
                name="voxcpm_ghana72k_native",
                backend="voxcpm",
                ref_name="native_asante",
                model_id=voxcpm_model,
                ref_wav=str(voxcpm_native_wav) if voxcpm_native_wav else None,
                ref_text=native_text,
                params={
                    "lang_tag": voxcpm_lang_tag,
                    "cfg_value": VOXCPM_CFG,
                    "inference_timesteps": VOXCPM_STEPS,
                    "normalize": False,
                    "prompt_source": f"{VOXCPM_SPACE_ID}:prompts/real/twi-asante_0.wav",
                },
            )
        )

    if include_f5_r1:
        conds.append(
            ConditionSpec(
                name="f5_r1_waxal_s4",
                backend="f5",
                ref_name="waxal_s4",
                model_id=str(f5_r1_ckpt) if f5_r1_ckpt else "",
                ref_wav=str(waxal_s4_wav) if waxal_s4_wav else None,
                ref_text=s4_text,
                vocab_path=str(f5_r1_vocab) if f5_r1_vocab else None,
                params={
                    "speed": 1.0,
                    "nfe": 32,
                    "use_ema": True,
                },
            )
        )

    if only_conditions:
        want = set(only_conditions)
        conds = [c for c in conds if c.name in want]
    return conds


# ---------------------------------------------------------------------------
# Reference staging & fallback extractors
# ---------------------------------------------------------------------------
def extract_waxal_twi_fallback_ref(
    out_wav: Path,
    out_txt: Path,
    parquet_path: Path | None = None,
    min_sec: float = 5.0,
    max_sec: float = 9.5,
) -> dict[str, Any]:
    """Extract a clean WAXAL Twi studio ref clip when Drive `waxal_s4` is unavailable.

    Prefers an exact normalized text match to `WAXAL_S4_EXPECTED_TEXT`; otherwise
    selects a clean 5-9.5 s studio utterance from `google/WaxalNLP` `twi-test-00000.parquet`.
    """
    import io

    import pyarrow.parquet as pq

    ASR = _import_compare_asr()
    if parquet_path is None:
        from huggingface_hub import hf_hub_download

        pq_file = Path(hf_hub_download(WAXAL_REPO, WAXAL_TWI_TTS_PARQUET, repo_type="dataset"))
    else:
        pq_file = Path(parquet_path)

    tab = pq.read_table(str(pq_file))
    cols = tab.column_names
    text_col = next((c for c in ("text", "transcription", "sentence") if c in cols), None)
    if text_col is None or "audio" not in cols:
        raise ValueError(f"Expected text & audio columns in {pq_file}; got {cols}")
    id_col = "id" if "id" in cols else None
    spk_col = "speaker_id" if "speaker_id" in cols else None

    target_norm = ASR.normalize(WAXAL_S4_EXPECTED_TEXT)
    best: dict[str, Any] | None = None

    for row in tab.to_pylist():
        raw_text = _clean_text(str(row.get(text_col) or ""))
        audio = row.get("audio")
        if not raw_text or audio is None:
            continue
        try:
            if isinstance(audio, dict) and audio.get("bytes"):
                wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
            elif isinstance(audio, dict) and audio.get("path"):
                wav, sr = sf.read(audio["path"], dtype="float32", always_2d=False)
            else:
                wav, sr = sf.read(io.BytesIO(bytes(audio)), dtype="float32", always_2d=False)
        except Exception:
            continue
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        dur = len(wav) / float(sr)
        rms = float(np.sqrt(np.mean(np.square(wav)))) if len(wav) else 0.0
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        if rms <= 1e-4 or peak >= 0.999:
            continue

        exact_match = ASR.normalize(raw_text) == target_norm
        cand = {
            "wav": wav,
            "sr": int(sr),
            "text": raw_text,
            "id": str(row.get(id_col, "")) if id_col else "",
            "speaker_id": str(row.get(spk_col, "")) if spk_col else "",
            "duration_secs": round(dur, 3),
            "rms": round(rms, 5),
            "exact_s4_match": exact_match,
        }
        if exact_match:
            best = cand
            break
        if min_sec <= dur <= max_sec and 35 <= len(raw_text) <= 160:
            score = rms - 0.01 * abs(dur - 7.5)
            if best is None or score > best.get("_score", -1e9):
                cand["_score"] = score
                best = cand

    if best is None:
        raise RuntimeError(f"Could not find a clean {min_sec}-{max_sec}s WAXAL Twi studio ref in {pq_file}")

    write_wav_atomic(out_wav, best["wav"], best["sr"])
    write_text_atomic(out_txt, best["text"] + "\n")
    return {
        "source": f"{WAXAL_REPO}:{WAXAL_TWI_TTS_PARQUET}",
        "wav": str(out_wav),
        "txt": str(out_txt),
        "id": best["id"],
        "speaker_id": best["speaker_id"],
        "duration_secs": best["duration_secs"],
        "sample_rate": best["sr"],
        "text": best["text"],
        "exact_s4_match": best["exact_s4_match"],
    }


def fetch_voxcpm_native_asante_prompt(
    out_dir: Path,
    space_id: str = VOXCPM_SPACE_ID,
    lang_tag: str = VOXCPM_LANG_TAG,
) -> dict[str, Any]:
    """Download the default real Asante Twi prompt from `ghananlpcommunity/ghana-tts` Space.

    Note: `ghananlpcommunity/ghana-tts-72k/prompt_audio/` omits `twi-asante` and uses 0.1 s
    placeholders for most languages; the companion Space `prompts/manifest.json` holds the
    verified 5.96 s real Asante Twi speaker prompt (`prompts/real/twi-asante_0.wav`).
    """
    from huggingface_hub import hf_hub_download

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(hf_hub_download(space_id, "prompts/manifest.json", repo_type="space"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get(lang_tag) or []
    real_entries = [e for e in entries if e.get("kind") != "studio"]
    chosen = real_entries[0] if real_entries else (entries[0] if entries else None)
    if chosen is None:
        raise RuntimeError(f"No {lang_tag!r} prompt entry found in {space_id}/prompts/manifest.json")

    rel_audio = chosen["audio"]
    remote_path = rel_audio if rel_audio.startswith("prompts/") else f"prompts/{rel_audio}"
    dl_wav = Path(hf_hub_download(space_id, remote_path, repo_type="space"))
    dst_wav = copy_file_atomic(dl_wav, out_dir / "native_asante.wav")
    dst_txt = write_text_atomic(out_dir / "native_asante.txt", _clean_text(chosen["text"]) + "\n")
    return {
        "source": f"{space_id}:{remote_path}",
        "wav": str(dst_wav),
        "txt": str(dst_txt),
        "text": _clean_text(chosen["text"]),
        "speaker": chosen.get("speaker"),
        "gender": chosen.get("gender"),
        "duration_secs": chosen.get("duration"),
        "dnsmos": chosen.get("dnsmos"),
    }


def _is_complete_torch_zip(path: Path) -> bool:
    import re
    import zipfile

    try:
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
    except (OSError, zipfile.BadZipFile):
        return False
    has_pkl = any(i.filename.endswith("data.pkl") and i.file_size > 0 for i in infos)
    has_data = any(re.search(r"(^|/)data/[^/]+$", i.filename) for i in infos)
    return has_pkl and has_data


def resolve_f5_r1_artifacts(
    ckpt_dir: Path,
    log_dir: Path | None = None,
    fallback_vocab_dirs: tuple[Path, ...] = (),
) -> tuple[Path | None, Path | None]:
    """Find newest complete Round 1 F5 checkpoint and its matching vocab.txt.

    Checks `ckpt_dir/vocab.txt` then `log_dir/vocab.txt` FIRST because Stage 3 Round 1
    grew the vocab from 2,563 -> 2,565 (`+ƒ, ʋ`) and saved `vocab.txt` in Round 1 logs.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt: Path | None = None
    if ckpt_dir.is_dir():
        cands = [ckpt_dir / n for n in ("model_backup_a.pt", "model_backup_b.pt", "model_last.pt") if (ckpt_dir / n).exists()]
        good = [p for p in sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True) if _is_complete_torch_zip(p)]
        if good:
            ckpt = good[0]

    vocab: Path | None = None
    search_dirs = [ckpt_dir]
    if log_dir is not None:
        search_dirs.append(Path(log_dir))
    search_dirs.extend(Path(d) for d in fallback_vocab_dirs)
    for d in search_dirs:
        cand = d / "vocab.txt"
        if cand.exists():
            vocab = cand
            break
    return ckpt, vocab


# ---------------------------------------------------------------------------
# Upstream synthesis helpers & timing harness
# ---------------------------------------------------------------------------
def format_voxcpm_inputs(
    target_text: str,
    *,
    lang_tag: str = VOXCPM_LANG_TAG,
    prompt_text: str | None = None,
) -> tuple[str, str | None]:
    """Format `(text, prompt_text)` for `ghananlpcommunity/ghana-tts-72k` (VoxCPM v1).

    Matches `ghananlpcommunity/ghana-tts/app.py`:
      - With prompt: `<|lang:TAG|> ` opens `prompt_text` (with trailing space because
        VoxCPM concatenates `prompt_text + target_text`), and `target_text` has NO tag.
      - Without prompt: `<|lang:TAG|> ` prefixes `target_text`.
    """
    clean_target = _clean_text(target_text)
    tag_prefix = f"<|lang:{lang_tag}|> "
    if prompt_text is not None:
        clean_prompt = _clean_text(prompt_text)
        if not clean_prompt:
            raise ValueError("VoxCPM prompt_text cannot be empty when prompt audio is provided")
        return clean_target, f"{tag_prefix}{clean_prompt} "
    return f"{tag_prefix}{clean_target}", None


def _patch_torchaudio_soundfile() -> None:
    """Monkeypatch `torchaudio.load` with `soundfile.read` (avoids torchcodec errors)."""
    try:
        import torch
        import torchaudio

        if getattr(getattr(torchaudio, "load", None), "_omnivoice_sf_patched", False):
            return

        def _sf_load(
            path,
            frame_offset: int = 0,
            num_frames: int = -1,
            normalize: bool = True,
            channels_first: bool = True,
            format=None,
            buffer_size: int = 4096,
            backend=None,
            *args,
            **kwargs,
        ):
            _ = (normalize, format, buffer_size, backend, args, kwargs)
            start = max(0, int(frame_offset or 0))
            stop = (start + int(num_frames)) if (num_frames is not None and int(num_frames) > 0) else None
            src = os.fspath(path) if isinstance(path, (str, os.PathLike)) else path
            data, sr = sf.read(src, start=start, stop=stop, dtype="float32", always_2d=True)
            arr = data.T.copy() if channels_first else data.copy()
            return torch.from_numpy(arr), int(sr)

        _sf_load._omnivoice_sf_patched = True
        torchaudio.load = _sf_load
    except Exception:
        pass


def _cuda_sync_if_needed(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def run_timed_synthesis(
    sentences: list[dict],
    synth_one_fn: Callable[[dict, int, int], tuple[np.ndarray, int]],
    out_wav_dir: Path,
    *,
    device: str = "cpu",
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    seed: int = 0,
    model_load_secs: float = 0.0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 1-clip warmup (excluded from timing) + timed synthesis of all eval sentences.

    Writes `{k:03d}.wav`, `synth_timings.csv`, and `synth_meta.json` atomically.
    """
    if not sentences:
        raise ValueError("sentences list is empty")

    out_wav_dir = Path(out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    cond_dir = out_wav_dir.parent

    gpu_name, has_cuda = _gpu_info()
    use_cuda = has_cuda and str(device).startswith("cuda")

    # 1-clip warmup excluded from per-clip latency, total synth time, and RTF.
    _cuda_sync_if_needed(device)
    t_warm = time.perf_counter()
    warm_wav, warm_sr = synth_one_fn(sentences[0], -1, seed)
    _cuda_sync_if_needed(device)
    warmup_secs = time.perf_counter() - t_warm
    if len(np.asarray(warm_wav).reshape(-1)) == 0:
        raise RuntimeError("Warmup synthesis returned empty waveform")

    if use_cuda:
        import torch

        torch.cuda.reset_peak_memory_stats()

    rows = []
    total_audio_secs = 0.0
    total_synth_secs = 0.0
    sample_rate_seen = int(warm_sr)

    t_wall_start = time.perf_counter()
    for idx, sent in enumerate(sentences):
        k = int(sent["k"])
        sid = str(sent["id"])
        _cuda_sync_if_needed(device)
        t0 = time.perf_counter()
        wav, sr = synth_one_fn(sent, idx, seed)
        _cuda_sync_if_needed(device)
        elapsed = time.perf_counter() - t0

        wav_arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if len(wav_arr) == 0:
            raise RuntimeError(f"Empty waveform synthesized for k={k}")
        if not np.isfinite(wav_arr).all():
            raise RuntimeError(f"Non-finite waveform values synthesized for k={k}")

        sr_i = int(sr)
        sample_rate_seen = sr_i
        audio_secs = len(wav_arr) / float(sr_i)
        write_wav_atomic(out_wav_dir / f"{k:03d}.wav", wav_arr, sr_i)

        total_audio_secs += audio_secs
        total_synth_secs += elapsed
        rows.append(
            {
                "k": k,
                "id": sid,
                "chars": len(str(sent["text"])),
                "sample_rate": sr_i,
                "audio_secs": round(audio_secs, 4),
                "synth_secs": round(elapsed, 4),
                "rtf": round(elapsed / audio_secs, 4) if audio_secs > 0 else float("nan"),
            }
        )
        if (idx + 1) % 10 == 0 or (idx + 1) == len(sentences):
            print(
                f"  [synth] {idx + 1}/{len(sentences)} clips | "
                f"cum synth={total_synth_secs:.1f}s audio={total_audio_secs:.1f}s "
                f"RTF={total_synth_secs / max(total_audio_secs, 1e-6):.3f}",
                flush=True,
            )

    synth_wall_secs = time.perf_counter() - t_wall_start
    peak_vram_gb = None
    peak_vram_reserved_gb = None
    if use_cuda:
        import torch

        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
        peak_vram_reserved_gb = round(torch.cuda.max_memory_reserved() / (1024.0 ** 3), 3)

    synth_arr = np.array([r["synth_secs"] for r in rows], dtype=float)
    meta = {
        "n_clips": len(rows),
        "sample_rate": sample_rate_seen,
        "device": device,
        "gpu_name": gpu_name,
        "seed": int(seed),
        "model_load_secs": round(float(model_load_secs), 2),
        "warmup_secs": round(float(warmup_secs), 3),
        "total_synth_secs": round(float(total_synth_secs), 3),
        "synth_wall_secs": round(float(synth_wall_secs), 3),
        "total_audio_secs": round(float(total_audio_secs), 3),
        "rtf": round(float(total_synth_secs / total_audio_secs), 4) if total_audio_secs > 0 else None,
        "wall_rtf": round(float(synth_wall_secs / total_audio_secs), 4) if total_audio_secs > 0 else None,
        "mean_clip_synth_secs": round(float(np.mean(synth_arr)), 4),
        "median_clip_synth_secs": round(float(np.median(synth_arr)), 4),
        "p95_clip_synth_secs": round(float(np.percentile(synth_arr, 95)), 4),
        "peak_vram_gb": peak_vram_gb,
        "peak_vram_reserved_gb": peak_vram_reserved_gb,
        "cu_per_hour": float(cu_per_hour),
        "est_cu": _est_cu(model_load_secs + warmup_secs + synth_wall_secs, cu_per_hour),
        "synth_only_est_cu": _est_cu(synth_wall_secs, cu_per_hour),
    }
    if extra_meta:
        meta.update(extra_meta)

    write_rows_csv_atomic(cond_dir / "synth_timings.csv", rows)
    write_json_atomic(cond_dir / "synth_meta.json", meta)
    return meta


def _seed_torch(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synthesize_omnivoice(
    cond: ConditionSpec,
    sentences: list[dict],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Synthesize all eval clips with `k2-fsa/OmniVoice` (load_asr=False, language='tw')."""
    import torch
    from omnivoice import OmniVoice

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    device_map = "cuda:0" if str(device) == "cuda" else str(device)
    t_load = time.perf_counter()
    model = OmniVoice.from_pretrained(
        cond.model_id,
        device_map=device_map,
        dtype=dtype,
        load_asr=False,
    )
    sr = int(getattr(model, "sampling_rate", 24000) or 24000)
    params = dict(cond.params)
    lang = params.get("language", OMNIVOICE_LANG_CODE)
    num_step = int(params.get("num_step", 32))
    guidance_scale = float(params.get("guidance_scale", 2.0))
    speed = float(params.get("speed", 1.0))
    t_shift = float(params.get("t_shift", 0.1))
    denoise = bool(params.get("denoise", True))
    preprocess_prompt = bool(params.get("preprocess_prompt", True))
    postprocess_output = bool(params.get("postprocess_output", True))

    voice_clone_prompt = None
    if cond.ref_name != "none":
        if not cond.ref_wav or not Path(cond.ref_wav).exists():
            raise FileNotFoundError(
                f"OmniVoice reference WAV missing for {cond.name} (ref={cond.ref_name}): {cond.ref_wav!r}"
            )
        if not cond.ref_text:
            raise ValueError(f"OmniVoice ref_text required for {cond.name} to avoid Whisper ASR load")
        voice_clone_prompt = model.create_voice_clone_prompt(
            ref_audio=str(cond.ref_wav),
            ref_text=cond.ref_text,
            preprocess_prompt=preprocess_prompt,
        )
    load_secs = time.perf_counter() - t_load
    print(
        f"[omnivoice] loaded {cond.model_id} on {device} ({dtype}) in {load_secs:.1f}s | "
        f"sr={sr} lang={lang!r} prompt={cond.ref_name}",
        flush=True,
    )

    def _synth_one(sent: dict, _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        _seed_torch(base_seed)
        kw = dict(
            text=_clean_text(sent["text"]),
            language=lang,
            num_step=num_step,
            guidance_scale=guidance_scale,
            speed=speed,
            t_shift=t_shift,
            denoise=denoise,
            postprocess_output=postprocess_output,
        )
        if voice_clone_prompt is not None:
            kw["voice_clone_prompt"] = voice_clone_prompt
        audios = model.generate(**kw)
        wav = audios[0]
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), sr

    try:
        return run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "omnivoice",
                "model_id": cond.model_id,
                "language": lang,
                "ref_name": cond.ref_name,
                "ref_wav": cond.ref_wav,
                "dtype": str(dtype).replace("torch.", ""),
            },
        )
    finally:
        del model
        _free_cuda()


def _voxcpm_accepts_seed(model: Any) -> bool:
    """Return True only if VoxCPM's underlying `_generate` (or `generate`) accepts `seed`.

    `voxcpm==2.0.3` wraps `_generate` with `generate(*args, **kwargs)`, so inspecting
    `generate` alone sees `**kwargs` even though `_generate()` rejects `seed`.
    """
    target = getattr(model, "_generate", None) or getattr(model, "generate", None)
    if target is None:
        return False
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return "seed" in params


def _resolve_voxcpm_model_dir(model_id: str) -> str:
    if Path(model_id).is_dir():
        return str(model_id)
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_id,
        ignore_patterns=list(VOXCPM_IGNORE_PATTERNS),
    )


def _load_voxcpm_lora_config(
    lora_weights_path: str | Path | None,
    lora_config: Any = None,
    model_dir: str | Path | None = None,
) -> tuple[Any, dict[str, Any] | None]:
    """Resolve a VoxCPM `LoRAConfig` object (or dict for mocks) + raw dict.

    When `lora_config` is None and `lora_weights_path` is a directory containing
    `lora_config.json`, automatically loads the saved config so `r`/`alpha` match.
    """
    raw_cfg: dict[str, Any] | None = None
    if lora_config is not None:
        if isinstance(lora_config, dict):
            raw_cfg = dict(lora_config)
        else:
            raw_dict = getattr(lora_config, "__dict__", None)
            return lora_config, (dict(raw_dict) if isinstance(raw_dict, dict) else None)
    elif lora_weights_path is not None:
        lp = Path(lora_weights_path)
        cfg_file = lp / "lora_config.json" if lp.is_dir() else lp.parent / "lora_config.json"
        if cfg_file.is_file():
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                inner = loaded.get("lora_config", loaded)
                if isinstance(inner, dict) and inner:
                    raw_cfg = dict(inner)

    if raw_cfg is None:
        return None, None

    arch = "voxcpm"
    if model_dir is not None:
        cpath = Path(model_dir) / "config.json"
        if cpath.is_file():
            try:
                arch = str(json.loads(cpath.read_text(encoding="utf-8")).get("architecture", "voxcpm")).lower()
            except Exception:
                arch = "voxcpm"

    try:
        if arch == "voxcpm2":
            from voxcpm.model.voxcpm2 import LoRAConfig as _LoRAConfig
        else:
            from voxcpm.model.voxcpm import LoRAConfig as _LoRAConfig
        return _LoRAConfig(**raw_cfg), raw_cfg
    except Exception:
        return dict(raw_cfg), raw_cfg


def _callable_accepts_param(target: Any, name: str) -> bool:
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _format_voxcpm_prompt_and_target(
    target_text: str,
    *,
    lang_tag: str,
    use_lang_tag: bool,
    ref_name: str,
    ref_wav: str | None,
    ref_text: str | None,
) -> tuple[str, str | None, str | None]:
    """Return `(tgt_text, prompt_wav_path, prompt_text)` honoring `use_lang_tag` and `ref_name=='none'`."""
    has_prompt = (str(ref_name) != "none") and (ref_wav is not None)
    if has_prompt:
        if not ref_text or not str(ref_text).strip():
            raise ValueError(f"VoxCPM prompt transcript required when ref_name={ref_name!r}")
        if use_lang_tag:
            tgt, ptxt = format_voxcpm_inputs(target_text, lang_tag=lang_tag, prompt_text=ref_text)
        else:
            tgt = _clean_text(target_text)
            ptxt = f"{_clean_text(ref_text)} "
        return tgt, str(ref_wav), ptxt

    if use_lang_tag:
        tgt, _ = format_voxcpm_inputs(target_text, lang_tag=lang_tag, prompt_text=None)
    else:
        tgt = _clean_text(target_text)
    return tgt, None, None


def _make_voxcpm_synth_one(
    model: Any,
    sr: int,
    *,
    ref_name: str,
    ref_wav: str | None,
    ref_text: str | None,
    lang_tag: str,
    use_lang_tag: bool,
    cfg_value: float,
    steps: int,
    normalize: bool,
    accepts_seed: bool,
) -> Callable[[dict, int, int], tuple[np.ndarray, int]]:
    def _synth_one(sent: dict, _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        tgt_text, prompt_wav_path, prompt_text = _format_voxcpm_prompt_and_target(
            sent["text"],
            lang_tag=lang_tag,
            use_lang_tag=use_lang_tag,
            ref_name=ref_name,
            ref_wav=ref_wav,
            ref_text=ref_text,
        )
        kw: dict[str, Any] = dict(
            text=tgt_text,
            cfg_value=cfg_value,
            inference_timesteps=steps,
            normalize=normalize,
        )
        if accepts_seed:
            kw["seed"] = base_seed
        else:
            try:
                import torch

                torch.manual_seed(int(base_seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(base_seed))
            except ImportError:
                pass
        if prompt_wav_path is not None:
            kw["prompt_wav_path"] = prompt_wav_path
            kw["prompt_text"] = prompt_text
        wav = model.generate(**kw)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), sr

    return _synth_one


def _instantiate_voxcpm_with_fallback(
    voxcpm_cls: Any,
    model_dir: str,
    *,
    device: str,
    optimize: bool = False,
    lora_config: Any = None,
    lora_weights_path: str | None = None,
    warmup_fn: Callable[[Any], None] | None = None,
) -> tuple[Any, bool, str, float]:
    """Instantiate `VoxCPM` with optional `optimize=True` (popping `TORCHDYNAMO_DISABLE`),
    1-clip warmup validation, and automatic fallback to `optimize=False` on error."""
    init_target = voxcpm_cls.__init__ if isinstance(voxcpm_cls, type) else voxcpm_cls
    init_kw: dict[str, Any] = dict(
        voxcpm_model_path=model_dir,
        enable_denoiser=False,
        device=device,
    )
    if lora_config is not None:
        if _callable_accepts_param(init_target, "lora_config"):
            init_kw["lora_config"] = lora_config
        else:
            raise RuntimeError(
                "Installed VoxCPM does not accept `lora_config`; install OpenBMB/VoxCPM@300e4260b5."
            )
    if lora_weights_path is not None:
        if _callable_accepts_param(init_target, "lora_weights_path"):
            init_kw["lora_weights_path"] = str(lora_weights_path)
        else:
            raise RuntimeError(
                "Installed VoxCPM does not accept `lora_weights_path`; install OpenBMB/VoxCPM@300e4260b5."
            )

    optimize_requested = bool(optimize)
    optimize_used = False
    optimize_fallback_error = ""
    t_load = time.perf_counter()

    if optimize_requested:
        os.environ.pop("TORCHDYNAMO_DISABLE", None)
        model = None
        try:
            model = voxcpm_cls(**init_kw, optimize=True)
            if warmup_fn is not None:
                warmup_fn(model)
            optimize_used = True
        except Exception as exc:  # noqa: BLE001 - auto-fallback to eager mode
            optimize_fallback_error = repr(exc)[:500]
            print(
                f"[voxcpm] optimize=True failed ({optimize_fallback_error}); falling back to optimize=False",
                flush=True,
            )
            if model is not None:
                del model
                model = None
            _free_cuda()
            os.environ["TORCHDYNAMO_DISABLE"] = "1"
            model = voxcpm_cls(**init_kw, optimize=False)
            optimize_used = False
    else:
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        model = voxcpm_cls(**init_kw, optimize=False)
        optimize_used = False

    load_secs = time.perf_counter() - t_load
    return model, optimize_used, optimize_fallback_error, load_secs


def synthesize_voxcpm(
    cond: ConditionSpec,
    sentences: list[dict],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Synthesize all eval clips with VoxCPM (`ghananlpcommunity/ghana-tts-72k` or LoRA/SFT)."""
    _patch_torchaudio_soundfile()

    from voxcpm import VoxCPM

    params = dict(cond.params)
    lang_tag = str(params.get("lang_tag", VOXCPM_LANG_TAG))
    use_lang_tag = bool(params.get("use_lang_tag", True))
    cfg_value = float(params.get("cfg_value", VOXCPM_CFG))
    steps = int(params.get("inference_timesteps", VOXCPM_STEPS))
    normalize = bool(params.get("normalize", False))
    optimize_requested = bool(params.get("optimize", False))
    lora_weights_path = params.get("lora_weights_path")
    lora_config_param = params.get("lora_config")

    if cond.ref_name != "none":
        if not cond.ref_wav or not Path(cond.ref_wav).exists():
            raise FileNotFoundError(
                f"VoxCPM prompt WAV missing for {cond.name} (ref={cond.ref_name}): {cond.ref_wav!r}"
            )
        if not cond.ref_text:
            raise ValueError(f"VoxCPM prompt transcript required for {cond.name} (ref={cond.ref_name})")

    model_dir = _resolve_voxcpm_model_dir(cond.model_id)
    lora_cfg_obj, lora_cfg_raw = _load_voxcpm_lora_config(
        lora_weights_path=lora_weights_path,
        lora_config=lora_config_param,
        model_dir=model_dir,
    )

    def _opt_warmup(m: Any) -> None:
        if not sentences:
            return
        m_sr = int(getattr(getattr(m, "tts_model", m), "sample_rate", 16000) or 16000)
        fn = _make_voxcpm_synth_one(
            m,
            m_sr,
            ref_name=cond.ref_name,
            ref_wav=cond.ref_wav,
            ref_text=cond.ref_text,
            lang_tag=lang_tag,
            use_lang_tag=use_lang_tag,
            cfg_value=cfg_value,
            steps=steps,
            normalize=normalize,
            accepts_seed=_voxcpm_accepts_seed(m),
        )
        wav, _ = fn(sentences[0], -1, seed)
        if len(np.asarray(wav).reshape(-1)) == 0:
            raise RuntimeError("VoxCPM optimize=True warmup returned empty waveform")

    model, optimize_used, optimize_fallback_error, load_secs = _instantiate_voxcpm_with_fallback(
        VoxCPM,
        model_dir,
        device=device,
        optimize=optimize_requested,
        lora_config=lora_cfg_obj,
        lora_weights_path=str(lora_weights_path) if lora_weights_path else None,
        warmup_fn=_opt_warmup if optimize_requested else None,
    )
    sr = int(getattr(getattr(model, "tts_model", model), "sample_rate", 16000) or 16000)
    accepts_seed = _voxcpm_accepts_seed(model)
    print(
        f"[voxcpm] loaded {cond.model_id} on {device} in {load_secs:.1f}s | "
        f"sr={sr} lang_tag={lang_tag!r} use_lang_tag={use_lang_tag} cfg={cfg_value} steps={steps} "
        f"prompt={cond.ref_name} optimize={optimize_used} (req={optimize_requested}) "
        f"lora={lora_weights_path or 'none'} accepts_seed={accepts_seed}",
        flush=True,
    )

    synth_one = _make_voxcpm_synth_one(
        model,
        sr,
        ref_name=cond.ref_name,
        ref_wav=cond.ref_wav,
        ref_text=cond.ref_text,
        lang_tag=lang_tag,
        use_lang_tag=use_lang_tag,
        cfg_value=cfg_value,
        steps=steps,
        normalize=normalize,
        accepts_seed=accepts_seed,
    )

    try:
        return run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "voxcpm",
                "model_id": cond.model_id,
                "lang_tag": lang_tag,
                "use_lang_tag": use_lang_tag,
                "cfg_value": cfg_value,
                "inference_timesteps": steps,
                "ref_name": cond.ref_name,
                "ref_wav": cond.ref_wav,
                "lora_weights_path": str(lora_weights_path) if lora_weights_path else None,
                "lora_config": lora_cfg_raw,
                "optimize": optimize_used,
                "optimize_requested": optimize_requested,
                "optimize_used": optimize_used,
                "optimize_fallback_error": optimize_fallback_error,
            },
        )
    finally:
        del model
        _free_cuda()


def synthesize_voxcpm_batch(
    batch_spec: dict[str, Any],
    *,
    voxcpm_cls: Any = None,
) -> dict[str, Any]:
    """Load base VoxCPM once, hot-swap LoRA checkpoints via `model.load_lora()`
    (asserting `len(skipped) == 0 and len(loaded) > 0`), synthesize across all requested
    `(ckpt, ref)` runs, and write per-run outputs + `batch_results.json`."""
    _patch_torchaudio_soundfile()
    if voxcpm_cls is None:
        from voxcpm import VoxCPM as _VoxCPM

        voxcpm_cls = _VoxCPM

    runs = list(batch_spec.get("runs") or [])
    if not runs:
        raise ValueError("batch_spec['runs'] is empty")

    sentences_path = Path(batch_spec["sentences_path"])
    sentences = load_sentences(sentences_path)
    base_model_id = str(batch_spec.get("base_model_id") or VOXCPM_MODEL_ID)
    device = str(batch_spec.get("device") or "cuda")
    cu_per_hour = float(batch_spec.get("cu_per_hour", DEFAULT_CU_PER_HOUR))
    seed = int(batch_spec.get("seed", 0))
    optimize_requested = bool(batch_spec.get("optimize", False))
    default_lang_tag = str(batch_spec.get("lang_tag", VOXCPM_LANG_TAG))
    default_use_lang_tag = bool(batch_spec.get("use_lang_tag", True))
    default_cfg = float(batch_spec.get("cfg_value", VOXCPM_CFG))
    default_steps = int(batch_spec.get("inference_timesteps", VOXCPM_STEPS))
    default_normalize = bool(batch_spec.get("normalize", False))

    # Validate ref files upfront before loading weights
    for run in runs:
        ref_name = str(run.get("ref_name", "none"))
        ref_wav = run.get("ref_wav")
        ref_text = run.get("ref_text")
        if ref_name != "none":
            if not ref_wav or not Path(ref_wav).exists():
                raise FileNotFoundError(f"Batch run {run.get('run_id')} missing ref_wav: {ref_wav!r}")
            if not ref_text or not str(ref_text).strip():
                raise ValueError(f"Batch run {run.get('run_id')} missing ref_text for ref={ref_name!r}")

    # Split runs into LoRA-compatible runs (sharing base_model_id) vs distinct full-SFT model dirs
    lora_group: list[dict[str, Any]] = []
    full_groups: dict[str, list[dict[str, Any]]] = {}
    has_any_lora = any(r.get("lora_weights_path") for r in runs)
    for run in runs:
        run_model_id = str(run.get("model_id") or base_model_id)
        if run.get("lora_weights_path") or (has_any_lora and run_model_id == base_model_id):
            lora_group.append(run)
        else:
            full_groups.setdefault(run_model_id, []).append(run)

    run_metas_by_id: dict[str, dict[str, Any]] = {}
    ordered_metas: list[dict[str, Any]] = []
    n_model_loads = 0
    n_lora_swaps = 0
    last_opt_used = False
    last_opt_err = ""

    def _run_group(group_runs: list[dict[str, Any]], group_model_id: str, is_lora_group: bool) -> None:
        nonlocal n_model_loads, n_lora_swaps, last_opt_used, last_opt_err
        model_dir = _resolve_voxcpm_model_dir(group_model_id)
        first_lora_run = next((r for r in group_runs if r.get("lora_weights_path")), None) if is_lora_group else None
        first_lora_path = str(first_lora_run["lora_weights_path"]) if first_lora_run else None
        first_lora_cfg_param = first_lora_run.get("lora_config") if first_lora_run else None
        lora_cfg_obj, lora_cfg_raw = (
            _load_voxcpm_lora_config(first_lora_path, first_lora_cfg_param, model_dir=model_dir)
            if is_lora_group
            else (None, None)
        )

        # Warmup on first run's ref/sentence when optimize=True
        first_r = group_runs[0]
        first_params = dict(first_r.get("params") or {})

        def _opt_warmup(m: Any) -> None:
            if not sentences:
                return
            m_sr = int(getattr(getattr(m, "tts_model", m), "sample_rate", 16000) or 16000)
            fn = _make_voxcpm_synth_one(
                m,
                m_sr,
                ref_name=str(first_r.get("ref_name", "none")),
                ref_wav=first_r.get("ref_wav"),
                ref_text=first_r.get("ref_text"),
                lang_tag=str(first_params.get("lang_tag", default_lang_tag)),
                use_lang_tag=bool(first_params.get("use_lang_tag", default_use_lang_tag)),
                cfg_value=float(first_params.get("cfg_value", default_cfg)),
                steps=int(first_params.get("inference_timesteps", default_steps)),
                normalize=bool(first_params.get("normalize", default_normalize)),
                accepts_seed=_voxcpm_accepts_seed(m),
            )
            wav, _ = fn(sentences[0], -1, seed)
            if len(np.asarray(wav).reshape(-1)) == 0:
                raise RuntimeError("VoxCPM batch optimize=True warmup returned empty waveform")

        init_lora_weights = None if lora_cfg_obj is not None else first_lora_path
        model, opt_used, opt_err, load_secs = _instantiate_voxcpm_with_fallback(
            voxcpm_cls,
            model_dir,
            device=device,
            optimize=optimize_requested,
            lora_config=lora_cfg_obj,
            lora_weights_path=init_lora_weights,
            warmup_fn=_opt_warmup if optimize_requested else None,
        )
        n_model_loads += 1
        last_opt_used = opt_used
        last_opt_err = opt_err
        sr = int(getattr(getattr(model, "tts_model", model), "sample_rate", 16000) or 16000)
        accepts_seed = _voxcpm_accepts_seed(model)
        # Always verify every LoRA checkpoint through model.load_lora() (asserting skipped==0, loaded>0)
        current_lora_path: str | None = None

        try:
            for idx, run in enumerate(group_runs):
                run_id = str(run["run_id"])
                out_wav_dir = Path(run["out_wav_dir"])
                r_params = dict(run.get("params") or {})
                lang_tag = str(r_params.get("lang_tag", default_lang_tag))
                use_lang_tag = bool(r_params.get("use_lang_tag", default_use_lang_tag))
                cfg_value = float(r_params.get("cfg_value", default_cfg))
                steps = int(r_params.get("inference_timesteps", default_steps))
                normalize = bool(r_params.get("normalize", default_normalize))
                ref_name = str(run.get("ref_name", "none"))
                ref_wav = run.get("ref_wav")
                ref_text = run.get("ref_text")

                target_lora = str(run["lora_weights_path"]) if run.get("lora_weights_path") else None
                swapped = False
                lora_loaded_count: int | None = None
                if is_lora_group:
                    if target_lora is None:
                        if hasattr(model, "set_lora_enabled"):
                            model.set_lora_enabled(False)
                        current_lora_path = None
                    else:
                        if target_lora != current_lora_path:
                            loaded_keys, skipped_keys = model.load_lora(target_lora)
                            if len(skipped_keys) != 0 or len(loaded_keys) <= 0:
                                raise RuntimeError(
                                    f"model.load_lora({target_lora!r}) contract violation: "
                                    f"loaded={len(loaded_keys)}, skipped={len(skipped_keys)} "
                                    f"({list(skipped_keys)[:5]})"
                                )
                            current_lora_path = target_lora
                            swapped = True
                            n_lora_swaps += 1
                            lora_loaded_count = len(loaded_keys)
                        if hasattr(model, "set_lora_enabled"):
                            model.set_lora_enabled(True)

                synth_one = _make_voxcpm_synth_one(
                    model,
                    sr,
                    ref_name=ref_name,
                    ref_wav=ref_wav,
                    ref_text=ref_text,
                    lang_tag=lang_tag,
                    use_lang_tag=use_lang_tag,
                    cfg_value=cfg_value,
                    steps=steps,
                    normalize=normalize,
                    accepts_seed=accepts_seed,
                )
                meta = run_timed_synthesis(
                    sentences=sentences,
                    synth_one_fn=synth_one,
                    out_wav_dir=out_wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                    model_load_secs=load_secs if idx == 0 else 0.0,
                    extra_meta={
                        "run_id": run_id,
                        "ckpt_tag": run.get("ckpt_tag"),
                        "backend": "voxcpm",
                        "model_id": group_model_id,
                        "lang_tag": lang_tag,
                        "use_lang_tag": use_lang_tag,
                        "cfg_value": cfg_value,
                        "inference_timesteps": steps,
                        "ref_name": ref_name,
                        "ref_wav": ref_wav,
                        "lora_weights_path": target_lora,
                        "lora_config": lora_cfg_raw if target_lora else None,
                        "lora_hot_swapped": swapped,
                        "lora_loaded_keys": lora_loaded_count,
                        "optimize": opt_used,
                        "optimize_requested": optimize_requested,
                        "optimize_used": opt_used,
                        "optimize_fallback_error": opt_err,
                    },
                )
                run_metas_by_id[run_id] = meta
                ordered_metas.append(meta)
        finally:
            del model
            _free_cuda()

    if lora_group:
        _run_group(lora_group, base_model_id, is_lora_group=True)
    for m_id, grp in full_groups.items():
        _run_group(grp, m_id, is_lora_group=False)

    batch_out = {
        "base_model_id": base_model_id,
        "sentences_path": str(sentences_path),
        "device": device,
        "seed": seed,
        "optimize_requested": optimize_requested,
        "optimize_used": last_opt_used,
        "optimize_fallback_error": last_opt_err,
        "n_runs": len(ordered_metas),
        "n_model_loads": n_model_loads,
        "n_lora_swaps": n_lora_swaps,
        "runs": run_metas_by_id,
        "results": ordered_metas,
    }
    out_results_json = batch_spec.get("out_results_json")
    if out_results_json:
        write_json_atomic(Path(out_results_json), batch_out)
    return batch_out


def synthesize_f5(
    cond: ConditionSpec,
    sentences: list[dict],
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Synthesize all eval clips with an existing F5-TTS checkpoint (e.g. Round 1)."""
    _patch_torchaudio_soundfile()
    import phase0_checks as p0

    if not cond.model_id or not Path(cond.model_id).exists():
        raise FileNotFoundError(f"F5 checkpoint missing: {cond.model_id!r}")
    if not cond.vocab_path or not Path(cond.vocab_path).exists():
        raise FileNotFoundError(f"F5 vocab.txt missing: {cond.vocab_path!r}")
    if not cond.ref_wav or not Path(cond.ref_wav).exists():
        raise FileNotFoundError(f"F5 reference WAV missing: {cond.ref_wav!r}")
    if not cond.ref_text:
        raise ValueError(f"F5 reference transcript required for {cond.name}")

    params = dict(cond.params)
    speed = float(params.get("speed", 1.0))
    nfe = int(params.get("nfe", 32))
    use_ema = bool(params.get("use_ema", True))

    t_load = time.perf_counter()
    f5 = p0.F5Batch(str(cond.model_id), str(cond.vocab_path), device, use_ema=use_ema)
    ref_wav, ref_rms = p0.load_ref_audio(str(cond.ref_wav))
    p0.check_ref_audio(ref_wav, ref_rms, str(cond.ref_wav))
    load_secs = time.perf_counter() - t_load
    print(
        f"[f5] loaded {cond.model_id} on {device} in {load_secs:.1f}s | "
        f"ref={Path(cond.ref_wav).name} ({len(ref_wav) / p0.F5_SR:.1f}s) speed={speed} nfe={nfe}",
        flush=True,
    )

    def _synth_one(sent: dict, _idx: int, base_seed: int) -> tuple[np.ndarray, int]:
        waves, _ = f5.synth(ref_wav, ref_rms, cond.ref_text, [sent["text"]], nfe=nfe, speed=speed, seed=base_seed)
        return np.asarray(waves[0], dtype=np.float32).reshape(-1), int(p0.F5_SR)

    try:
        return run_timed_synthesis(
            sentences=sentences,
            synth_one_fn=_synth_one,
            out_wav_dir=out_wav_dir,
            device=device,
            cu_per_hour=cu_per_hour,
            seed=seed,
            model_load_secs=load_secs,
            extra_meta={
                "backend": "f5",
                "ckpt": cond.model_id,
                "vocab": cond.vocab_path,
                "ref_name": cond.ref_name,
                "ref_wav": cond.ref_wav,
                "speed": speed,
                "nfe": nfe,
                "use_ema": use_ema,
            },
        )
    finally:
        del f5
        p0.free_memory()


BUILTIN_SYNTHESIZERS: dict[str, Callable[..., dict[str, Any]]] = {
    "omnivoice": synthesize_omnivoice,
    "voxcpm": synthesize_voxcpm,
    "f5": synthesize_f5,
}


def run_synth_subprocess(
    python_exe: str,
    cond: ConditionSpec,
    sentences_path: Path,
    out_wav_dir: Path,
    *,
    device: str,
    cu_per_hour: float,
    seed: int,
) -> dict[str, Any]:
    """Run one condition's synthesis in an isolated Python process (venv)."""
    cond_dir = Path(out_wav_dir).parent
    cond_dir.mkdir(parents=True, exist_ok=True)
    spec_path = write_json_atomic(cond_dir / "condition_spec.json", cond.to_dict())
    meta_path = cond_dir / "synth_meta.json"
    if meta_path.exists():
        meta_path.unlink()

    cmd = [
        str(python_exe),
        str(Path(__file__).resolve()),
        "synth-worker",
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
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-8000:]
        raise RuntimeError(
            f"synth-worker failed for {cond.name} (backend={cond.backend}, exit={proc.returncode}):\n{err_tail}"
        )
    meta = read_json_safe(meta_path)
    if meta is None:
        raise RuntimeError(f"synth-worker exited 0 for {cond.name} but did not write {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# Stage 3 tone gate + sidebar diagnostics
# ---------------------------------------------------------------------------
def compute_tone_sidebar(
    per_clip_df: Any,
    baseline_csv: Path,
    *,
    expected_n: int = 30,
    min_tone_bacc: float = 0.60,
    max_p_value: float = 0.05,
    set_name: str = "",
    min_gold_l: int = 3,
) -> dict[str, Any]:
    """Compute sidebar tone diagnostics on top of `stage3_eval_gate.py`:
      - median `tone_bacc`
      - trimmed mean/median/SD excluding low-support clips with `gold_L < 3` (e.g. k=153)
      - paired Wilcoxon against both `f5v2_ref_bible` (0.5182) and `f5v2_ref_waxal_s4` (0.4987)
    """
    import pandas as pd

    G = _import_eval_gate()
    valid = per_clip_df[per_clip_df["tone_bacc"].notna() & np.isfinite(per_clip_df["tone_bacc"])].copy()
    cand_scores = {int(r["k"]): float(r["tone_bacc"]) for _, r in valid.iterrows()}
    median_bacc = float(np.median(list(cand_scores.values()))) if cand_scores else float("nan")

    base_bible = G.load_baseline_scores(baseline_csv, "f5v2_ref_bible")
    base_s4 = G.load_baseline_scores(baseline_csv, "f5v2_ref_waxal_s4")

    err_col = per_clip_df["error"] if "error" in per_clip_df.columns else pd.Series(dtype=object)
    n_err = int((err_col.astype(object).fillna("").astype(str) != "").sum())
    n_missing = max(0, int(expected_n) - len(cand_scores))

    vs_bible = G.evaluate_gate(
        cand_scores=cand_scores,
        baseline_scores=base_bible,
        expected_n=expected_n,
        min_tone_bacc=min_tone_bacc,
        max_p_value=max_p_value,
        n_missing=n_missing,
        n_error=max(0, n_err - n_missing),
        baseline_set="f5v2_ref_bible",
        set_name=set_name,
    )
    vs_s4 = G.evaluate_gate(
        cand_scores=cand_scores,
        baseline_scores=base_s4,
        expected_n=expected_n,
        min_tone_bacc=min_tone_bacc,
        max_p_value=max_p_value,
        n_missing=n_missing,
        n_error=max(0, n_err - n_missing),
        baseline_set="f5v2_ref_waxal_s4",
        set_name=set_name,
    )

    if "gold_L" in per_clip_df.columns:
        low_mask = per_clip_df["gold_L"].notna() & (per_clip_df["gold_L"] < min_gold_l)
        excluded_ks = sorted(int(k) for k in per_clip_df.loc[low_mask, "k"].tolist())
        trimmed_df = valid[~valid["k"].isin(excluded_ks)]
    else:
        excluded_ks = []
        trimmed_df = valid

    trim_scores = {int(r["k"]): float(r["tone_bacc"]) for _, r in trimmed_df.iterrows()}
    trim_vals = np.array(list(trim_scores.values()), dtype=float)
    trim_expected = max(0, int(expected_n) - len(excluded_ks))
    trim_vs_bible = G.evaluate_gate(
        cand_scores=trim_scores,
        baseline_scores={k: v for k, v in base_bible.items() if k not in excluded_ks},
        expected_n=trim_expected,
        min_tone_bacc=min_tone_bacc,
        max_p_value=max_p_value,
        baseline_set="f5v2_ref_bible",
        set_name=f"{set_name}__trimmed_goldL_ge_{min_gold_l}",
    )
    trim_vs_s4 = G.evaluate_gate(
        cand_scores=trim_scores,
        baseline_scores={k: v for k, v in base_s4.items() if k not in excluded_ks},
        expected_n=trim_expected,
        min_tone_bacc=min_tone_bacc,
        max_p_value=max_p_value,
        baseline_set="f5v2_ref_waxal_s4",
        set_name=f"{set_name}__trimmed_goldL_ge_{min_gold_l}",
    )

    return {
        "tone_bacc_median": median_bacc,
        "trimmed_gold_L_ge_3": {
            "min_gold_L": int(min_gold_l),
            "n": int(len(trim_vals)),
            "excluded_ks": excluded_ks,
            "tone_bacc_mean": float(np.mean(trim_vals)) if len(trim_vals) else float("nan"),
            "tone_bacc_median": float(np.median(trim_vals)) if len(trim_vals) else float("nan"),
            "tone_bacc_sd": float(np.std(trim_vals, ddof=1)) if len(trim_vals) > 1 else (0.0 if len(trim_vals) == 1 else float("nan")),
            "vs_f5v2_ref_bible": trim_vs_bible["paired"],
            "vs_f5v2_ref_waxal_s4": trim_vs_s4["paired"],
        },
        "vs_f5v2_ref_bible": vs_bible,
        "vs_f5v2_ref_waxal_s4": vs_s4,
    }


def evaluate_condition_tone(
    *,
    cond_name: str,
    sentences_path: Path,
    cand_wav_dir: Path,
    cond_out_dir: Path,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    workers: int = 2,
    synth_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run exact `stage3_eval_gate.py` evaluation and attach sidebar diagnostics."""
    import pandas as pd

    G = _import_eval_gate()
    summary = G.run_eval(
        sentences_path=sentences_path,
        cand_dir=cand_wav_dir,
        out_dir=cond_out_dir,
        baseline_csv=baseline_csv,
        baseline_set="f5v2_ref_bible",
        real_parquet=real_parquet,
        real_dir=real_dir,
        set_name=cond_name,
        workers=workers,
        synth_meta=synth_meta,
    )
    per_clip_df = pd.read_csv(cond_out_dir / "per_clip_scores.csv")
    sidebar = compute_tone_sidebar(
        per_clip_df=per_clip_df,
        baseline_csv=baseline_csv,
        expected_n=int(summary["expected_n"]),
        set_name=cond_name,
    )
    summary["candidate"]["tone_bacc_median"] = sidebar["tone_bacc_median"]
    summary["sidebar"] = sidebar
    write_json_atomic(cond_out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Round-trip ASR CER/WER (Qlerqly/griot-nano-1 + compare_asr.normalize)
# ---------------------------------------------------------------------------
def _edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    """Exact Levenshtein distance (fallback when `jiwer` is not installed)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer_wer(refs_n: list[str], hyps_n: list[str]) -> tuple[float, float]:
    """Corpus CER (%) and WER (%) over already-normalized ref/hyp strings."""
    pairs = [(r, h) for r, h in zip(refs_n, hyps_n) if r]
    if not pairs:
        return float("nan"), float("nan")
    rs = [r for r, _ in pairs]
    hs = [h for _, h in pairs]
    try:
        import jiwer

        return float(100.0 * jiwer.cer(rs, hs)), float(100.0 * jiwer.wer(rs, hs))
    except ImportError:
        char_edits = sum(_edit_distance(r, h) for r, h in pairs)
        char_total = sum(len(r) for r in rs)
        word_edits = sum(_edit_distance(r.split(), h.split()) for r, h in pairs)
        word_total = sum(len(r.split()) for r in rs)
        cer = 100.0 * char_edits / char_total if char_total else float("nan")
        wer = 100.0 * word_edits / word_total if word_total else float("nan")
        return float(cer), float(wer)


def _read_wav_16k(path: Path) -> tuple[np.ndarray, float]:
    from math import gcd
    from scipy.signal import resample_poly

    ASR = _import_compare_asr()
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != ASR.SR:
        g = gcd(int(sr), ASR.SR)
        wav = resample_poly(wav, ASR.SR // g, int(sr) // g).astype(np.float32)
    wav = np.asarray(wav, dtype=np.float32)
    return wav, len(wav) / float(ASR.SR)


def score_asr_griot(
    *,
    sentences: list[dict],
    cand_wav_dir: Path,
    cond_out_dir: Path,
    device: str = "cpu",
    griot_dir: str | None = None,
    transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
) -> dict[str, Any]:
    """Run round-trip ASR on the 30 synthesized clips using `Qlerqly/griot-nano-1`
    + `compare_asr.normalize` (matching F5 v2 intelligibility evaluation).
    """
    import pandas as pd

    ASR = _import_compare_asr()
    G = _import_eval_gate()
    model = None
    model_name = "griot-nano-1"
    if transcribe_fn is None:
        model = ASR.Griot(griot_dir, device)
        model_name = model.name

        def _transcribe(wav_16k: np.ndarray, _sent: dict) -> str:
            return model.transcribe(wav_16k, "aka")

        transcribe_fn = _transcribe

    try:
        # Warmup on first existing WAV (excluded from ASR timing).
        for sent in sentences:
            p = G.find_wav_for_sentence(cand_wav_dir, sent)
            if p is not None:
                w0, _ = _read_wav_16k(p)
                transcribe_fn(w0, sent)
                _cuda_sync_if_needed(device)
                break

        rows = []
        t_total = time.perf_counter()
        for sent in sentences:
            k = int(sent["k"])
            sid = str(sent["id"])
            ref = str(sent["text"])
            ref_n = ASR.normalize(ref)
            wpath = G.find_wav_for_sentence(cand_wav_dir, sent)
            if wpath is None:
                rows.append(
                    {
                        "k": k,
                        "id": sid,
                        "ref": ref,
                        "ref_n": ref_n,
                        "hyp": "",
                        "hyp_n": "",
                        "cer_pct": float("nan"),
                        "wer_pct": float("nan"),
                        "audio_secs": float("nan"),
                        "asr_secs": float("nan"),
                        "error": "missing_wav",
                    }
                )
                continue
            wav_16k, dur = _read_wav_16k(wpath)
            _cuda_sync_if_needed(device)
            t0 = time.perf_counter()
            try:
                hyp = str(transcribe_fn(wav_16k, sent) or "")
                _cuda_sync_if_needed(device)
                err = ""
            except Exception as exc:  # noqa: BLE001
                hyp = ""
                err = repr(exc)[:300]
            asr_secs = time.perf_counter() - t0
            hyp_n = ASR.normalize(hyp)
            clip_cer, clip_wer = compute_cer_wer([ref_n], [hyp_n]) if not err else (float("nan"), float("nan"))
            rows.append(
                {
                    "k": k,
                    "id": sid,
                    "ref": ref,
                    "ref_n": ref_n,
                    "hyp": hyp,
                    "hyp_n": hyp_n,
                    "cer_pct": clip_cer,
                    "wer_pct": clip_wer,
                    "audio_secs": round(dur, 4),
                    "asr_secs": round(asr_secs, 4),
                    "error": err,
                }
            )
        wall_secs = time.perf_counter() - t_total
    finally:
        if model is not None:
            del model
            _free_cuda()

    df = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    ok_df = df[(df["error"] == "") & (df["ref_n"] != "")]
    cer_pct, wer_pct = compute_cer_wer(list(ok_df["ref_n"]), list(ok_df["hyp_n"]))
    summary = {
        "asr_model": model_name,
        "device": device,
        "n_clips": int(len(df)),
        "n_scored": int(len(ok_df)),
        "n_errors": int((df["error"] != "").sum()),
        "cer_pct": round(cer_pct, 2) if math.isfinite(cer_pct) else None,
        "wer_pct": round(wer_pct, 2) if math.isfinite(wer_pct) else None,
        "median_clip_cer_pct": round(float(ok_df["cer_pct"].median()), 2) if len(ok_df) else None,
        "median_clip_wer_pct": round(float(ok_df["wer_pct"].median()), 2) if len(ok_df) else None,
        "asr_wall_secs": round(wall_secs, 2),
    }
    write_csv_atomic(cond_out_dir / "asr_griot_per_clip.csv", df)
    write_json_atomic(cond_out_dir / "asr_griot_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Ear-test bundle export
# ---------------------------------------------------------------------------
def export_ear_test_wavs(
    cond_name: str,
    cand_wav_dir: Path,
    ear_test_dirs: list[Path],
    ear_test_ks: tuple[int, ...] = EAR_TEST_KS,
) -> dict[str, Any]:
    """Copy clips `k=137, 153, 172, 211` to `<dir>/<k>_<condition>.wav` atomically."""
    exported: list[str] = []
    missing: list[int] = []
    cand_wav_dir = Path(cand_wav_dir)
    for k in ear_test_ks:
        src = cand_wav_dir / f"{int(k):03d}.wav"
        if not src.exists():
            missing.append(int(k))
            continue
        fname = f"{int(k)}_{cond_name}.wav"
        for dst_dir in ear_test_dirs:
            dst = copy_file_atomic(src, Path(dst_dir) / fname)
            if dst_dir == ear_test_dirs[0]:
                exported.append(str(dst))
    return {"ks": list(ear_test_ks), "exported": exported, "missing": missing}


# ---------------------------------------------------------------------------
# Resume check & combined ranking summary
# ---------------------------------------------------------------------------
def _condition_is_complete(cond_dir: Path, expected_n: int) -> dict[str, Any] | None:
    res = read_json_safe(cond_dir / "condition_result.json")
    if not res or res.get("status") != "ok":
        return None
    if not (cond_dir / "summary.json").exists():
        return None
    wav_dir = cond_dir / "wavs"
    if not wav_dir.is_dir() or len(list(wav_dir.glob("*.wav"))) < expected_n:
        return None
    return res


def build_bakeoff_summary(
    condition_results: list[dict[str, Any]],
    *,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
    session_wall_secs: float = 0.0,
    cu_spent_before: float = 0.0,
) -> dict[str, Any]:
    """Rank all bake-off conditions by `tone_bacc_mean` descending (errors last)."""

    def _sort_key(r: dict[str, Any]):
        ok = r.get("status") == "ok"
        tb = r.get("tone_bacc_mean")
        tb_val = float(tb) if (ok and tb is not None and math.isfinite(float(tb))) else -1.0
        return (0 if ok else 1, -tb_val, str(r.get("condition", "")))

    ordered = sorted(condition_results, key=_sort_key)
    ranked = []
    for rank_idx, r in enumerate(ordered, 1):
        entry = dict(r)
        entry["rank"] = rank_idx if r.get("status") == "ok" else None
        ranked.append(entry)

    ok_entries = [r for r in ranked if r.get("status") == "ok"]
    passed_entries = [r for r in ok_entries if r.get("gate_verdict") == "PASS"]
    top = ok_entries[0] if ok_entries else None
    total_synth_cu = round(
        sum(float(r.get("est_cu") or 0.0) for r in ranked),
        4,
    )
    session_cu = _est_cu(session_wall_secs, cu_per_hour)

    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_spec": {
            "baseline_set": "f5v2_ref_bible",
            "baseline_mean": 0.5182,
            "min_tone_bacc": 0.60,
            "max_wilcoxon_p": 0.05,
            "ear_test_ks": list(EAR_TEST_KS),
        },
        "counts": {
            "total": len(ranked),
            "ok": len(ok_entries),
            "passed_gate": len(passed_entries),
            "errored": sum(1 for r in ranked if r.get("status") == "error"),
            "skipped": sum(1 for r in ranked if str(r.get("status", "")).startswith("skipped")),
        },
        "top_condition": top["condition"] if top else None,
        "any_gate_pass": bool(passed_entries),
        "compute": {
            "cu_per_hour": float(cu_per_hour),
            "cu_cap": float(cu_cap),
            "cu_spent_before": round(float(cu_spent_before), 4),
            "session_wall_secs": round(float(session_wall_secs), 2),
            "session_est_cu": session_cu,
            "sum_condition_est_cu": total_synth_cu,
            "cumulative_est_cu": round(float(cu_spent_before) + session_cu, 4),
        },
        "reference_baselines": list(REFERENCE_BASELINES),
        "conditions": ranked,
    }


def _fmt_num(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return f"{fv:{fmt}}{suffix}"


def format_bakeoff_markdown(summary: dict[str, Any]) -> str:
    """Render `bakeoff_summary.md` ranking table, reference rows, and ear-test guide."""
    lines = [
        "# Stage 3 Round 2 — Zero-Shot Twi TTS Backbone Bake-Off",
        "",
        f"Generated: `{summary['generated_utc']}` | "
        f"Completed: `{summary['counts']['ok']}/{summary['counts']['total']}` | "
        f"Gate PASS: `{summary['counts']['passed_gate']}` | "
        f"Est. CU (session / cumulative): `{summary['compute']['session_est_cu']:.3f}` / "
        f"`{summary['compute']['cumulative_est_cu']:.3f}` (cap `{summary['compute']['cu_cap']:.1f}`)",
        "",
        "## Ranked Candidate Conditions (30 Locked WAXAL Sentences)",
        "",
        "| Rank | Condition | Backend | Ref | `tone_bacc` (mean ± SD) | Median | Trimmed (`gold_L≥3`) | `p` vs bible (`0.5182`) | `p` vs s4 (`0.4987`) | Gate | Griot CER | Griot WER | RTF | Peak VRAM | Est CU |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]

    for r in summary["conditions"]:
        rank_s = str(r["rank"]) if r.get("rank") is not None else "—"
        if r.get("status") == "ok":
            mean_sd = f"{_fmt_num(r.get('tone_bacc_mean'), '.4f')} ± {_fmt_num(r.get('tone_bacc_sd'), '.3f')}"
            verdict = f"**{r.get('gate_verdict', 'FAIL')}**"
        else:
            mean_sd = f"`{r.get('status', 'error')}`"
            verdict = f"`{r.get('status', 'ERROR').upper()}`"
        lines.append(
            f"| {rank_s} | `{r['condition']}` | {r.get('backend', '—')} | {r.get('ref_name', '—')} | "
            f"{mean_sd} | {_fmt_num(r.get('tone_bacc_median'), '.4f')} | "
            f"{_fmt_num(r.get('trimmed_tone_bacc_mean'), '.4f')} | "
            f"{_fmt_num(r.get('wilcoxon_p_vs_bible'), '.4g')} | "
            f"{_fmt_num(r.get('wilcoxon_p_vs_waxal_s4'), '.4g')} | {verdict} | "
            f"{_fmt_num(r.get('cer_pct'), '.2f', '%')} | {_fmt_num(r.get('wer_pct'), '.2f', '%')} | "
            f"{_fmt_num(r.get('rtf'), '.3f')} | {_fmt_num(r.get('peak_vram_gb'), '.2f', ' GB')} | "
            f"{_fmt_num(r.get('est_cu'), '.3f')} |"
        )

    lines.extend(
        [
            "",
            "## Reference Baselines (Same 30 WAXAL Sentences)",
            "",
            "| Reference | `tone_bacc` Mean | Median | Notes |",
            "|---|---:|---:|---|",
        ]
    )
    for b in summary.get("reference_baselines", []):
        lines.append(
            f"| `{b['name']}` | {_fmt_num(b.get('tone_bacc_mean'), '.4f')} | "
            f"{_fmt_num(b.get('tone_bacc_median'), '.4f')} | {b.get('notes', '')} |"
        )

    failed = [r for r in summary["conditions"] if r.get("status") != "ok"]
    if failed:
        lines.extend(["", "## Errors / Skipped Conditions", ""])
        for r in failed:
            lines.append(f"- **`{r['condition']}`** (`{r.get('status')}`): {r.get('error', 'see error.json')}")

    lines.extend(
        [
            "",
            "## Ear-Test Bundle (`k=137, 153, 172, 211`)",
            "",
            "Side-by-side WAVs exported as `ear_test_wavs/<k>_<condition>.wav` for Amos's listening check.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main fail-isolated, resume-safe bake-off runner
# ---------------------------------------------------------------------------
def run_bakeoff(
    *,
    conditions: list[ConditionSpec],
    sentences_path: Path,
    out_dir: Path,
    drive_out_dir: Path | None = None,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    device: str = "cpu",
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_cap: float = DEFAULT_CU_CAP,
    cu_spent_before: float = 0.0,
    seed: int = 0,
    eval_workers: int = 2,
    force_rerun: bool = False,
    backend_pythons: dict[str, str] | None = None,
    synthesizers: dict[str, Callable[..., dict[str, Any]]] | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
    griot_dir: str | None = None,
    skip_asr: bool = False,
) -> dict[str, Any]:
    """Run all bake-off conditions with fail-isolation, atomic writes, and resume safety."""
    t_session = time.perf_counter()
    sentences = load_sentences(sentences_path)
    expected_n = len(sentences)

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

    results: list[dict[str, Any]] = []
    backend_pythons = dict(backend_pythons or {})

    for cond in conditions:
        cond_local = out_dir / cond.name
        cond_drive = (drive_out_dir / cond.name) if drive_out_dir is not None else None
        cond_local.mkdir(parents=True, exist_ok=True)

        # Resume check: reuse already-completed Drive or local condition unless force_rerun.
        if not force_rerun:
            existing = None
            src_wavs = None
            if cond_drive is not None:
                existing = _condition_is_complete(cond_drive, expected_n)
                if existing is not None:
                    src_wavs = cond_drive / "wavs"
            if existing is None:
                existing = _condition_is_complete(cond_local, expected_n)
                if existing is not None:
                    src_wavs = cond_local / "wavs"
            if existing is not None:
                print(f"[resume] skipping completed condition: {cond.name}", flush=True)
                if src_wavs is not None:
                    export_ear_test_wavs(cond.name, src_wavs, ear_dirs)
                if cond_drive is not None and src_wavs == cond_local / "wavs":
                    sync_dir_atomic(cond_local, cond_drive)
                results.append(existing)
                continue

        # CU cap guard before launching a new condition.
        elapsed_session = time.perf_counter() - t_session
        cur_cum_cu = float(cu_spent_before) + _est_cu(elapsed_session, cu_per_hour)
        if cu_cap > 0 and cur_cum_cu >= cu_cap:
            msg = f"CU cap reached ({cur_cum_cu:.3f} >= {cu_cap:.2f}); skipping {cond.name}"
            print(f"[budget] {msg}", flush=True)
            rec = {
                "condition": cond.name,
                "backend": cond.backend,
                "ref_name": cond.ref_name,
                "model_id": cond.model_id,
                "status": "skipped_cu_cap",
                "error": msg,
            }
            write_json_atomic(cond_local / "condition_result.json", rec)
            if cond_drive is not None:
                sync_dir_atomic(cond_local, cond_drive)
            results.append(rec)
            continue

        stage = "synth"
        print(f"\n=== [{cond.name}] backend={cond.backend} ref={cond.ref_name} ===", flush=True)
        try:
            wav_dir = cond_local / "wavs"
            if synthesizers is not None and cond.backend in synthesizers:
                synth_meta = synthesizers[cond.backend](
                    cond=cond,
                    sentences=sentences,
                    out_wav_dir=wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                )
            elif cond.backend in backend_pythons and backend_pythons[cond.backend]:
                synth_meta = run_synth_subprocess(
                    python_exe=backend_pythons[cond.backend],
                    cond=cond,
                    sentences_path=sentences_path,
                    out_wav_dir=wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                )
            elif cond.backend in BUILTIN_SYNTHESIZERS:
                synth_meta = BUILTIN_SYNTHESIZERS[cond.backend](
                    cond=cond,
                    sentences=sentences,
                    out_wav_dir=wav_dir,
                    device=device,
                    cu_per_hour=cu_per_hour,
                    seed=seed,
                )
            else:
                raise ValueError(f"Unknown backend: {cond.backend!r}")

            # 2. Exact Stage 3 tone gate + sidebar diagnostics
            stage = "tone_gate"
            tone_summary = evaluate_condition_tone(
                cond_name=cond.name,
                sentences_path=sentences_path,
                cand_wav_dir=wav_dir,
                cond_out_dir=cond_local,
                baseline_csv=baseline_csv,
                real_parquet=real_parquet,
                real_dir=real_dir,
                workers=eval_workers,
                synth_meta=synth_meta,
            )

            # 3. Export ear-test WAVs (137, 153, 172, 211)
            stage = "ear_test_export"
            ear_info = export_ear_test_wavs(cond.name, wav_dir, ear_dirs)

            # 4. Round-trip ASR CER/WER (Griot-nano-1 + compare_asr.normalize)
            stage = "asr_griot"
            asr_summary: dict[str, Any] = {}
            asr_error = ""
            if not skip_asr:
                try:
                    asr_summary = score_asr_griot(
                        sentences=sentences,
                        cand_wav_dir=wav_dir,
                        cond_out_dir=cond_local,
                        device=device,
                        griot_dir=griot_dir,
                        transcribe_fn=asr_transcribe_fn,
                    )
                except Exception as asr_exc:  # noqa: BLE001 - keep tone gate scores if ASR fails
                    asr_error = repr(asr_exc)[:500]
                    write_json_atomic(
                        cond_local / "asr_error.json",
                        {
                            "condition": cond.name,
                            "stage": "asr_griot",
                            "error": asr_error,
                            "traceback": traceback.format_exc(),
                            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                    )
                    print(f"  [asr] WARNING {cond.name}: {asr_error}", flush=True)

            sidebar = tone_summary["sidebar"]
            trimmed = sidebar["trimmed_gold_L_ge_3"]
            rec = {
                "condition": cond.name,
                "backend": cond.backend,
                "ref_name": cond.ref_name,
                "model_id": cond.model_id,
                "status": "ok",
                "n_scored": tone_summary["n_scored"],
                "expected_n": tone_summary["expected_n"],
                "tone_bacc_mean": tone_summary["candidate"]["tone_bacc_mean"],
                "tone_bacc_sd": tone_summary["candidate"]["tone_bacc_sd"],
                "tone_bacc_median": sidebar["tone_bacc_median"],
                "trimmed_tone_bacc_mean": trimmed["tone_bacc_mean"],
                "trimmed_tone_bacc_median": trimmed["tone_bacc_median"],
                "trimmed_excluded_ks": trimmed["excluded_ks"],
                "unit_r_mean": tone_summary["candidate"].get("unit_r_mean"),
                "frame_r_mean": tone_summary["candidate"].get("frame_r_mean"),
                "mean_diff_vs_bible": sidebar["vs_f5v2_ref_bible"]["paired"]["mean_diff"],
                "wilcoxon_p_vs_bible": sidebar["vs_f5v2_ref_bible"]["paired"]["wilcoxon_p"],
                "mean_diff_vs_waxal_s4": sidebar["vs_f5v2_ref_waxal_s4"]["paired"]["mean_diff"],
                "wilcoxon_p_vs_waxal_s4": sidebar["vs_f5v2_ref_waxal_s4"]["paired"]["wilcoxon_p"],
                "gate_passed": tone_summary["gate"]["passed"],
                "gate_verdict": tone_summary["gate"]["verdict"],
                "cer_pct": asr_summary.get("cer_pct"),
                "wer_pct": asr_summary.get("wer_pct"),
                "asr_error": asr_error,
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
            # Clear stale error.json on a clean run
            err_file = cond_local / "error.json"
            if err_file.exists():
                err_file.unlink()
            write_json_atomic(cond_local / "condition_result.json", rec)
            print(
                f"  [done] {cond.name}: tone_bacc={_fmt_num(rec['tone_bacc_mean'])} "
                f"(med={_fmt_num(rec['tone_bacc_median'])}, trim={_fmt_num(rec['trimmed_tone_bacc_mean'])}) | "
                f"p_bible={_fmt_num(rec['wilcoxon_p_vs_bible'], '.4g')} | {rec['gate_verdict']} | "
                f"CER={_fmt_num(rec['cer_pct'], '.2f', '%')} | RTF={_fmt_num(rec['rtf'], '.3f')} | "
                f"VRAM={_fmt_num(rec['peak_vram_gb'], '.2f', ' GB')}",
                flush=True,
            )
            results.append(rec)
        except Exception as exc:  # noqa: BLE001 - fail-isolated per condition
            tb = traceback.format_exc()
            err_payload = {
                "condition": cond.name,
                "backend": cond.backend,
                "ref_name": cond.ref_name,
                "model_id": cond.model_id,
                "stage": stage,
                "error": repr(exc)[:1000],
                "traceback": tb,
                "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_json_atomic(cond_local / "error.json", err_payload)
            rec = {
                "condition": cond.name,
                "backend": cond.backend,
                "ref_name": cond.ref_name,
                "model_id": cond.model_id,
                "status": "error",
                "stage": stage,
                "error": repr(exc)[:500],
                "gate_verdict": "ERROR",
            }
            write_json_atomic(cond_local / "condition_result.json", rec)
            print(f"  [ERROR] {cond.name} failed at stage={stage}: {exc!r} (saved error.json; continuing)", flush=True)
            results.append(rec)

        if cond_drive is not None:
            sync_dir_atomic(cond_local, cond_drive)

    session_wall = time.perf_counter() - t_session
    summary = build_bakeoff_summary(
        results,
        cu_per_hour=cu_per_hour,
        cu_cap=cu_cap,
        session_wall_secs=session_wall,
        cu_spent_before=cu_spent_before,
    )
    md = format_bakeoff_markdown(summary)
    write_json_atomic(out_dir / "bakeoff_summary.json", summary)
    write_text_atomic(out_dir / "bakeoff_summary.md", md)
    if drive_out_dir is not None:
        copy_file_atomic(out_dir / "bakeoff_summary.json", drive_out_dir / "bakeoff_summary.json")
        copy_file_atomic(out_dir / "bakeoff_summary.md", drive_out_dir / "bakeoff_summary.md")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. Isolated synthesis worker
    w = sub.add_parser("synth-worker", help="Synthesize one condition inside a backend-specific Python venv")
    w.add_argument("--spec", required=True, help="Path to condition_spec.json")
    w.add_argument("--sentences", required=True, help="Path to eval_sentences_30.json")
    w.add_argument("--out-wav-dir", required=True, help="Directory to write {k:03d}.wav")
    w.add_argument("--device", default="cuda")
    w.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    w.add_argument("--seed", type=int, default=0)

    # 1b. Batch VoxCPM LoRA hot-swap synthesis worker
    wb = sub.add_parser(
        "synth-worker-batch",
        help="Load base VoxCPM once, hot-swap LoRA checkpoints, and synthesize all (ckpt, ref) runs",
    )
    wb.add_argument("--batch-spec-json", required=True, help="Path to batch_spec.json")
    wb.add_argument("--out-results-json", default=None, help="Optional override output path for batch_results.json")

    # 2. Reference preparation helper
    p = sub.add_parser("prepare-refs", help="Extract fallback WAXAL Twi ref and/or fetch VoxCPM native Asante prompt")
    p.add_argument("--out-dir", required=True, help="Local reference directory")
    p.add_argument("--extract-waxal-s4", action="store_true", help="Extract fallback waxal_s4 from google/WaxalNLP")
    p.add_argument("--waxal-twi-parquet", default=None, help="Optional local twi-test-00000.parquet")
    p.add_argument("--fetch-voxcpm-native", action="store_true", help="Download Space native Asante Twi prompt")

    # 3. Full bake-off coordinator
    r = sub.add_parser("run", help="Run the full Stage 3 Round 2 zero-shot bake-off")
    r.add_argument("--out", required=True, help="Local working output directory")
    r.add_argument("--drive-out", default=None, help="Optional Drive mirror directory (atomic sync per condition)")
    r.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    r.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV))
    r.add_argument("--real-parquet", default=None, help="Local WAXAL aka-test-00000.parquet")
    r.add_argument("--real-dir", default=None, help="Local directory of real {k:03d}.wav files")
    r.add_argument("--waxal-s4-wav", default=None)
    r.add_argument("--waxal-s4-txt", default=None)
    r.add_argument("--bible-wav", default=None)
    r.add_argument("--bible-txt", default=None)
    r.add_argument("--voxcpm-native-wav", default=None)
    r.add_argument("--voxcpm-native-txt", default=None)
    r.add_argument("--f5-r1-ckpt", default=None)
    r.add_argument("--f5-r1-vocab", default=None)
    r.add_argument("--no-voxcpm-native", action="store_true")
    r.add_argument("--no-f5-r1", action="store_true")
    r.add_argument("--conditions", nargs="+", default=None, help="Optional subset of condition names to run")
    r.add_argument("--omnivoice-python", default=None, help="Python executable for OmniVoice venv")
    r.add_argument("--voxcpm-python", default=None, help="Python executable for VoxCPM venv")
    r.add_argument("--f5-python", default=None, help="Python executable for F5-TTS venv")
    r.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    r.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR)
    r.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    r.add_argument("--cu-spent-before", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=2, help="CPU workers for tone scoring")
    r.add_argument("--griot-dir", default=None, help="Optional local Qlerqly/griot-nano-1 snapshot")
    r.add_argument("--skip-asr", action="store_true", help="Skip Griot-nano-1 round-trip ASR")
    r.add_argument("--force-rerun", action="store_true", help="Re-run even already-completed conditions")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "synth-worker":
        cond = ConditionSpec.from_dict(json.loads(Path(args.spec).read_text(encoding="utf-8")))
        sentences = load_sentences(Path(args.sentences))
        fn = BUILTIN_SYNTHESIZERS.get(cond.backend)
        if fn is None:
            raise SystemExit(f"error: unknown backend {cond.backend!r}")
        fn(
            cond=cond,
            sentences=sentences,
            out_wav_dir=Path(args.out_wav_dir),
            device=args.device,
            cu_per_hour=args.cu_per_hour,
            seed=args.seed,
        )
        return 0

    if args.cmd == "synth-worker-batch":
        spec_path = Path(args.batch_spec_json)
        batch_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if args.out_results_json:
            batch_spec["out_results_json"] = str(args.out_results_json)
        elif not batch_spec.get("out_results_json"):
            batch_spec["out_results_json"] = str(spec_path.parent / "batch_results.json")
        synthesize_voxcpm_batch(batch_spec)
        return 0

    if args.cmd == "prepare-refs":
        out_dir = Path(args.out_dir)
        report: dict[str, Any] = {}
        if args.extract_waxal_s4:
            s4_dir = out_dir / "waxal_s4"
            report["waxal_s4"] = extract_waxal_twi_fallback_ref(
                out_wav=s4_dir / "waxal_s4.wav",
                out_txt=s4_dir / "waxal_s4.txt",
                parquet_path=Path(args.waxal_twi_parquet) if args.waxal_twi_parquet else None,
            )
        if args.fetch_voxcpm_native:
            report["voxcpm_native"] = fetch_voxcpm_native_asante_prompt(out_dir / "voxcpm_native")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0

    # cmd == "run"
    device = args.device
    if not device:
        _, has_cuda = _gpu_info()
        device = "cuda" if has_cuda else "cpu"

    conds = build_conditions(
        waxal_s4_wav=Path(args.waxal_s4_wav) if args.waxal_s4_wav else None,
        waxal_s4_txt=Path(args.waxal_s4_txt) if args.waxal_s4_txt else None,
        bible_wav=Path(args.bible_wav) if args.bible_wav else None,
        bible_txt=Path(args.bible_txt) if args.bible_txt else None,
        voxcpm_native_wav=Path(args.voxcpm_native_wav) if args.voxcpm_native_wav else None,
        voxcpm_native_txt=Path(args.voxcpm_native_txt) if args.voxcpm_native_txt else None,
        f5_r1_ckpt=Path(args.f5_r1_ckpt) if args.f5_r1_ckpt else None,
        f5_r1_vocab=Path(args.f5_r1_vocab) if args.f5_r1_vocab else None,
        include_voxcpm_native=not args.no_voxcpm_native,
        include_f5_r1=not args.no_f5_r1,
        only_conditions=args.conditions,
    )
    backend_pythons = {
        k: v
        for k, v in (
            ("omnivoice", args.omnivoice_python),
            ("voxcpm", args.voxcpm_python),
            ("f5", args.f5_python),
        )
        if v
    }

    summary = run_bakeoff(
        conditions=conds,
        sentences_path=Path(args.sentences),
        out_dir=Path(args.out),
        drive_out_dir=Path(args.drive_out) if args.drive_out else None,
        baseline_csv=Path(args.baseline_csv),
        real_parquet=Path(args.real_parquet) if args.real_parquet else None,
        real_dir=Path(args.real_dir) if args.real_dir else None,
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
    )
    print("\n" + format_bakeoff_markdown(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
