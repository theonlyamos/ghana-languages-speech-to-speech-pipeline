#!/usr/bin/env python3
"""Stage 3 Wave 1: OmniVoice-Ghana data-prep, tokenization, and fine-tuning orchestration.

Fine-tunes `ghananlpcommunity/omnivoice-ghana` (`checkpoint-45000`, 612.58M Qwen3-0.6B backbone,
24 kHz / 25 Hz 8-codebook Higgs Audio V2 tokens) on clean 24 kHz studio Asante Twi `waxal_twi`
with either PEFT LoRA (`r=16`, 1,500 steps) or Full SFT (1,000 steps).

Subcommands:
  install-py313-patch  Idempotently write `sitecustomize.py` into an OmniVoice venv patching
                       `torchaudio.load` -> `soundfile.read` (prevents Colab Py3.13 `torchcodec`
                       failures across child processes).
  stage-base           Filtered `snapshot_download` of ONLY `checkpoint-45000/*` ignoring
                       `*optimizer*`, `*random_states*`, `*scheduler*`, `*train_config*`
                       (~2.46 GB vs 22.07 GB); skips if `model.safetensors`, `config.json`,
                       and `tokenizer.json` already exist.
  prepare-data         Prepare/restore Drive-cached 24 kHz `waxal_twi_clean_24000.tar`
                       (excluding `twi_898`, `twi_50`, `--extra-exclude twi_968`), export
                       OmniVoice JSONLs (`language_id="twi-asante"`, native Twi orthography),
                       run `omnivoice.scripts.extract_audio_tokens` via `--omnivoice-python`,
                       emit `data_config.json`, and save/restore path-safe fingerprinted
                       `waxal_twi_higgs_tokens_24k.tar` (rewriting absolute paths on restore).
  probe                Run a 50-step probe (`--mode {lora,full_sft}`), measure steady-state
                       wall time & step rate, write/update `probe_projection.json` with
                       projected wall time & CU for target steps (1500 LoRA / 1000 Full SFT),
                       and check against `cu_cap`.
  train                Launch `accelerate launch -m omnivoice.cli.train` (`--mode {lora,full_sft}`)
                       with `--resume` detection (`checkpoint-<step>` with `optimizer.bin` and
                       `step < steps`), background ~20s checkpoint harvester copying pruned LoRA
                       (~120 MB) or weights-only Full SFT (~2.46 GB) snapshots into
                       `--snapshots-dir/step_<step:07d>`, 30-min atomic Drive sync, and hard
                       cumulative `CU_CAP` watchdog (`cu_ledger.json`) sending `SIGTERM` +
                       final snapshot on cap hit.
  merge-lora           Merge `--lora-adapter` into `--base-model` via `omnivoice-merge-lora`
                       (fallback: in-memory `load_lora_adapter(..., merge=True)` +
                       `save_pretrained` + tokenizer copy) and verify `config.json`,
                       `model.safetensors`, and `tokenizer.json`.

All heavy ML imports (`torch`, `torchaudio`, `transformers`, `accelerate`, `peft`, `omnivoice`,
`huggingface_hub`) are strictly lazy so CPU unit tests and base Python run without them.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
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
import uuid
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import waxal_twi_clean as W  # noqa: E402

# ---------------------------------------------------------------------------
# Verified Stage 3 Wave 1 constants & upstream contracts
# ---------------------------------------------------------------------------
OMNIVOICE_GHANA_REPO = "ghananlpcommunity/omnivoice-ghana"
OMNIVOICE_GHANA_SUBFOLDER = "checkpoint-45000"
OMNIVOICE_UPSTREAM_PIN = "omnivoice[lora] @ git+https://github.com/k2-fsa/OmniVoice.git@e3c7218c3b"
HIGGS_TOKENIZER_PATH = "bosonai/higgs-audio-v2-tokenizer"
DEFAULT_LANGUAGE_ID = "twi-asante"
DEFAULT_EXTRA_EXCLUDED_IDS: tuple[str, ...] = ("twi_968",)
DEFAULT_TARGET_SR = 24000
DEFAULT_AUDIO_FORMAT = "wav"
DEFAULT_CLEAN_TAR_NAME = "waxal_twi_clean_24000.tar"
DEFAULT_TOKEN_TAR_NAME = "waxal_twi_higgs_tokens_24k.tar"
TOKEN_TAR_SCHEMA_VERSION = 1

BASE_MODEL_IGNORE_PATTERNS: tuple[str, ...] = (
    "*optimizer*",
    "*random_states*",
    "*scheduler*",
    "*train_config*",
)
BASE_MODEL_REQUIRED_FILES: tuple[str, ...] = (
    "model.safetensors",
    "config.json",
    "tokenizer.json",
)

LORA_PRUNED_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "train_config.json",
)
LORA_REQUIRED_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
)
FULL_SFT_SKIP_PATTERNS: tuple[str, ...] = (
    "*optimizer*",
    "*scheduler*",
    "*random_states*",
)
FULL_SFT_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
)
MERGED_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
)
TOKENIZER_COPY_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)

BACKUP_SLOTS: tuple[str, str] = ("ckpt_backup_a.tar", "ckpt_backup_b.tar")
LOG_SYNC_FILES: tuple[str, ...] = (
    "train.log",
    "train_config.json",
    "initial_config.json",
    "train_summary.json",
    "probe_projection.json",
)

DEFAULT_CU_CAP = 22.0
DEFAULT_CU_PER_HOUR = 9.6
DEFAULT_BACKUP_INTERVAL_MINUTES = 30.0
DEFAULT_HARVEST_POLL_SECONDS = 20.0
DEFAULT_PROBE_STEPS = 50

COMMON_TRAIN_CONFIG: dict[str, Any] = {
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

MODE_TRAIN_DEFAULTS: dict[str, dict[str, Any]] = {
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

PY313_PATCH_MARKER_START = "# >>> OMNIVOICE_PY313_TORCHAUDIO_SOUNDFILE_PATCH >>>"
PY313_PATCH_MARKER_END = "# <<< OMNIVOICE_PY313_TORCHAUDIO_SOUNDFILE_PATCH <<<"
PY313_SITECUSTOMIZE_BLOCK = f"""{PY313_PATCH_MARKER_START}
def _omnivoice_install_torchaudio_soundfile_patch():
    import os
    import sys
    import types

    def _patch_torchaudio_module(ta_mod):
        if ta_mod is None:
            return

        if not getattr(getattr(ta_mod, "load", None), "_omnivoice_sf_patched", False):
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
                try:
                    data, sr = sf.read(
                        src, start=start, stop=stop, dtype="float32", always_2d=True
                    )
                except Exception:
                    import librosa

                    wav, sr = librosa.load(src, sr=None, mono=False)
                    arr = np.asarray(wav, dtype=np.float32)
                    if arr.ndim == 1:
                        data = arr[:, None]
                    else:
                        data = arr.T
                    data = data[start:stop] if stop is not None else data[start:]
                tensor = torch.from_numpy(data.T.copy() if channels_first else data.copy())
                return tensor, int(sr)

            _sf_torchaudio_load._omnivoice_sf_patched = True
            ta_mod.load = _sf_torchaudio_load

        if not getattr(getattr(ta_mod, "save", None), "_omnivoice_sf_patched", False):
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

            _sf_torchaudio_save._omnivoice_sf_patched = True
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

            _sf_torchaudio_info._omnivoice_sf_patched = True
            ta_mod.info = _sf_torchaudio_info

    # 1. If torchaudio is already imported, patch it immediately.
    existing = sys.modules.get("torchaudio")
    if existing is not None:
        _patch_torchaudio_module(existing)

    # 2. Install a stdlib-only lazy MetaPathFinder so Colab/Ubuntu `--system-site-packages`
    #    `.pth` hooks (which execute BEFORE `/usr/local/lib/python3.X/dist-packages` is on
    #    `sys.path`) patch `torchaudio` the moment it is imported later.
    if any(getattr(f, "_omnivoice_ta_finder", False) for f in sys.meta_path):
        return

    class _OmniVoiceTorchaudioLoader:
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

    class _OmniVoiceTorchaudioFinder:
        _omnivoice_ta_finder = True

        def __init__(self):
            self._in_find = False

        def find_spec(self, fullname, path, target=None):
            if fullname != "torchaudio" or self._in_find:
                return None
            self._in_find = True
            try:
                for finder in list(sys.meta_path):
                    if finder is self or getattr(finder, "_omnivoice_ta_finder", False):
                        continue
                    find_spec = getattr(finder, "find_spec", None)
                    if find_spec is None:
                        continue
                    spec = find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _OmniVoiceTorchaudioLoader(spec.loader)
                        return spec
            finally:
                self._in_find = False
            return None

    sys.meta_path.insert(0, _OmniVoiceTorchaudioFinder())


_omnivoice_install_torchaudio_soundfile_patch()
{PY313_PATCH_MARKER_END}
"""

_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_TRAIN_STEP_RE = re.compile(r"Step\s+(\d+)\s*\|(.+)$")
_METRIC_KV_RE = re.compile(
    r"([A-Za-z0-9_/\-]+)\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
_EVAL_LOSS_RE = re.compile(r"Eval Loss:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
_SAVED_CKPT_RE = re.compile(r"Saved checkpoint to\s+(.+checkpoint-(\d+))")


# ---------------------------------------------------------------------------
# Atomic I/O & path-safe tar helpers
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def write_text_atomic(path: Path | str, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return p


def write_json_atomic(path: Path | str, obj: Any) -> Path:
    text = json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return write_text_atomic(path, text)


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


def replace_atomically(src: Path | str, dst: Path | str) -> Path:
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f"{dst_p.name}.tmp.{os.getpid()}")
    shutil.copyfile(src_p, tmp)
    try:
        os.replace(tmp, dst_p)
    except OSError:
        dst_p.unlink(missing_ok=True)
        os.replace(tmp, dst_p)
    return dst_p


def _validate_tar_member(member: tarfile.TarInfo, out_dir_resolved: Path) -> Path:
    """Reject symlinks, hardlinks, special files, absolute paths, and `..` path traversal."""
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Disallowed tar member type (symlink/link/special): {member.name!r}")
    name = member.name
    if not name or name.startswith("/") or name.startswith("\\"):
        raise ValueError(f"Absolute path in tar archive: {name!r}")
    parts = Path(name.replace("\\", "/")).parts
    if any(part == ".." for part in parts):
        raise ValueError(f"Path traversal in tar archive: {name!r}")
    dest = (out_dir_resolved / Path(*parts)).resolve()
    try:
        dest.relative_to(out_dir_resolved)
    except ValueError as exc:
        raise ValueError(f"Tar member escapes output directory: {name!r}") from exc
    return dest


def _safe_extract_tar(tar_path: Path | str, dst_dir: Path | str) -> list[str]:
    """Validate every member BEFORE extracting; write files atomically."""
    dst_resolved = Path(dst_dir).resolve()
    extracted: list[str] = []
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            _validate_tar_member(m, dst_resolved)
        dst_resolved.mkdir(parents=True, exist_ok=True)
        for m in members:
            dest = _validate_tar_member(m, dst_resolved)
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(m)
                if src_f is None:
                    continue
                tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
                with open(tmp, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                os.replace(tmp, dest)
                extracted.append(m.name.lstrip("./"))
    return extracted


def _gpu_name() -> str:
    try:
        import torch

        return str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------
# 1. Python 3.13 torchaudio.load -> soundfile sitecustomize.py patcher
# ---------------------------------------------------------------------------
def resolve_venv_site_packages(venv_python: Path | str) -> Path:
    """Resolve `site-packages` directory for the given Python executable."""
    py = str(venv_python)
    code = (
        "import site, sysconfig; "
        "p = sysconfig.get_paths().get('purelib') or (site.getsitepackages()[0] if site.getsitepackages() else ''); "
        "print(p)"
    )
    proc = subprocess.run([py, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to resolve site-packages via {py} (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    out = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
    if not out:
        raise RuntimeError(f"Empty site-packages path returned by {py}")
    sp = Path(out).resolve()
    if not sp.is_dir():
        raise FileNotFoundError(f"Resolved site-packages directory does not exist: {sp}")
    return sp


PY313_PATCH_MODULE_NAME = "_omnivoice_py313_torchaudio_patch"
PY313_PATCH_PTH_LINE = f"import {PY313_PATCH_MODULE_NAME}\n"


def install_py313_patch(
    venv_python: Path | str | None = None,
    *,
    site_packages_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Idempotently install/update the `torchaudio.load -> soundfile.read` startup patch.

    Installs BOTH:
      1. `<site-packages>/_omnivoice_py313_torchaudio_patch.py` + `.pth` hook, which
         executes unconditionally during `site.addsitedir()` on Debian/Ubuntu/Colab even
         when `/usr/lib/python3.X/sitecustomize.py` shadows venv `sitecustomize.py`.
      2. The idempotent marked block inside `<site-packages>/sitecustomize.py`.
    """
    if site_packages_dir is not None:
        sp = Path(site_packages_dir).resolve()
        sp.mkdir(parents=True, exist_ok=True)
    elif venv_python is not None:
        sp = resolve_venv_site_packages(venv_python)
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
            re.escape(PY313_PATCH_MARKER_START)
            + r".*?"
            + re.escape(PY313_PATCH_MARKER_END)
            + r"\n?",
            flags=re.DOTALL,
        )
        new_content = pattern.sub(PY313_SITECUSTOMIZE_BLOCK, existing, count=1)
        if new_content != existing:
            write_text_atomic(sc_path, new_content)
            changed = True
    elif existing:
        sep = "\n\n" if not existing.endswith("\n") else ("\n" if not existing.endswith("\n\n") else "")
        new_content = existing + sep + PY313_SITECUSTOMIZE_BLOCK
        write_text_atomic(sc_path, new_content)
        changed = True
    else:
        write_text_atomic(sc_path, PY313_SITECUSTOMIZE_BLOCK)
        changed = True

    existing_mod = mod_path.read_text(encoding="utf-8") if mod_path.is_file() else ""
    if existing_mod != PY313_SITECUSTOMIZE_BLOCK:
        write_text_atomic(mod_path, PY313_SITECUSTOMIZE_BLOCK)
        changed = True

    existing_pth = pth_path.read_text(encoding="utf-8") if pth_path.is_file() else ""
    if existing_pth != PY313_PATCH_PTH_LINE:
        write_text_atomic(pth_path, PY313_PATCH_PTH_LINE)
        changed = True

    if not changed:
        status = "already_installed"
    elif had_any:
        status = "updated"
    else:
        status = "installed"

    return {
        "status": status,
        "venv_python": str(venv_python) if venv_python is not None else None,
        "site_packages": str(sp),
        "sitecustomize_path": str(sc_path),
        "module_path": str(mod_path),
        "pth_path": str(pth_path),
    }


# ---------------------------------------------------------------------------
# 2. Base model staging (filtered snapshot_download of checkpoint-45000 only)
# ---------------------------------------------------------------------------
def is_valid_base_checkpoint(ckpt_dir: Path | str) -> bool:
    d = Path(ckpt_dir)
    if not d.is_dir():
        return False
    return all((d / fname).is_file() and (d / fname).stat().st_size > 0 for fname in BASE_MODEL_REQUIRED_FILES)


def _env_with_venv_bin(python_path: Path | str | None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if python_path:
        bin_dir = str(Path(python_path).resolve().parent)
        cur_path = env.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        if bin_dir not in parts:
            env["PATH"] = os.pathsep.join([bin_dir, *parts]) if parts else bin_dir
    return env


def stage_base_model(
    out_dir: Path | str,
    *,
    repo: str = OMNIVOICE_GHANA_REPO,
    subfolder: str = OMNIVOICE_GHANA_SUBFOLDER,
    force: bool = False,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Download ONLY `<subfolder>/*` from `repo`, ignoring optimizer/scheduler/RNG/train_config.

    Skips download if `<out_dir>/<subfolder>` (or `<out_dir>` directly) already contains
    non-empty `model.safetensors`, `config.json`, and `tokenizer.json`.
    """
    out_root = Path(out_dir).resolve()
    sub = str(subfolder or "").strip().strip("/")
    ckpt_dir = (out_root / sub) if sub else out_root

    if not force:
        existing_dir: Path | None = None
        if is_valid_base_checkpoint(ckpt_dir):
            existing_dir = ckpt_dir
        elif sub and is_valid_base_checkpoint(out_root):
            existing_dir = out_root
        if existing_dir is not None:
            files = {
                f.name: f.stat().st_size
                for f in sorted(existing_dir.iterdir())
                if f.is_file()
            }
            return {
                "repo": str(repo),
                "subfolder": sub,
                "out_dir": str(out_root),
                "checkpoint_dir": str(existing_dir),
                "skipped": True,
                "files": files,
                "total_bytes": sum(files.values()),
            }

    out_root.mkdir(parents=True, exist_ok=True)
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download as _snapshot_download

        snapshot_download_fn = _snapshot_download

    allow = [f"{sub}/*"] if sub else None
    kw: dict[str, Any] = {
        "local_dir": str(out_root),
        "ignore_patterns": list(BASE_MODEL_IGNORE_PATTERNS),
    }
    if allow is not None:
        kw["allow_patterns"] = allow

    snapshot_download_fn(str(repo), **kw)

    if not is_valid_base_checkpoint(ckpt_dir):
        missing = [
            f
            for f in BASE_MODEL_REQUIRED_FILES
            if not ((ckpt_dir / f).is_file() and (ckpt_dir / f).stat().st_size > 0)
        ]
        raise FileNotFoundError(
            f"Staged base checkpoint at {ckpt_dir} is incomplete; missing/empty: {missing}"
        )

    files = {
        f.name: f.stat().st_size
        for f in sorted(ckpt_dir.iterdir())
        if f.is_file()
    }
    return {
        "repo": str(repo),
        "subfolder": sub,
        "out_dir": str(out_root),
        "checkpoint_dir": str(ckpt_dir),
        "skipped": False,
        "files": files,
        "total_bytes": sum(files.values()),
    }


# ---------------------------------------------------------------------------
# 3. Data prep, Higgs Audio V2 token extraction, & path-safe Drive tar cache
# ---------------------------------------------------------------------------
def _parse_extra_exclude_arg(values: list[str] | None) -> list[str]:
    if values is None:
        return list(DEFAULT_EXTRA_EXCLUDED_IDS)
    return W._normalize_extra_excluded_ids(values)


def compute_tokens_fingerprint(
    *,
    clean_fingerprint: str,
    language_id: str = DEFAULT_LANGUAGE_ID,
    tokenizer_path: str = HIGGS_TOKENIZER_PATH,
    train_min_shards: int = 16,
    dev_min_shards: int = 4,
    token_min_length: float = 1.5,
    token_max_length: float = 25.0,
    shuffle: bool = True,
) -> str:
    payload = {
        "schema_version": TOKEN_TAR_SCHEMA_VERSION,
        "clean_fingerprint": str(clean_fingerprint),
        "language_id": str(language_id).strip(),
        "tokenizer_path": str(tokenizer_path).strip(),
        "train_min_shards": int(train_min_shards),
        "dev_min_shards": int(dev_min_shards),
        "token_min_length": round(float(token_min_length), 4),
        "token_max_length": round(float(token_max_length), 4),
        "shuffle": bool(shuffle),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def build_extract_audio_tokens_cmd(
    *,
    omnivoice_python: Path | str,
    input_jsonl: Path | str,
    tar_output_pattern: Path | str,
    jsonl_output_pattern: Path | str,
    tokenizer_path: str = HIGGS_TOKENIZER_PATH,
    nj_per_gpu: int = 1,
    loader_workers: int = 2,
    min_num_shards: int = 16,
    min_length: float = 1.5,
    max_length: float = 25.0,
    shuffle: bool = True,
) -> list[str]:
    return [
        str(omnivoice_python),
        "-m",
        "omnivoice.scripts.extract_audio_tokens",
        "--input_jsonl",
        str(Path(input_jsonl).resolve()),
        "--tar_output_pattern",
        str(tar_output_pattern),
        "--jsonl_output_pattern",
        str(jsonl_output_pattern),
        "--tokenizer_path",
        str(tokenizer_path),
        "--nj_per_gpu",
        str(int(nj_per_gpu)),
        "--loader_workers",
        str(int(loader_workers)),
        "--min_num_shards",
        str(int(min_num_shards)),
        "--min_length",
        str(float(min_length)),
        "--max_length",
        str(float(max_length)),
        "--shuffle",
        "True" if shuffle else "False",
    ]


def build_data_config(tokens_dir: Path | str) -> dict[str, Any]:
    root = Path(tokens_dir).resolve()
    return {
        "train": [
            {
                "manifest_path": [(root / "train" / "data.lst").as_posix()],
                "repeat": 1,
            }
        ],
        "dev": [
            {
                "manifest_path": [(root / "dev" / "data.lst").as_posix()],
                "repeat": 1,
            }
        ],
    }


def parse_data_lst(manifest_path: Path | str) -> list[dict[str, Any]]:
    """Parse an OmniVoice `data.lst` file (`<abs_tar> <abs_jsonl> <count> <sec>`)."""
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Token manifest not found: {p}")
    entries: list[dict[str, Any]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed data.lst line {line_no} in {p}: {raw!r}")
        entries.append(
            {
                "tar_path": parts[0],
                "jsonl_path": parts[1],
                "count": int(parts[2]),
                "seconds": float(parts[3]),
            }
        )
    return entries


def validate_data_config_file(
    data_config_path: Path | str,
    *,
    min_train_shards: int = 1,
    min_dev_shards: int = 1,
) -> dict[str, Any]:
    """Validate a `data_config.json` file, its `data.lst` manifests, shard existence & counts."""
    cfg_path = Path(data_config_path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"data_config.json missing: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    split_stats: dict[str, Any] = {}
    for split, min_req in (("train", int(min_train_shards)), ("dev", int(min_dev_shards))):
        groups = cfg.get(split) or []
        if not groups:
            raise ValueError(f"data_config.json missing '{split}' entries: {cfg_path}")
        all_entries: list[dict[str, Any]] = []
        for grp in groups:
            for mpath in grp.get("manifest_path") or []:
                mp = Path(mpath)
                entries = parse_data_lst(mp)
                for e in entries:
                    if not Path(e["tar_path"]).is_file():
                        raise FileNotFoundError(f"Missing {split} token tar shard: {e['tar_path']}")
                    if not Path(e["jsonl_path"]).is_file():
                        raise FileNotFoundError(f"Missing {split} token jsonl shard: {e['jsonl_path']}")
                all_entries.extend(entries)
        if len(all_entries) < min_req:
            raise ValueError(
                f"{split} token shard count ({len(all_entries)}) is below required minimum "
                f"({min_req}; OmniVoice requires num_shards >= num_gpus * num_workers)."
            )
        split_stats[split] = {
            "shards": len(all_entries),
            "samples": sum(e["count"] for e in all_entries),
            "seconds": round(sum(e["seconds"] for e in all_entries), 3),
        }
    return split_stats


def validate_token_manifests(
    tokens_dir: Path | str,
    *,
    min_train_shards: int = 1,
    min_dev_shards: int = 1,
) -> dict[str, Any]:
    """Validate `data_config.json`, `train/data.lst`, `dev/data.lst`, shard existence & shard counts."""
    return validate_data_config_file(
        Path(tokens_dir).resolve() / "data_config.json",
        min_train_shards=min_train_shards,
        min_dev_shards=min_dev_shards,
    )


def rewrite_token_manifest_paths(tokens_dir: Path | str) -> dict[str, Any]:
    """Rewrite absolute paths inside `train/data.lst`, `dev/data.lst`, and `data_config.json`
    to point to `Path(tokens_dir).resolve()`, asserting every shard exists."""
    root = Path(tokens_dir).resolve()
    stats: dict[str, Any] = {}

    for split in ("train", "dev"):
        lst_path = root / split / "data.lst"
        entries = parse_data_lst(lst_path)
        if not entries:
            raise ValueError(f"Empty {split} data.lst in {root}")
        rewritten_lines: list[str] = []
        for e in entries:
            tar_name = Path(e["tar_path"]).name
            jsonl_name = Path(e["jsonl_path"]).name
            new_tar = (root / split / "audios" / tar_name).resolve()
            new_jsonl = (root / split / "txts" / jsonl_name).resolve()
            if not new_tar.is_file():
                raise FileNotFoundError(f"Restored token archive missing shard tar: {new_tar}")
            if not new_jsonl.is_file():
                raise FileNotFoundError(f"Restored token archive missing shard jsonl: {new_jsonl}")
            rewritten_lines.append(
                f"{new_tar.as_posix()} {new_jsonl.as_posix()} {e['count']} {e['seconds']}"
            )
        write_text_atomic(lst_path, "\n".join(rewritten_lines) + "\n")
        stats[split] = {
            "shards": len(entries),
            "samples": sum(e["count"] for e in entries),
            "seconds": round(sum(e["seconds"] for e in entries), 3),
        }

    data_cfg = build_data_config(root)
    write_json_atomic(root / "data_config.json", data_cfg)
    return stats


def save_token_cache_tar(tokens_dir: Path | str, tar_path: Path | str) -> Path:
    """Atomically archive Higgs token shards + manifests + `token_meta.json` into a `.tar`."""
    root = Path(tokens_dir).resolve()
    dst_tar = Path(tar_path)
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_tar.with_name(f"{dst_tar.name}.tmp.{os.getpid()}")

    for req in (
        root / "token_meta.json",
        root / "data_config.json",
        root / "train" / "data.lst",
        root / "dev" / "data.lst",
    ):
        if not req.is_file():
            raise FileNotFoundError(f"Cannot archive token cache; missing required file: {req}")

    try:
        with tarfile.open(tmp_tar, "w") as tf:
            for fname in ("token_meta.json", "data_config.json"):
                fp = root / fname
                if fp.is_file():
                    tf.add(fp, arcname=fname, recursive=False)

            jsonl_dir = root / "jsonl"
            if jsonl_dir.is_dir():
                for fp in sorted(jsonl_dir.iterdir()):
                    if fp.is_file() and not fp.name.endswith(".tmp"):
                        tf.add(fp, arcname=f"jsonl/{fp.name}", recursive=False)

            for split in ("train", "dev"):
                sdir = root / split
                for fname in ("data.lst", "errors.jsonl"):
                    fp = sdir / fname
                    if fp.is_file():
                        tf.add(fp, arcname=f"{split}/{fname}", recursive=False)
                for sub in ("audios", "txts"):
                    subdir = sdir / sub
                    if subdir.is_dir():
                        for fp in sorted(subdir.iterdir()):
                            if fp.is_file() and not fp.name.endswith(".tmp"):
                                tf.add(fp, arcname=f"{split}/{sub}/{fp.name}", recursive=False)
        try:
            os.replace(tmp_tar, dst_tar)
        except OSError:
            dst_tar.unlink(missing_ok=True)
            os.replace(tmp_tar, dst_tar)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        raise
    return dst_tar


def restore_token_cache_tar(
    tar_path: Path | str,
    tokens_dir: Path | str,
    *,
    expected_fingerprint: str | None = None,
    min_train_shards: int = 1,
    min_dev_shards: int = 1,
) -> dict[str, Any] | None:
    """Validate path safety & fingerprint of cached Higgs tokens tar, extract, and rewrite
    all absolute paths inside `train/data.lst`, `dev/data.lst`, and `data_config.json`.

    Raises `ValueError` immediately if any tar member attempts path traversal or uses symlinks.
    Returns `token_meta` dict on cache hit, or `None` on missing/corrupt/fingerprint mismatch.
    """
    tpath = Path(tar_path)
    if not tpath.is_file():
        return None
    out_resolved = Path(tokens_dir).resolve()

    try:
        with tarfile.open(tpath, "r:*") as tf:
            members = tf.getmembers()
            for m in members:
                _validate_tar_member(m, out_resolved)

            by_name = {m.name.lstrip("./"): m for m in members if m.isfile()}
            required_members = ("token_meta.json", "train/data.lst", "dev/data.lst")
            if not all(req in by_name for req in required_members):
                return None

            f_meta = tf.extractfile(by_name["token_meta.json"])
            if f_meta is None:
                return None
            meta = json.loads(f_meta.read().decode("utf-8"))
            if not isinstance(meta, dict):
                return None
            if (
                expected_fingerprint is not None
                and meta.get("tokens_fingerprint") != expected_fingerprint
            ):
                return None

            out_resolved.mkdir(parents=True, exist_ok=True)
            for m in members:
                dest = _validate_tar_member(m, out_resolved)
                if m.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        continue
                    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
                    with open(tmp, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    os.replace(tmp, dest)
    except ValueError:
        raise
    except (tarfile.TarError, OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    try:
        rewrite_token_manifest_paths(out_resolved)
        split_stats = validate_token_manifests(
            out_resolved,
            min_train_shards=min_train_shards,
            min_dev_shards=min_dev_shards,
        )
    except (FileNotFoundError, ValueError, KeyError):
        return None

    meta["restored_from_cache"] = True
    meta["cache_tar"] = str(tpath)
    meta["tokens_dir"] = str(out_resolved)
    meta["data_config"] = str((out_resolved / "data_config.json").resolve())
    meta["train_manifest"] = str((out_resolved / "train" / "data.lst").resolve())
    meta["dev_manifest"] = str((out_resolved / "dev" / "data.lst").resolve())
    meta["train_shards"] = split_stats["train"]["shards"]
    meta["train_samples"] = split_stats["train"]["samples"]
    meta["train_seconds"] = split_stats["train"]["seconds"]
    meta["dev_shards"] = split_stats["dev"]["shards"]
    meta["dev_samples"] = split_stats["dev"]["samples"]
    meta["dev_seconds"] = split_stats["dev"]["seconds"]
    write_json_atomic(out_resolved / "token_meta.json", meta)
    return meta


def prepare_omnivoice_data(
    *,
    clean_dir: Path | str,
    tokens_dir: Path | str,
    omnivoice_python: Path | str | None = None,
    drive_cache_dir: Path | str | None = None,
    clean_cache_tar: Path | str | None = None,
    tokens_cache_tar: Path | str | None = None,
    extra_excluded_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = DEFAULT_EXTRA_EXCLUDED_IDS,
    language_id: str = DEFAULT_LANGUAGE_ID,
    tokenizer_path: str = HIGGS_TOKENIZER_PATH,
    target_sr: int = DEFAULT_TARGET_SR,
    audio_format: str = DEFAULT_AUDIO_FORMAT,
    val_per_speaker: int = 30,
    split_seed: int = 42,
    max_chunk_sec: float = 20.0,
    min_chunk_sec: float = 1.0,
    pad_sec: float = 0.12,
    max_ctc_cer: float = 0.45,
    target_rms_dbfs: float = -24.0,
    peak_limit_dbfs: float = -1.0,
    align_device: str = "auto",
    parquet_files: list[str | Path] | tuple[str | Path, ...] | None = None,
    rows_override: list[dict[str, Any]] | None = None,
    aligner_override: Any = None,
    excl: Any = None,
    waxal_aka_test_file: str | Path | None = None,
    exclude_eval_30: str | Path | None = None,
    exclude_eval_220: str | Path | None = None,
    extra_exclude_files: list[str | Path] | tuple[str | Path, ...] = (),
    load_waxal_test: bool = True,
    no_leakage_check: bool = False,
    drop_fante: bool = False,
    limit: int = 0,
    train_min_shards: int = 16,
    dev_min_shards: int = 4,
    nj_per_gpu: int = 1,
    loader_workers: int = 2,
    token_min_length: float = 1.5,
    token_max_length: float = 25.0,
    shuffle: bool = True,
    num_gpus: int = 1,
    num_workers: int = 4,
    run_extract_fn: Callable[[list[str]], None] | None = None,
) -> dict[str, Any]:
    """End-to-end 24 kHz `waxal_twi` cleaning, OmniVoice JSONL export, and Higgs V2 token
    extraction with fingerprinted Drive `.tar` caching."""
    clean_root = Path(clean_dir).resolve()
    tokens_root = Path(tokens_dir).resolve()
    py_bin = str(omnivoice_python or sys.executable)

    if drive_cache_dir is not None:
        dcache = Path(drive_cache_dir).resolve()
        if clean_cache_tar is None:
            clean_cache_tar = dcache / DEFAULT_CLEAN_TAR_NAME
        if tokens_cache_tar is None:
            tokens_cache_tar = dcache / DEFAULT_TOKEN_TAR_NAME

    min_required_train_shards = max(1, int(num_gpus) * int(num_workers))
    if int(train_min_shards) < min_required_train_shards:
        raise ValueError(
            f"train_min_shards ({train_min_shards}) must be >= num_gpus * num_workers ({min_required_train_shards})"
        )

    extra_ids = W._normalize_extra_excluded_ids(extra_excluded_ids)
    clean_fp = W.compute_clean_dataset_fingerprint(
        target_sr=int(target_sr),
        audio_format=audio_format,
        lang_tag="",
        val_per_speaker=val_per_speaker,
        split_seed=split_seed,
        max_chunk_sec=max_chunk_sec,
        min_chunk_sec=min_chunk_sec,
        pad_sec=pad_sec,
        max_ctc_cer=max_ctc_cer,
        target_rms_dbfs=target_rms_dbfs,
        peak_limit_dbfs=peak_limit_dbfs,
        drop_fante=drop_fante,
        limit=limit,
        extra_excluded_ids=extra_ids or None,
    )
    tokens_fp = compute_tokens_fingerprint(
        clean_fingerprint=clean_fp,
        language_id=language_id,
        tokenizer_path=tokenizer_path,
        train_min_shards=train_min_shards,
        dev_min_shards=dev_min_shards,
        token_min_length=token_min_length,
        token_max_length=token_max_length,
        shuffle=shuffle,
    )

    # 1. Fast path: restore pre-extracted Higgs token tarball if fingerprint matches
    if tokens_cache_tar is not None:
        restored = restore_token_cache_tar(
            tokens_cache_tar,
            tokens_root,
            expected_fingerprint=tokens_fp,
            min_train_shards=min_required_train_shards if limit == 0 else 1,
            min_dev_shards=1,
        )
        if restored is not None:
            print(
                f"[prepare-data] Restored Higgs tokens from cache {tokens_cache_tar} "
                f"(train={restored['train_shards']} shards/{restored['train_samples']} clips, "
                f"dev={restored['dev_shards']} shards/{restored['dev_samples']} clips)",
                flush=True,
            )
            return restored

    # 2. Prepare / restore clean 24 kHz waxal_twi WAV dataset
    clean_stats = W.export_clean_waxal_dataset(
        out_dir=clean_root,
        target_sr=int(target_sr),
        audio_format=audio_format,
        lang_tag="",
        val_per_speaker=val_per_speaker,
        split_seed=split_seed,
        max_chunk_sec=max_chunk_sec,
        min_chunk_sec=min_chunk_sec,
        pad_sec=pad_sec,
        max_ctc_cer=max_ctc_cer,
        target_rms_dbfs=target_rms_dbfs,
        peak_limit_dbfs=peak_limit_dbfs,
        align_device=align_device,
        parquet_files=parquet_files,
        rows_override=rows_override,
        aligner_override=aligner_override,
        excl=excl,
        waxal_aka_test_file=waxal_aka_test_file,
        exclude_eval_30=exclude_eval_30,
        exclude_eval_220=exclude_eval_220,
        extra_exclude_files=extra_exclude_files,
        load_waxal_test=load_waxal_test,
        no_leakage_check=no_leakage_check,
        drop_fante=drop_fante,
        limit=limit,
        cache_tar=clean_cache_tar,
        extra_excluded_ids=extra_ids or None,
    )

    # 3. Export OmniVoice train.jsonl & dev.jsonl (native Twi orthography, language_id="twi-asante")
    jsonl_dir = tokens_root / "jsonl"
    export_info = W.export_omnivoice_jsonl(clean_root, jsonl_dir, language_id=language_id)

    # 4. Run Higgs Audio V2 token extraction via --omnivoice-python
    def _default_run_extract(cmd: list[str]) -> None:
        print(f"[prepare-data] running: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, env=_env_with_venv_bin(py_bin))
        if proc.returncode != 0:
            raise RuntimeError(f"extract_audio_tokens failed with exit code {proc.returncode}")

    runner = run_extract_fn or _default_run_extract

    for split, min_shards in (("train", int(train_min_shards)), ("dev", int(dev_min_shards))):
        in_jsonl = jsonl_dir / f"{split}.jsonl"
        tar_pat = (tokens_root / split / "audios" / "shard-%06d.tar").as_posix()
        txt_pat = (tokens_root / split / "txts" / "shard-%06d.jsonl").as_posix()
        cmd = build_extract_audio_tokens_cmd(
            omnivoice_python=py_bin,
            input_jsonl=in_jsonl,
            tar_output_pattern=tar_pat,
            jsonl_output_pattern=txt_pat,
            tokenizer_path=tokenizer_path,
            nj_per_gpu=nj_per_gpu,
            loader_workers=loader_workers,
            min_num_shards=min_shards,
            min_length=token_min_length,
            max_length=token_max_length,
            shuffle=shuffle,
        )
        runner(cmd)

    # 5. Write data_config.json & validate shard existence + counts
    data_cfg = build_data_config(tokens_root)
    data_cfg_path = write_json_atomic(tokens_root / "data_config.json", data_cfg)
    split_stats = validate_token_manifests(
        tokens_root,
        min_train_shards=min_required_train_shards if limit == 0 else 1,
        min_dev_shards=1,
    )

    token_meta: dict[str, Any] = {
        "schema_version": TOKEN_TAR_SCHEMA_VERSION,
        "tokens_fingerprint": tokens_fp,
        "clean_fingerprint": clean_fp,
        "restored_from_cache": False,
        "clean_restored_from_cache": bool(clean_stats.get("restored_from_cache", False)),
        "language_id": str(language_id),
        "tokenizer_path": str(tokenizer_path),
        "target_sr": int(target_sr),
        "extra_excluded_ids": extra_ids,
        "tokens_dir": str(tokens_root),
        "clean_dir": str(clean_root),
        "data_config": str(data_cfg_path.resolve()),
        "train_manifest": str((tokens_root / "train" / "data.lst").resolve()),
        "dev_manifest": str((tokens_root / "dev" / "data.lst").resolve()),
        "jsonl_export": export_info,
        "train_shards": split_stats["train"]["shards"],
        "train_samples": split_stats["train"]["samples"],
        "train_seconds": split_stats["train"]["seconds"],
        "dev_shards": split_stats["dev"]["shards"],
        "dev_samples": split_stats["dev"]["samples"],
        "dev_seconds": split_stats["dev"]["seconds"],
        "created_utc": _utc_now(),
    }
    write_json_atomic(tokens_root / "token_meta.json", token_meta)

    if tokens_cache_tar is not None:
        save_token_cache_tar(tokens_root, tokens_cache_tar)
        token_meta["cache_tar"] = str(tokens_cache_tar)
        write_json_atomic(tokens_root / "token_meta.json", token_meta)

    return token_meta


# ---------------------------------------------------------------------------
# 4. Training configuration & Accelerate command builder
# ---------------------------------------------------------------------------
def build_train_config(
    *,
    mode: str,
    init_from_checkpoint: Path | str,
    resume_from_checkpoint: Path | str | None = None,
    steps: int | None = None,
    learning_rate: float | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    keep_last_n_checkpoints: int | None = None,
    batch_tokens: int | None = None,
    gradient_accumulation_steps: int | None = None,
    num_workers: int | None = None,
    logging_steps: int | None = None,
    seed: int | None = None,
    warmup_ratio: float | None = None,
    weight_decay: float | None = None,
    max_grad_norm: float | None = None,
    min_sample_tokens: int | None = None,
    max_sample_tokens: int | None = None,
    max_batch_size: int | None = None,
    attn_implementation: str | None = None,
    mixed_precision: str | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
    lora_target_modules: list[str] | tuple[str, ...] | None = None,
    lora_modules_to_save: list[str] | tuple[str, ...] | None = None,
    validate_init_dir: bool = False,
) -> dict[str, Any]:
    """Build validated OmniVoice `train_config.json` dict for `lora` or `full_sft`."""
    m = str(mode).strip().lower()
    if m not in MODE_TRAIN_DEFAULTS:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'lora' or 'full_sft'")

    init_str = str(init_from_checkpoint or "").strip()
    if not init_str:
        raise ValueError("init_from_checkpoint is required (local staged checkpoint-45000 directory)")
    init_path = Path(init_str)
    if validate_init_dir and not is_valid_base_checkpoint(init_path):
        raise FileNotFoundError(
            f"init_from_checkpoint is not a valid local OmniVoice checkpoint: {init_path} "
            "(run `stage-base` first; never pass HF repo ID + subfolder)"
        )
    resolved_init = str(init_path.resolve()) if init_path.exists() else init_str

    resolved_resume: str | None = None
    if resume_from_checkpoint is not None and str(resume_from_checkpoint).strip():
        rp = Path(str(resume_from_checkpoint).strip())
        resolved_resume = str(rp.resolve()) if rp.exists() else str(resume_from_checkpoint).strip()
        if resolved_resume == resolved_init:
            raise ValueError(
                "resume_from_checkpoint must NEVER equal init_from_checkpoint "
                "(use init_from_checkpoint for fresh adaptation from checkpoint-45000)"
            )

    cfg: dict[str, Any] = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in COMMON_TRAIN_CONFIG.items()
    }
    for k, v in MODE_TRAIN_DEFAULTS[m].items():
        cfg[k] = list(v) if isinstance(v, list) else v

    cfg["init_from_checkpoint"] = resolved_init
    cfg["resume_from_checkpoint"] = resolved_resume

    overrides: dict[str, Any] = {
        "steps": int(steps) if steps is not None else None,
        "learning_rate": float(learning_rate) if learning_rate is not None else None,
        "eval_steps": int(eval_steps) if eval_steps is not None else None,
        "save_steps": int(save_steps) if save_steps is not None else None,
        "keep_last_n_checkpoints": (
            int(keep_last_n_checkpoints) if keep_last_n_checkpoints is not None else None
        ),
        "batch_tokens": int(batch_tokens) if batch_tokens is not None else None,
        "gradient_accumulation_steps": (
            int(gradient_accumulation_steps) if gradient_accumulation_steps is not None else None
        ),
        "num_workers": int(num_workers) if num_workers is not None else None,
        "logging_steps": int(logging_steps) if logging_steps is not None else None,
        "seed": int(seed) if seed is not None else None,
        "warmup_ratio": float(warmup_ratio) if warmup_ratio is not None else None,
        "weight_decay": float(weight_decay) if weight_decay is not None else None,
        "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
        "min_sample_tokens": int(min_sample_tokens) if min_sample_tokens is not None else None,
        "max_sample_tokens": int(max_sample_tokens) if max_sample_tokens is not None else None,
        "max_batch_size": int(max_batch_size) if max_batch_size is not None else None,
        "attn_implementation": str(attn_implementation) if attn_implementation is not None else None,
        "mixed_precision": str(mixed_precision) if mixed_precision is not None else None,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    if m == "lora":
        if lora_r is not None:
            cfg["lora_r"] = int(lora_r)
        if lora_alpha is not None:
            cfg["lora_alpha"] = int(lora_alpha)
        if lora_dropout is not None:
            cfg["lora_dropout"] = float(lora_dropout)
        if lora_target_modules is not None:
            cfg["lora_target_modules"] = list(lora_target_modules)
        if lora_modules_to_save is not None:
            cfg["lora_modules_to_save"] = list(lora_modules_to_save)

    if int(cfg["steps"]) <= 0:
        raise ValueError(f"steps must be > 0; got {cfg['steps']}")
    if int(cfg["batch_tokens"]) <= 0:
        raise ValueError(f"batch_tokens must be > 0; got {cfg['batch_tokens']}")
    if int(cfg["num_workers"]) < 0:
        raise ValueError(f"num_workers must be >= 0; got {cfg['num_workers']}")
    return cfg


def build_accelerate_train_cmd(
    *,
    train_config_path: Path | str,
    data_config_path: Path | str,
    output_dir: Path | str,
    omnivoice_python: Path | str | None = None,
    accelerate_bin: Path | str | None = None,
    gpu_ids: str = "0",
    num_processes: int = 1,
) -> list[str]:
    """Build exact `accelerate launch --gpu_ids <ids> --num_processes <n> -m omnivoice.cli.train ...`."""
    launcher: list[str]
    if accelerate_bin is not None:
        launcher = [str(accelerate_bin), "launch"]
    else:
        py_path = Path(omnivoice_python) if omnivoice_python else Path(sys.executable)
        sibling_acc = py_path.parent / "accelerate"
        if sibling_acc.is_file():
            launcher = [str(sibling_acc), "launch"]
        else:
            which_acc = shutil.which("accelerate") if omnivoice_python is None else None
            if which_acc:
                launcher = [which_acc, "launch"]
            else:
                launcher = [str(py_path), "-m", "accelerate.commands.launch"]

    return [
        *launcher,
        "--gpu_ids",
        str(gpu_ids),
        "--num_processes",
        str(int(num_processes)),
        "-m",
        "omnivoice.cli.train",
        "--train_config",
        str(Path(train_config_path).resolve()),
        "--data_config",
        str(Path(data_config_path).resolve()),
        "--output_dir",
        str(Path(output_dir).resolve()),
    ]


# ---------------------------------------------------------------------------
# 5. Checkpoint resume, pruning, background harvester, & 30-min Drive backup
# ---------------------------------------------------------------------------
def parse_checkpoint_step(name_or_path: Path | str) -> int | None:
    m = _CKPT_DIR_RE.match(Path(name_or_path).name)
    return int(m.group(1)) if m else None


def _validate_safetensors_file(path: Path | str) -> None:
    """Validate that a `.safetensors` file has an intact header & payload bounds.

    Catches truncated/torn writes (e.g. mid-save checkpoint copy races) without loading tensors.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Safetensors file missing: {p}")
    size = p.stat().st_size
    if size < 10:
        raise ValueError(f"Safetensors file too small ({size} bytes): {p}")
    with open(p, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Safetensors file truncated header length: {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > size - 8 or hdr_len > 100 * 1024 * 1024:
            raise ValueError(
                f"Safetensors invalid header length ({hdr_len} vs file size {size}): {p}"
            )
        hdr_bytes = fh.read(hdr_len)
    if len(hdr_bytes) != hdr_len:
        raise ValueError(f"Safetensors truncated header payload: {p}")
    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Safetensors corrupt JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header is not a JSON object in {p}")
    data_size = size - 8 - hdr_len
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Safetensors invalid tensor entry {k!r} in {p}")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_size
        ):
            raise ValueError(
                f"Safetensors tensor {k!r} offsets {offsets} exceed payload size {data_size} in {p}"
            )


def _is_valid_safetensors_file(path: Path | str) -> bool:
    try:
        _validate_safetensors_file(path)
        return True
    except Exception:
        return False


def is_valid_resumable_checkpoint(
    ckpt_dir: Path | str,
    *,
    require_complete: bool = False,
) -> bool:
    """True iff `ckpt_dir` has non-empty `optimizer.bin` and model/adapter weights.

    When `require_complete=True` (used during live periodic Drive backups), ALSO requires
    non-empty `scheduler.bin`, non-empty `train_config.json` (written LAST by upstream
    `OmniTrainer.save_checkpoint`), non-empty `random_states_0.pkl` if present, and valid
    `.safetensors` header bounds so a backup never tars a half-written checkpoint mid-save.
    """
    d = Path(ckpt_dir)
    if not d.is_dir():
        return False
    opt = d / "optimizer.bin"
    if not (opt.is_file() and opt.stat().st_size > 0):
        return False
    weight_files = [
        d / f
        for f in ("model.safetensors", "adapter_model.safetensors")
        if (d / f).is_file() and (d / f).stat().st_size > 0
    ]
    if not weight_files:
        return False
    if require_complete:
        for sentinel in ("scheduler.bin", "train_config.json"):
            sp = d / sentinel
            if not (sp.is_file() and sp.stat().st_size > 0):
                return False
        rng = d / "random_states_0.pkl"
        if rng.exists() and (not rng.is_file() or rng.stat().st_size <= 0):
            return False
        if not all(_is_valid_safetensors_file(wf) for wf in weight_files):
            return False
    return True


def find_latest_resumable_checkpoint(
    output_dir: Path | str,
    *,
    max_step_exclusive: int | None = None,
    require_complete: bool = False,
) -> dict[str, Any] | None:
    """Return latest valid `checkpoint-<step>` with `optimizer.bin` (optionally with `step < max_step_exclusive`)."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    found: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        step = parse_checkpoint_step(child.name)
        if step is None:
            continue
        if max_step_exclusive is not None and step >= int(max_step_exclusive):
            continue
        if is_valid_resumable_checkpoint(child, require_complete=require_complete):
            found.append((step, child.resolve()))
    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    best_step, best_path = found[0]
    return {"step": best_step, "path": best_path, "name": best_path.name}


def is_checkpoint_ready_for_harvest(
    ckpt_dir: Path | str,
    mode: str,
    *,
    require_train_config: bool = True,
) -> bool:
    """Return True when upstream `OmniTrainer.save_checkpoint` has completed writing `ckpt_dir`.

    Upstream writes `train_config.json` LAST after `accelerator.save_state`, `save_pretrained`,
    and `tokenizer.save_pretrained`, making it a reliable completion sentinel during live polling.
    """
    d = Path(ckpt_dir)
    if not d.is_dir():
        return False
    m = str(mode).strip().lower()
    req = LORA_REQUIRED_FILES if m == "lora" else FULL_SFT_REQUIRED_FILES
    if not all((d / f).is_file() and (d / f).stat().st_size > 0 for f in req):
        return False
    if require_train_config:
        tc = d / "train_config.json"
        if not (tc.is_file() and tc.stat().st_size > 0):
            return False
    return True


def _matches_any_pattern(name: str, patterns: tuple[str, ...]) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat.lower()) for pat in patterns)


def prune_lora_checkpoint(src_ckpt_dir: Path | str, dst_dir: Path | str) -> dict[str, Any]:
    """Atomically create a ~120 MB pruned LoRA adapter snapshot keeping ONLY `LORA_PRUNED_FILES`."""
    src = Path(src_ckpt_dir).resolve()
    dst = Path(dst_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source LoRA checkpoint not found: {src}")
    for req in LORA_REQUIRED_FILES:
        p = src / req
        if not (p.is_file() and p.stat().st_size > 0):
            raise FileNotFoundError(f"Source LoRA checkpoint missing required file {req}: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    copied_files: dict[str, int] = {}
    try:
        for fname in LORA_PRUNED_FILES:
            sp = src / fname
            if sp.is_file() and sp.stat().st_size > 0:
                dst_f = tmp_dir / fname
                shutil.copy2(sp, dst_f)
                if fname.endswith(".safetensors"):
                    _validate_safetensors_file(dst_f)
                copied_files[fname] = dst_f.stat().st_size
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp_dir, dst)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        "mode": "lora",
        "source": str(src),
        "destination": str(dst),
        "files": copied_files,
        "total_bytes": sum(copied_files.values()),
    }


def prune_full_sft_checkpoint(src_ckpt_dir: Path | str, dst_dir: Path | str) -> dict[str, Any]:
    """Atomically create a ~2.46 GB weights-only Full SFT snapshot skipping optimizer/scheduler/RNG."""
    src = Path(src_ckpt_dir).resolve()
    dst = Path(dst_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source Full SFT checkpoint not found: {src}")
    for req in FULL_SFT_REQUIRED_FILES:
        p = src / req
        if not (p.is_file() and p.stat().st_size > 0):
            raise FileNotFoundError(f"Source Full SFT checkpoint missing required file {req}: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    copied_files: dict[str, int] = {}
    try:
        for fp in sorted(src.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(src)
            if fp.name.endswith(".tmp"):
                continue
            if any(_matches_any_pattern(part, FULL_SFT_SKIP_PATTERNS) for part in rel.parts):
                continue
            out_fp = tmp_dir / rel
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, out_fp)
            if out_fp.name.endswith(".safetensors"):
                _validate_safetensors_file(out_fp)
            copied_files[rel.as_posix()] = out_fp.stat().st_size
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp_dir, dst)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        "mode": "full_sft",
        "source": str(src),
        "destination": str(dst),
        "files": copied_files,
        "total_bytes": sum(copied_files.values()),
    }


def _snapshot_is_complete(snap_dir: Path, mode: str) -> bool:
    if not snap_dir.is_dir():
        return False
    req = LORA_REQUIRED_FILES if str(mode).lower() == "lora" else FULL_SFT_REQUIRED_FILES
    for f in req:
        p = snap_dir / f
        if not (p.is_file() and p.stat().st_size > 0):
            return False
        if f.endswith(".safetensors") and not _is_valid_safetensors_file(p):
            return False
    return True


class CheckpointHarvester:
    """Background daemon polling `output_dir` every ~20s to atomically save pruned LoRA or
    weights-only Full SFT snapshots into `snapshots_dir/step_<step:07d>` before
    `keep_last_n_checkpoints` deletes them.

    When `target_steps` is set, live polling skips `step >= target_steps` because upstream
    `OmniTrainer.train()` saves `checkpoint-<steps>` twice back-to-back at exit whenever
    `steps % save_steps == 0`. The post-exit `stop(final_harvest=True)` call then harvests
    the final checkpoint cleanly after the training subprocess has exited.
    """

    def __init__(
        self,
        output_dir: Path | str,
        snapshots_dir: Path | str,
        *,
        mode: str,
        poll_seconds: float = DEFAULT_HARVEST_POLL_SECONDS,
        target_steps: int | None = None,
    ):
        self.output_dir = Path(output_dir).resolve()
        self.snapshots_dir = Path(snapshots_dir).resolve()
        self.mode = str(mode).strip().lower()
        if self.mode not in MODE_TRAIN_DEFAULTS:
            raise ValueError(f"Unsupported mode {mode!r}")
        self.poll_seconds = max(0.05, float(poll_seconds))
        self.target_steps = int(target_steps) if target_steps is not None else None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.harvested_steps: list[int] = []
        self.errors: list[str] = []

    def harvest_once(
        self,
        *,
        require_train_config: bool = True,
        final_pass: bool = False,
    ) -> list[int]:
        """Scan `output_dir` once and atomically copy any newly completed checkpoints."""
        newly_harvested: list[int] = []
        with self._lock:
            if not self.output_dir.is_dir():
                return newly_harvested
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            candidates: list[tuple[int, Path]] = []
            try:
                children = list(self.output_dir.iterdir())
            except OSError as exc:
                self.errors.append(f"list_error: {exc!r}")
                return newly_harvested

            for child in children:
                step = parse_checkpoint_step(child.name)
                if step is None or not child.is_dir():
                    continue
                candidates.append((step, child))

            for step, ckpt_path in sorted(candidates, key=lambda x: x[0]):
                if not final_pass and self.target_steps is not None and step >= self.target_steps:
                    # Defer final-step checkpoint until child exits (upstream double-save race)
                    continue
                dst = self.snapshots_dir / f"step_{step:07d}"
                force_reharvest = bool(
                    final_pass and self.target_steps is not None and step >= self.target_steps
                )
                if not force_reharvest and _snapshot_is_complete(dst, self.mode):
                    if step not in self.harvested_steps:
                        self.harvested_steps.append(step)
                    continue
                if not is_checkpoint_ready_for_harvest(
                    ckpt_path, self.mode, require_train_config=require_train_config
                ):
                    continue
                try:
                    if self.mode == "lora":
                        info = prune_lora_checkpoint(ckpt_path, dst)
                    else:
                        info = prune_full_sft_checkpoint(ckpt_path, dst)
                    if step not in self.harvested_steps:
                        self.harvested_steps.append(step)
                    newly_harvested.append(step)
                    print(
                        f"[harvester] captured {self.mode} snapshot step_{step:07d} "
                        f"({info['total_bytes'] / 1e6:.1f} MB) -> {dst}",
                        flush=True,
                    )
                except FileNotFoundError as exc:
                    # Upstream rotation may have removed an older checkpoint mid-scan
                    self.errors.append(f"step_{step}: {exc!r}")
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"step_{step}: {exc!r}")
                    print(f"[harvester] WARNING failed harvesting checkpoint-{step}: {exc!r}", flush=True)

            self.harvested_steps.sort()
        return newly_harvested

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                self.harvest_once(require_train_config=True, final_pass=False)
                self._stop_event.wait(self.poll_seconds)

        self._thread = threading.Thread(target=_loop, name="omnivoice-harvester", daemon=True)
        self._thread.start()

    def stop(self, *, final_harvest: bool = True) -> list[int]:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(5.0, self.poll_seconds + 2.0))
        if final_harvest:
            self.harvest_once(require_train_config=False, final_pass=True)
        return list(self.harvested_steps)


def create_checkpoint_backup_tar(ckpt_dir: Path | str, dst_tar: Path | str) -> bool:
    """Create a self-contained tar of `checkpoint-<step>/...` for Drive resume backup."""
    src = Path(ckpt_dir).resolve()
    step = parse_checkpoint_step(src.name)
    if step is None or not is_valid_resumable_checkpoint(src):
        return False

    dst = Path(dst_tar)
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = src.parent / f".backup_stage_{src.name}_{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        for fp in sorted(src.rglob("*")):
            if fp.is_file() and not fp.name.endswith(".tmp"):
                rel = fp.relative_to(src).as_posix()
                out_f = stage_dir / src.name / rel
                out_f.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(fp, out_f)
                except OSError:
                    shutil.copy2(fp, out_f)

        with tarfile.open(dst, "w") as tf:
            for fp in sorted(stage_dir.rglob("*")):
                if fp.is_file():
                    arc = fp.relative_to(stage_dir).as_posix()
                    tf.inodes.clear()
                    tf.add(fp, arcname=arc, recursive=False)
        return True
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def is_complete_checkpoint_backup_tar(tar_path: Path | str) -> bool:
    """True iff `tar_path` is path-safe and contains `checkpoint-<step>/optimizer.bin` + weights."""
    p = Path(tar_path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    probe_root = Path("/tmp/omnivoice_ckpt_tar_probe").resolve()
    try:
        with tarfile.open(p, "r:*") as tf:
            members = tf.getmembers()
            if not members:
                return False
            by_name: dict[str, tarfile.TarInfo] = {}
            for m in members:
                _validate_tar_member(m, probe_root)
                if m.isfile():
                    by_name[m.name.lstrip("./")] = m
            ckpt_roots = {
                Path(n).parts[0]
                for n in by_name
                if len(Path(n).parts) >= 2 and parse_checkpoint_step(Path(n).parts[0]) is not None
            }
            for root_name in ckpt_roots:
                opt = by_name.get(f"{root_name}/optimizer.bin")
                sched = by_name.get(f"{root_name}/scheduler.bin")
                if opt is None or opt.size <= 0 or sched is None or sched.size <= 0:
                    continue
                has_w = any(
                    (f"{root_name}/{w}" in by_name and by_name[f"{root_name}/{w}"].size > 0)
                    for w in ("model.safetensors", "adapter_model.safetensors")
                )
                if has_w:
                    return True
            return False
    except ValueError:
        raise
    except (tarfile.TarError, OSError, EOFError):
        return False


def restore_latest_checkpoint_backup(
    output_dir: Path | str,
    drive_out_dir: Path | str | None,
) -> dict[str, Any] | None:
    """Restore newest valid `ckpt_backup_{a,b}.tar` from `drive_out_dir/backups` into `output_dir`."""
    if not drive_out_dir:
        return None
    bdir = Path(drive_out_dir) / "backups"
    if not bdir.is_dir():
        return None
    cands = [bdir / name for name in BACKUP_SLOTS if (bdir / name).is_file()]
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for tar_p in cands:
        try:
            if not is_complete_checkpoint_backup_tar(tar_p):
                print(f"[resume] skipping incomplete backup tar: {tar_p}", flush=True)
                continue
        except ValueError as exc:
            print(f"[resume] skipping unsafe backup tar {tar_p}: {exc}", flush=True)
            continue
        print(f"[resume] restoring Drive backup {tar_p} -> {output_dir}", flush=True)
        _safe_extract_tar(tar_p, output_dir)
        latest = find_latest_resumable_checkpoint(output_dir)
        if latest is not None:
            latest["restored_from"] = str(tar_p)
            return latest
    return None


def resolve_resume_state(
    output_dir: Path | str,
    target_steps: int,
    *,
    resume: bool,
    drive_out_dir: Path | str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Determine clean start state (`fresh` | `resume` | `already_completed`) and guard clobbering."""
    out = Path(output_dir).resolve()
    latest = find_latest_resumable_checkpoint(out)

    if resume:
        if latest is None and drive_out_dir is not None:
            latest = restore_latest_checkpoint_backup(out, drive_out_dir)
        if latest is None:
            return {"action": "fresh", "resumed_step": 0, "checkpoint_path": None}
        if int(latest["step"]) >= int(target_steps):
            return {
                "action": "already_completed",
                "resumed_step": int(latest["step"]),
                "checkpoint_path": str(latest["path"]),
            }
        return {
            "action": "resume",
            "resumed_step": int(latest["step"]),
            "checkpoint_path": str(latest["path"]),
        }

    if latest is not None and not overwrite:
        raise RuntimeError(
            f"Output directory {out} already contains resumable checkpoint {latest['name']}. "
            "Pass --resume to continue, --overwrite to start fresh, or use a new --output-dir."
        )
    return {"action": "fresh", "resumed_step": 0, "checkpoint_path": None}


def mirror_snapshots_to_drive(
    snapshots_dir: Path | str,
    drive_snapshots_dir: Path | str,
) -> list[str]:
    """Atomically mirror `step_<step:07d>/` snapshots into `drive_snapshots_dir`."""
    src_root = Path(snapshots_dir)
    dst_root = Path(drive_snapshots_dir)
    if not src_root.is_dir():
        return []
    dst_root.mkdir(parents=True, exist_ok=True)
    synced: list[str] = []
    for child in sorted(src_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        dst_step = dst_root / child.name
        dst_step.mkdir(parents=True, exist_ok=True)
        for fp in sorted(child.rglob("*")):
            if not fp.is_file() or fp.name.endswith(".tmp"):
                continue
            rel = fp.relative_to(child)
            dst_f = dst_step / rel
            if not dst_f.is_file() or dst_f.stat().st_size != fp.stat().st_size:
                copy_file_atomic(fp, dst_f)
        synced.append(child.name)
    return synced


class OmniDriveBackup:
    """Periodic 30-min atomic Drive sync of latest checkpoint tar, logs, and pruned snapshots."""

    SNAPSHOT_TAR_NAME = ".backup_snapshot.tar"

    def __init__(
        self,
        *,
        output_dir: Path | str,
        drive_out_dir: Path | str,
        snapshots_dir: Path | str | None = None,
        every_minutes: float = DEFAULT_BACKUP_INTERVAL_MINUTES,
        sync_snapshots: bool = True,
        cu_ledger_path: Path | str | None = None,
        target_steps: int | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.output_dir = Path(output_dir).resolve()
        self.drive_out_dir = Path(drive_out_dir).resolve()
        self.backups_dir = self.drive_out_dir / "backups"
        self.logs_dir = self.drive_out_dir / "logs"
        self.drive_snapshots_dir = self.drive_out_dir / "snapshots"
        self.snapshots_dir = Path(snapshots_dir).resolve() if snapshots_dir else None
        self.every_seconds = max(1.0, float(every_minutes) * 60.0)
        self.sync_snapshots = bool(sync_snapshots)
        self.cu_ledger_path = Path(cu_ledger_path).resolve() if cu_ledger_path else None
        self.target_steps = int(target_steps) if target_steps is not None else None
        self.clock = clock or time.monotonic
        self.last_sync = self.clock()
        self.thread: threading.Thread | None = None
        self.sync_count = 0
        self.last_error = ""

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / self.SNAPSHOT_TAR_NAME).unlink(missing_ok=True)

        mtimes = [
            (self.backups_dir / n).stat().st_mtime if (self.backups_dir / n).exists() else -1.0
            for n in BACKUP_SLOTS
        ]
        self.slot = 0 if mtimes[0] <= mtimes[1] else 1

    def _sync_logs_and_snapshots(self) -> None:
        for fname in LOG_SYNC_FILES:
            fp = self.output_dir / fname
            if fp.is_file():
                copy_file_atomic(fp, self.logs_dir / fname)
        if self.cu_ledger_path is not None and self.cu_ledger_path.is_file():
            dst_ledger = self.logs_dir / self.cu_ledger_path.name
            if self.cu_ledger_path != dst_ledger.resolve():
                copy_file_atomic(self.cu_ledger_path, dst_ledger)
        if self.sync_snapshots and self.snapshots_dir is not None:
            mirror_snapshots_to_drive(self.snapshots_dir, self.drive_snapshots_dir)

    def maybe(self, *, now: bool = False, block: bool = False) -> bool:
        """Run atomic Drive sync if interval elapsed or `now=True`."""
        if self.thread is not None and self.thread.is_alive():
            if not now:
                return False
            self.thread.join()

        if not now and (self.clock() - self.last_sync) < self.every_seconds:
            return False

        self.last_sync = self.clock()
        if now:
            latest = find_latest_resumable_checkpoint(self.output_dir, require_complete=False)
        else:
            latest = find_latest_resumable_checkpoint(
                self.output_dir,
                max_step_exclusive=self.target_steps,
                require_complete=True,
            )
        snap_tar = self.output_dir / self.SNAPSHOT_TAR_NAME
        snap_tar.unlink(missing_ok=True)
        has_tar = False
        if latest is not None:
            try:
                has_tar = create_checkpoint_backup_tar(latest["path"], snap_tar)
            except OSError as exc:
                self.last_error = repr(exc)
                snap_tar.unlink(missing_ok=True)
                print(f"[drive-sync] WARNING backup tar staging failed: {exc!r}", flush=True)

        dst_tar = self.backups_dir / BACKUP_SLOTS[self.slot]
        if has_tar:
            self.slot = 1 - self.slot

        def _worker() -> None:
            try:
                if has_tar and snap_tar.is_file():
                    replace_atomically(snap_tar, dst_tar)
                    snap_tar.unlink(missing_ok=True)
                    print(
                        f"[drive-sync] backed up {latest['name']} -> {dst_tar} "
                        f"({dst_tar.stat().st_size / 1e6:.1f} MB)",
                        flush=True,
                    )
                self._sync_logs_and_snapshots()
                self.sync_count += 1
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                snap_tar.unlink(missing_ok=True)
                print(f"[drive-sync] WARNING sync to {self.drive_out_dir} failed: {exc!r}", flush=True)

        self.thread = threading.Thread(target=_worker, name="omnivoice-drive-sync", daemon=True)
        self.thread.start()
        if block:
            self.thread.join()
        return True


# ---------------------------------------------------------------------------
# 6. Cumulative CU Ledger (`cu_ledger.json`) & Watchdog
# ---------------------------------------------------------------------------
class CULedger:
    """Cumulative CU tracker compatible with Stage 3 Colab `cu_ledger.json`.

    Supports both attaching to an existing notebook `session_id` (updating that session's CU
    without double-counting) and creating a standalone session entry for CLI invocations.
    """

    def __init__(
        self,
        ledger_path: Path | str | None = None,
        *,
        cu_cap: float | None = DEFAULT_CU_CAP,
        cu_per_hour: float = DEFAULT_CU_PER_HOUR,
        prior_cu_fallback: float = 0.0,
        session_id: str | None = None,
        session_start_wall: float | None = None,
        task_name: str = "omnivoice_train",
        gpu_name: str | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.path = Path(ledger_path).resolve() if ledger_path else None
        self.cu_per_hour = float(cu_per_hour)
        self.clock = clock or time.monotonic
        self.t_start = self.clock()
        self.session_start_wall = float(session_start_wall) if session_start_wall is not None else None
        self.task_name = str(task_name)
        self.gpu_name = gpu_name if gpu_name is not None else _gpu_name()

        if self.path is not None and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {"cu_cap": DEFAULT_CU_CAP, "sessions": []}
        else:
            data = {"cu_cap": DEFAULT_CU_CAP, "sessions": []}

        sessions = data.setdefault("sessions", [])
        if cu_cap is not None:
            self.cu_cap = float(cu_cap)
            data["cu_cap"] = self.cu_cap
        else:
            self.cu_cap = float(data.get("cu_cap", DEFAULT_CU_CAP))

        self._attached_idx: int | None = None
        if session_id:
            for idx, s in enumerate(sessions):
                if str(s.get("id")) == str(session_id):
                    self._attached_idx = idx
                    break

        if self._attached_idx is not None:
            self.session_id = str(session_id)
            self._other_sessions_cu = sum(
                float(s.get("cu", 0.0))
                for i, s in enumerate(sessions)
                if i != self._attached_idx
            )
            self._attached_base_cu = float(sessions[self._attached_idx].get("cu", 0.0))
        else:
            self.session_id = str(
                session_id
                or f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:4]}"
            )
            self._other_sessions_cu = (
                sum(float(s.get("cu", 0.0)) for s in sessions)
                if self.path is not None
                else float(prior_cu_fallback)
            )
            self._attached_base_cu = 0.0
            sessions.append(
                {
                    "id": self.session_id,
                    "task": self.task_name,
                    "gpu": self.gpu_name,
                    "rate": self.cu_per_hour,
                    "started_utc": _utc_now(),
                    "updated_utc": _utc_now(),
                    "cu": 0.0,
                }
            )
            self._attached_idx = len(sessions) - 1

        self.data = data

    def elapsed_seconds(self) -> float:
        return max(0.0, float(self.clock() - self.t_start))

    def run_cu(self) -> float:
        if self.cu_per_hour <= 0:
            return 0.0
        return (self.elapsed_seconds() / 3600.0) * self.cu_per_hour

    def session_cu(self) -> float:
        if self.session_start_wall is not None and self.cu_per_hour > 0:
            return max(0.0, (time.time() - self.session_start_wall) / 3600.0) * self.cu_per_hour
        return self._attached_base_cu + self.run_cu()

    def prior_cu(self) -> float:
        return self._other_sessions_cu + self._attached_base_cu

    def total_cu(self) -> float:
        return self._other_sessions_cu + self.session_cu()

    def remaining_cu(self, cu_reserve: float = 0.0) -> float | None:
        if self.cu_cap <= 0:
            return None
        return max(0.0, self.cu_cap - self.total_cu() - float(cu_reserve))

    def cap_exceeded(self, cu_reserve: float = 0.0) -> bool:
        if self.cu_cap <= 0 or self.cu_per_hour <= 0:
            return False
        return (self.total_cu() + float(cu_reserve)) >= self.cu_cap

    def save(self) -> Path | None:
        if self._attached_idx is not None:
            entry = self.data["sessions"][self._attached_idx]
            entry["cu"] = round(self.session_cu(), 4)
            entry["updated_utc"] = _utc_now()
        self.data["cu_cap"] = self.cu_cap
        if self.path is None:
            return None
        return write_json_atomic(self.path, self.data)


# ---------------------------------------------------------------------------
# 7. Log parsing & probe projection
# ---------------------------------------------------------------------------
def parse_omnivoice_log_line(line: str) -> dict[str, Any] | None:
    """Parse training, eval, or checkpoint-save lines emitted by `omnivoice.cli.train`."""
    s = (line or "").strip()
    if not s:
        return None

    m = _TRAIN_STEP_RE.search(s)
    if m:
        step = int(m.group(1))
        rest = m.group(2)
        metrics: dict[str, float] = {}
        for km in _METRIC_KV_RE.finditer(rest):
            try:
                metrics[km.group(1)] = float(km.group(2))
            except ValueError:
                pass
        return {"kind": "train", "step": step, "metrics": metrics}

    em = _EVAL_LOSS_RE.search(s)
    if em:
        return {"kind": "eval", "eval_loss": float(em.group(1))}

    sm = _SAVED_CKPT_RE.search(s)
    if sm:
        return {"kind": "save", "path": sm.group(1).strip(), "step": int(sm.group(2))}

    return None


def compute_probe_projection(
    events: list[dict[str, Any]],
    *,
    mode: str,
    probe_steps: int,
    target_steps: int,
    elapsed_seconds: float,
    cu_per_hour: float,
    cu_cap: float,
    cu_spent_before: float,
    cu_reserve: float = 0.0,
    output_dir: str = "",
) -> dict[str, Any]:
    """Compute steady-state sec/step, projected wall time, and CU for `target_steps`."""
    train_events = [e for e in events if e.get("kind") == "train"]
    eval_events = [e for e in events if e.get("kind") == "eval"]

    reported_sec_per_step: list[float] = []
    for ev in train_events:
        sps = (ev.get("metrics") or {}).get("train/steps_per_sec")
        if sps is not None and float(sps) > 0:
            reported_sec_per_step.append(1.0 / float(sps))

    wall_sec_per_step: list[float] = []
    prev_ev: dict[str, Any] | None = None
    for ev in train_events:
        if prev_ev is not None:
            d_steps = int(ev["step"]) - int(prev_ev["step"])
            if d_steps > 0 and ev.get("ts") is not None and prev_ev.get("ts") is not None:
                dt = float(ev["ts"]) - float(prev_ev["ts"])
                if dt > 0:
                    wall_sec_per_step.append(dt / float(d_steps))
        prev_ev = ev

    samples = reported_sec_per_step if reported_sec_per_step else wall_sec_per_step
    steady_samples = samples[1:] if len(samples) > 1 else samples

    if steady_samples:
        steady_spu = sum(steady_samples) / float(len(steady_samples))
    elif elapsed_seconds > 0 and probe_steps > 0:
        steady_spu = float(elapsed_seconds) / float(probe_steps)
    else:
        steady_spu = None

    steady_sps = (1.0 / steady_spu) if (steady_spu and steady_spu > 0) else None
    proj_wall_sec = (steady_spu * float(target_steps)) if steady_spu is not None else None
    proj_wall_min = (proj_wall_sec / 60.0) if proj_wall_sec is not None else None
    proj_wall_hr = (proj_wall_sec / 3600.0) if proj_wall_sec is not None else None
    proj_cu = (proj_wall_hr * float(cu_per_hour)) if (proj_wall_hr is not None and cu_per_hour > 0) else None

    probe_cu = (float(elapsed_seconds) / 3600.0) * float(cu_per_hour) if cu_per_hour > 0 else 0.0
    cu_after = float(cu_spent_before) + probe_cu
    rem_before_reserve = max(0.0, float(cu_cap) - cu_after) if cu_cap > 0 else None
    rem_available = max(0.0, float(cu_cap) - cu_after - float(cu_reserve)) if cu_cap > 0 else None

    fits_cap = (
        True
        if (cu_cap <= 0 or proj_cu is None)
        else ((cu_after + proj_cu) <= float(cu_cap))
    )
    fits_cap_with_reserve = (
        True
        if (cu_cap <= 0 or proj_cu is None)
        else ((cu_after + proj_cu + float(cu_reserve)) <= float(cu_cap))
    )

    return {
        "mode": str(mode),
        "probe_steps": int(probe_steps),
        "target_steps": int(target_steps),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "elapsed_minutes": round(float(elapsed_seconds) / 60.0, 3),
        "n_steady_intervals": len(steady_samples),
        "steady_sec_per_step": round(steady_spu, 4) if steady_spu is not None else None,
        "steady_steps_per_sec": round(steady_sps, 4) if steady_sps is not None else None,
        "probe_cu": round(probe_cu, 4),
        "projected_wall_seconds": round(proj_wall_sec, 2) if proj_wall_sec is not None else None,
        "projected_wall_minutes": round(proj_wall_min, 2) if proj_wall_min is not None else None,
        "projected_wall_hours": round(proj_wall_hr, 4) if proj_wall_hr is not None else None,
        "projected_cu": round(proj_cu, 3) if proj_cu is not None else None,
        "cu_per_hour": float(cu_per_hour),
        "cu_cap": float(cu_cap),
        "cu_reserve": float(cu_reserve),
        "cu_spent_before": round(float(cu_spent_before), 4),
        "cu_spent_after_probe": round(cu_after, 4),
        "remaining_cu_before_reserve": round(rem_before_reserve, 3) if rem_before_reserve is not None else None,
        "remaining_cu_available": round(rem_available, 3) if rem_available is not None else None,
        "fits_cu_cap": bool(fits_cap),
        "fits_cu_cap_with_reserve": bool(fits_cap_with_reserve),
        "last_train_metrics": train_events[-1]["metrics"] if train_events else {},
        "last_eval_loss": eval_events[-1]["eval_loss"] if eval_events else None,
        "output_dir": str(output_dir),
        "measured_utc": _utc_now(),
    }


def update_probe_projection_file(
    path: Path | str,
    mode_entry: dict[str, Any],
) -> dict[str, Any]:
    """Write or update `probe_projection.json`, preserving previously probed modes."""
    p = Path(path).resolve()
    existing: dict[str, Any] = {}
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    modes = dict(existing.get("modes") or {})
    mode = str(mode_entry["mode"])
    modes[mode] = mode_entry

    cu_cap = float(mode_entry.get("cu_cap", DEFAULT_CU_CAP))
    cu_reserve = float(mode_entry.get("cu_reserve", 0.0))
    cu_after = float(mode_entry.get("cu_spent_after_probe", 0.0))

    proj_cus = [
        float(m["projected_cu"])
        for m in modes.values()
        if isinstance(m, dict) and m.get("projected_cu") is not None
    ]
    combined_cu = round(sum(proj_cus), 3) if proj_cus else None
    combined_fits = (
        True
        if (cu_cap <= 0 or combined_cu is None)
        else ((cu_after + combined_cu) <= cu_cap)
    )
    combined_fits_reserve = (
        True
        if (cu_cap <= 0 or combined_cu is None)
        else ((cu_after + combined_cu + cu_reserve) <= cu_cap)
    )

    doc: dict[str, Any] = {
        "updated_utc": _utc_now(),
        "cu_cap": cu_cap,
        "cu_reserve": cu_reserve,
        "cu_per_hour": float(mode_entry.get("cu_per_hour", DEFAULT_CU_PER_HOUR)),
        "cu_spent_after_latest_probe": round(cu_after, 4),
        "latest_mode": mode,
        "modes": modes,
        "combined_projected_cu": combined_cu,
        "combined_fits_cu_cap": bool(combined_fits),
        "combined_fits_cu_cap_with_reserve": bool(combined_fits_reserve),
    }
    write_json_atomic(p, doc)
    return doc


# ---------------------------------------------------------------------------
# 8. Supervised training execution (Harvester + 30-min Drive Sync + CU Cap)
# ---------------------------------------------------------------------------
def _terminate_process_group(
    proc: subprocess.Popen,
    events: list[dict[str, Any]],
    *,
    grace_secs: float = 30.0,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Send SIGTERM to process group (falling back to proc.terminate), drain pipe, escalate if hung."""
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    deadline = time.monotonic() + max(1.0, float(grace_secs))
    if proc.stdout is not None:
        while proc.poll() is None and time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout], [], [], 0.5)
            if ready:
                line = proc.stdout.readline()
                if not line:
                    break
                print(line, end="", flush=True)
                ev = parse_omnivoice_log_line(line)
                if ev is not None:
                    ev["ts"] = clock()
                    events.append(ev)
        if proc.poll() is not None:
            for line in proc.stdout:
                print(line, end="", flush=True)
                ev = parse_omnivoice_log_line(line)
                if ev is not None:
                    ev["ts"] = clock()
                    events.append(ev)

    if proc.poll() is None:
        rem = max(0.5, deadline - time.monotonic())
        try:
            proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            pass

    if proc.poll() is None:
        print(f"[train] WARNING: process did not exit within {grace_secs:.0f}s after SIGTERM; sending SIGKILL.", flush=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=15)

    return int(proc.returncode if proc.returncode is not None else 0)


def supervise_omnivoice_training(
    *,
    cmd: list[str],
    mode: str,
    output_dir: Path | str,
    target_steps: int,
    start_step: int = 0,
    snapshots_dir: Path | str | None = None,
    drive_out_dir: Path | str | None = None,
    backup_interval_minutes: float = DEFAULT_BACKUP_INTERVAL_MINUTES,
    sync_snapshots: bool | None = None,
    harvest_poll_seconds: float = DEFAULT_HARVEST_POLL_SECONDS,
    cu_ledger: CULedger | None = None,
    cu_reserve: float = 0.0,
    max_minutes: float = 0.0,
    sigterm_grace_secs: float = 30.0,
    ledger_save_interval_secs: float = 60.0,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Supervise `accelerate launch -m omnivoice.cli.train` with background checkpoint harvesting,
    periodic 30-min atomic Drive backups, and hard cumulative `CU_CAP` watchdog (`SIGTERM`)."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    mono = clock or time.monotonic
    t0 = mono()

    ledger = cu_ledger or CULedger(
        ledger_path=None,
        cu_cap=0.0,
        cu_per_hour=DEFAULT_CU_PER_HOUR,
        clock=mono,
    )
    ledger.save()

    # Pre-flight CU cap guard
    if ledger.cap_exceeded(cu_reserve):
        reason = (
            f"cu_cap_pre_launch ({ledger.total_cu():.3f} + {cu_reserve:.3f} >= {ledger.cu_cap:.3f} CU)"
        )
        print(f"[train] {reason}; skipping launch.", flush=True)
        summary = {
            "status": "skipped_cu_cap",
            "mode": str(mode),
            "stop_reason": reason,
            "cu_cap_hit": True,
            "sent_sigterm": False,
            "start_step": int(start_step),
            "end_step": int(start_step),
            "target_steps": int(target_steps),
            "elapsed_seconds": 0.0,
            "cu_total": round(ledger.total_cu(), 4),
            "cu_cap": ledger.cu_cap,
            "cu_reserve": float(cu_reserve),
            "harvested_steps": [],
            "output_dir": str(out_root),
            "finished_utc": _utc_now(),
        }
        write_json_atomic(out_root / "train_summary.json", summary)
        return summary

    harvester = (
        CheckpointHarvester(
            out_root,
            snapshots_dir,
            mode=mode,
            poll_seconds=harvest_poll_seconds,
            target_steps=target_steps,
        )
        if snapshots_dir is not None
        else None
    )
    eff_sync_snaps = (str(mode).lower() == "lora") if sync_snapshots is None else bool(sync_snapshots)
    drive_backup = (
        OmniDriveBackup(
            output_dir=out_root,
            drive_out_dir=drive_out_dir,
            snapshots_dir=snapshots_dir,
            every_minutes=backup_interval_minutes,
            sync_snapshots=eff_sync_snaps,
            cu_ledger_path=ledger.path,
            target_steps=target_steps,
            clock=mono,
        )
        if drive_out_dir is not None
        else None
    )

    run_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    if harvester is not None:
        harvester.start()

    events: list[dict[str, Any]] = []
    stop_reason = "completed"
    cu_cap_hit = False
    sent_sigterm = False
    last_step = int(start_step)
    last_ledger_save = mono()
    rc = 0

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        cwd=str(cwd) if cwd else None,
        env=run_env,
        start_new_session=True,
    )
    assert proc.stdout is not None

    def _check_budget() -> tuple[str | None, bool]:
        elapsed_min = (mono() - t0) / 60.0
        if max_minutes > 0 and elapsed_min >= float(max_minutes):
            return f"max_minutes ({elapsed_min:.2f} >= {max_minutes:.2f} min)", False
        if ledger.cap_exceeded(cu_reserve):
            return (
                f"cu_cap ({ledger.total_cu():.3f} + {cu_reserve:.3f} >= {ledger.cu_cap:.3f} CU)",
                True,
            )
        return None, False

    try:
        while True:
            breason, is_cu = _check_budget()
            if breason is not None:
                stop_reason = breason
                cu_cap_hit = is_cu
                sent_sigterm = True
                print(f"[train] watchdog triggered ({stop_reason}); sending SIGTERM...", flush=True)
                rc = _terminate_process_group(proc, events, grace_secs=sigterm_grace_secs, clock=mono)
                break

            now_t = mono()
            if (now_t - last_ledger_save) >= float(ledger_save_interval_secs):
                ledger.save()
                last_ledger_save = now_t

            if drive_backup is not None:
                drive_backup.maybe()

            ready, _, _ = select.select([proc.stdout], [], [], 1.0)
            if ready:
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        rc = int(proc.returncode)
                        break
                    continue
                print(line, end="", flush=True)
                ev = parse_omnivoice_log_line(line)
                if ev is not None:
                    ev["ts"] = mono()
                    events.append(ev)
                    if ev.get("step") is not None:
                        last_step = max(last_step, int(ev["step"]))
            else:
                if proc.poll() is not None:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        ev = parse_omnivoice_log_line(line)
                        if ev is not None:
                            ev["ts"] = mono()
                            events.append(ev)
                            if ev.get("step") is not None:
                                last_step = max(last_step, int(ev["step"]))
                    rc = int(proc.returncode)
                    break
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        harvested = harvester.stop(final_harvest=True) if harvester is not None else []
        ledger.save()

    latest_disk = find_latest_resumable_checkpoint(out_root)
    if latest_disk is not None:
        last_step = max(last_step, int(latest_disk["step"]))
    if harvested:
        last_step = max(last_step, max(harvested))

    elapsed_secs = max(0.0, float(mono() - t0))
    train_events = [e for e in events if e.get("kind") == "train"]
    eval_events = [e for e in events if e.get("kind") == "eval"]

    status = "stopped_cu_cap" if cu_cap_hit else ("stopped_max_minutes" if sent_sigterm else ("completed" if rc == 0 else "failed"))
    summary: dict[str, Any] = {
        "status": status,
        "mode": str(mode),
        "stop_reason": stop_reason,
        "cu_cap_hit": bool(cu_cap_hit),
        "sent_sigterm": bool(sent_sigterm),
        "returncode": int(rc),
        "start_step": int(start_step),
        "end_step": int(last_step),
        "target_steps": int(target_steps),
        "elapsed_seconds": round(elapsed_secs, 3),
        "elapsed_minutes": round(elapsed_secs / 60.0, 3),
        "cu_this_run": round(ledger.run_cu(), 4),
        "cu_total": round(ledger.total_cu(), 4),
        "cu_cap": ledger.cu_cap,
        "cu_reserve": float(cu_reserve),
        "harvested_steps": harvested,
        "harvester_errors": list(harvester.errors) if harvester is not None else [],
        "latest_checkpoint": str(latest_disk["path"]) if latest_disk else None,
        "last_train_metrics": train_events[-1]["metrics"] if train_events else {},
        "last_eval_loss": eval_events[-1]["eval_loss"] if eval_events else None,
        "output_dir": str(out_root),
        "snapshots_dir": str(Path(snapshots_dir).resolve()) if snapshots_dir else None,
        "drive_out_dir": str(Path(drive_out_dir).resolve()) if drive_out_dir else None,
        "finished_utc": _utc_now(),
        "events": events,
    }
    write_json_atomic(out_root / "train_summary.json", {k: v for k, v in summary.items() if k != "events"})

    if drive_backup is not None:
        drive_backup.maybe(now=True, block=True)

    if rc != 0 and not sent_sigterm:
        raise RuntimeError(
            f"OmniVoice training failed with exit code {rc} (mode={mode}, last_step={last_step})"
        )

    return summary


# ---------------------------------------------------------------------------
# 9. LoRA Merge (`omnivoice-merge-lora` + in-memory fallback + verification)
# ---------------------------------------------------------------------------
def verify_merged_checkpoint(output_dir: Path | str) -> dict[str, int]:
    """Verify merged checkpoint contains non-empty `config.json`, `model.safetensors`, `tokenizer.json`."""
    out = Path(output_dir).resolve()
    if not out.is_dir():
        raise FileNotFoundError(f"Merged checkpoint directory does not exist: {out}")
    missing = [
        f
        for f in MERGED_REQUIRED_FILES
        if not ((out / f).is_file() and (out / f).stat().st_size > 0)
    ]
    if missing:
        raise FileNotFoundError(
            f"Merged checkpoint at {out} failed verification; missing/empty: {missing}"
        )
    return {
        f.name: f.stat().st_size
        for f in sorted(out.iterdir())
        if f.is_file()
    }


def _copy_missing_tokenizer_files(
    output_dir: Path,
    lora_adapter: Path,
    base_model: Path,
) -> list[str]:
    copied: list[str] = []
    for fname in TOKENIZER_COPY_FILES:
        dst = output_dir / fname
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        for src_root in (lora_adapter, base_model):
            if not src_root.is_dir():
                continue
            src = src_root / fname
            if src.is_file() and src.stat().st_size > 0:
                copy_file_atomic(src, dst)
                copied.append(fname)
                break
    return copied


def _run_in_memory_merge_subprocess(
    *,
    omnivoice_python: Path | str,
    base_model: str,
    lora_adapter: str,
    output_dir: str,
) -> None:
    code = r"""
import shutil, sys
from pathlib import Path
import torch
from omnivoice.models.omnivoice import OmniVoice
from omnivoice.utils.lora import load_lora_adapter

base_model, lora_adapter, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
model = OmniVoice.from_pretrained(base_model, train=True, dtype=torch.float32)
merged = load_lora_adapter(model, lora_adapter, merge=True)
merged.save_pretrained(str(out_dir))
for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    dst = out_dir / fname
    if dst.is_file() and dst.stat().st_size > 0:
        continue
    for src_root in (Path(lora_adapter), Path(base_model)):
        src = src_root / fname
        if src.is_file() and src.stat().st_size > 0:
            shutil.copy2(src, dst)
            break
"""
    proc = subprocess.run(
        [str(omnivoice_python), "-c", code, base_model, lora_adapter, output_dir],
        capture_output=True,
        text=True,
        env=_env_with_venv_bin(omnivoice_python),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"In-memory LoRA merge fallback failed (exit {proc.returncode}):\n"
            f"{(proc.stderr or proc.stdout)[-4000:]}"
        )


def merge_lora_checkpoint(
    *,
    lora_adapter: Path | str,
    base_model: Path | str,
    output_dir: Path | str,
    omnivoice_python: Path | str | None = None,
    prefer_fallback: bool = False,
    merge_cli_bin: Path | str | None = None,
    run_cli_fn: Callable[[list[str]], int] | None = None,
    fallback_merge_fn: Callable[[str, str, str], None] | None = None,
) -> dict[str, Any]:
    """Merge LoRA adapter with base model via `omnivoice-merge-lora` (falling back to
    in-memory `load_lora_adapter(..., merge=True)` + `save_pretrained` + tokenizer copy)."""
    adapter_path = Path(lora_adapter).resolve()
    base_str = str(Path(base_model).resolve()) if Path(base_model).exists() else str(base_model)
    out_path = Path(output_dir).resolve()

    for req in ("adapter_config.json", "adapter_model.safetensors"):
        p = adapter_path / req
        if not (p.is_file() and p.stat().st_size > 0):
            raise FileNotFoundError(f"LoRA adapter missing required file {req}: {adapter_path}")

    out_path.mkdir(parents=True, exist_ok=True)
    py_bin = str(omnivoice_python or sys.executable)

    cli_bin: str | None = None
    if not prefer_fallback:
        if merge_cli_bin is not None:
            cli_bin = str(merge_cli_bin)
        else:
            cand = Path(py_bin).parent / "omnivoice-merge-lora"
            if cand.is_file():
                cli_bin = str(cand)
            elif omnivoice_python is None:
                cli_bin = shutil.which("omnivoice-merge-lora")

    method = "fallback"
    cli_error = ""
    if cli_bin is not None:
        cmd = [
            cli_bin,
            "--base_model",
            base_str,
            "--lora_adapter",
            str(adapter_path),
            "--output_dir",
            str(out_path),
        ]
        print(f"[merge-lora] running CLI: {' '.join(cmd)}", flush=True)
        if run_cli_fn is not None:
            rc = int(run_cli_fn(cmd))
        else:
            proc = subprocess.run(cmd, env=_env_with_venv_bin(py_bin))
            rc = int(proc.returncode)
        if rc == 0:
            method = "cli"
        else:
            cli_error = f"omnivoice-merge-lora exited with code {rc}"
            print(f"[merge-lora] WARNING {cli_error}; falling back to in-memory merge...", flush=True)

    if method != "cli":
        if fallback_merge_fn is not None:
            fallback_merge_fn(base_str, str(adapter_path), str(out_path))
        else:
            _run_in_memory_merge_subprocess(
                omnivoice_python=py_bin,
                base_model=base_str,
                lora_adapter=str(adapter_path),
                output_dir=str(out_path),
            )

    _copy_missing_tokenizer_files(out_path, adapter_path, Path(base_str))
    files = verify_merged_checkpoint(out_path)
    return {
        "base_model": base_str,
        "lora_adapter": str(adapter_path),
        "output_dir": str(out_path),
        "method": method,
        "cli_error": cli_error,
        "verified": True,
        "files": files,
        "total_bytes": sum(files.values()),
    }


# ---------------------------------------------------------------------------
# CLI Subcommand Handlers
# ---------------------------------------------------------------------------
def cmd_install_py313_patch(args: argparse.Namespace) -> int:
    info = install_py313_patch(venv_python=args.venv_python)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    return 0


def cmd_stage_base(args: argparse.Namespace) -> int:
    info = stage_base_model(
        out_dir=args.out_dir,
        repo=args.repo,
        subfolder=args.subfolder,
        force=args.force,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    extra_ids = _parse_extra_exclude_arg(args.extra_exclude)
    meta = prepare_omnivoice_data(
        clean_dir=args.clean_dir,
        tokens_dir=args.tokens_dir,
        omnivoice_python=args.omnivoice_python,
        drive_cache_dir=args.drive_cache_dir,
        clean_cache_tar=args.clean_cache_tar,
        tokens_cache_tar=args.tokens_cache_tar,
        extra_excluded_ids=extra_ids,
        language_id=args.language_id,
        tokenizer_path=args.tokenizer_path,
        target_sr=args.target_sr,
        audio_format=args.audio_format,
        val_per_speaker=args.val_per_speaker,
        split_seed=args.split_seed,
        max_chunk_sec=args.max_chunk_sec,
        min_chunk_sec=args.min_chunk_sec,
        max_ctc_cer=args.max_ctc_cer,
        target_rms_dbfs=args.target_rms_dbfs,
        align_device=args.align_device,
        parquet_files=args.waxal_twi_files,
        waxal_aka_test_file=args.waxal_aka_test_file,
        exclude_eval_30=args.exclude_eval_30,
        exclude_eval_220=args.exclude_eval_220,
        extra_exclude_files=args.exclude_file,
        load_waxal_test=not args.no_exclude_waxal_test,
        no_leakage_check=args.no_leakage_check,
        drop_fante=args.drop_fante,
        limit=args.limit,
        train_min_shards=args.train_min_shards,
        dev_min_shards=args.dev_min_shards,
        nj_per_gpu=args.nj_per_gpu,
        loader_workers=args.loader_workers,
        token_min_length=args.token_min_length,
        token_max_length=args.token_max_length,
        shuffle=args.shuffle,
        num_gpus=args.num_gpus,
        num_workers=args.num_workers,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    mode = str(args.mode)
    target_steps = int(args.target_steps or MODE_TRAIN_DEFAULTS[mode]["steps"])
    probe_steps = int(args.probe_steps)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg_path = Path(args.data_config).resolve()
    validate_data_config_file(
        data_cfg_path,
        min_train_shards=max(1, int(args.num_processes) * int(args.num_workers)),
        min_dev_shards=1,
    )

    ledger = CULedger(
        ledger_path=args.cu_ledger,
        cu_cap=args.cu_cap,
        cu_per_hour=args.cu_per_hour,
        prior_cu_fallback=args.prior_cu,
        session_id=args.session_id,
        session_start_wall=args.session_start_ts,
        task_name=f"omnivoice_probe_{mode}",
    )
    cu_before = ledger.total_cu()

    log_steps = int(args.logging_steps) if args.logging_steps is not None else min(10, max(1, probe_steps // 5))
    cfg = build_train_config(
        mode=mode,
        init_from_checkpoint=args.init_from_checkpoint,
        resume_from_checkpoint=None,
        steps=probe_steps,
        learning_rate=args.lr,
        eval_steps=probe_steps + 1,
        save_steps=probe_steps + 1,
        keep_last_n_checkpoints=1,
        batch_tokens=args.batch_tokens,
        gradient_accumulation_steps=args.grad_accum,
        num_workers=args.num_workers,
        logging_steps=log_steps,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        validate_init_dir=True,
    )
    cfg_path = write_json_atomic(out_dir / "train_config.json", cfg)
    cmd = build_accelerate_train_cmd(
        train_config_path=cfg_path,
        data_config_path=data_cfg_path,
        output_dir=out_dir,
        omnivoice_python=args.omnivoice_python,
        accelerate_bin=args.accelerate_bin,
        gpu_ids=args.gpu_ids,
        num_processes=args.num_processes,
    )
    print(f"[probe] mode={mode} probe_steps={probe_steps} target_steps={target_steps} cmd={' '.join(cmd)}", flush=True)

    run_summary = supervise_omnivoice_training(
        cmd=cmd,
        mode=mode,
        output_dir=out_dir,
        target_steps=probe_steps,
        start_step=0,
        snapshots_dir=None,
        drive_out_dir=None,
        cu_ledger=ledger,
        cu_reserve=args.cu_reserve,
        max_minutes=args.max_minutes,
        sigterm_grace_secs=args.sigterm_grace_secs,
        cwd=REPO_ROOT,
        env=_env_with_venv_bin(args.omnivoice_python),
    )

    # Upstream OmniTrainer unconditionally writes a final `checkpoint-<probe_steps>` at exit
    # (~2.88 GB LoRA / ~7.36 GB Full SFT). Clean probe checkpoints immediately to free Colab SSD.
    for ckpt_child in list(out_dir.glob("checkpoint-*")):
        if ckpt_child.is_dir():
            shutil.rmtree(ckpt_child, ignore_errors=True)

    if run_summary.get("status") == "skipped_cu_cap":
        print(
            json.dumps(
                {"status": "skipped_cu_cap", "mode": mode, "stop_reason": run_summary.get("stop_reason")},
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return 0

    mode_entry = compute_probe_projection(
        run_summary.get("events") or [],
        mode=mode,
        probe_steps=probe_steps,
        target_steps=target_steps,
        elapsed_seconds=float(run_summary.get("elapsed_seconds", 0.0)),
        cu_per_hour=args.cu_per_hour,
        cu_cap=args.cu_cap,
        cu_spent_before=cu_before,
        cu_reserve=args.cu_reserve,
        output_dir=str(out_dir),
    )
    proj_path = Path(args.projection_json).resolve() if args.projection_json else (out_dir / "probe_projection.json")
    proj_doc = update_probe_projection_file(proj_path, mode_entry)

    if args.drive_out_dir:
        dlogs = Path(args.drive_out_dir).resolve() / "logs"
        copy_file_atomic(proj_path, dlogs / proj_path.name)
        if ledger.path is not None and ledger.path.is_file():
            dst_l = dlogs / ledger.path.name
            if ledger.path != dst_l.resolve():
                copy_file_atomic(ledger.path, dst_l)

    print(json.dumps(proj_doc, ensure_ascii=False, indent=2), flush=True)
    if args.fail_on_over_cap and not mode_entry["fits_cu_cap_with_reserve"]:
        raise SystemExit(
            f"error: projected {mode} CU ({mode_entry['projected_cu']}) exceeds available CU budget "
            f"(remaining={mode_entry['remaining_cu_available']}, cap={args.cu_cap}, reserve={args.cu_reserve})"
        )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    mode = str(args.mode)
    target_steps = int(args.steps if args.steps is not None else MODE_TRAIN_DEFAULTS[mode]["steps"])
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg_path = Path(args.data_config).resolve()
    num_workers = int(args.num_workers if args.num_workers is not None else COMMON_TRAIN_CONFIG["num_workers"])

    validate_data_config_file(
        data_cfg_path,
        min_train_shards=max(1, int(args.num_processes) * max(1, num_workers)),
        min_dev_shards=1,
    )

    resume_state = resolve_resume_state(
        out_dir,
        target_steps=target_steps,
        resume=args.resume,
        drive_out_dir=args.drive_out_dir,
        overwrite=args.overwrite,
    )

    if resume_state["action"] == "already_completed":
        print(
            f"[train] {mode} already completed at step {resume_state['resumed_step']} >= {target_steps}",
            flush=True,
        )
        harvested: list[int] = []
        if args.snapshots_dir:
            harvester = CheckpointHarvester(out_dir, args.snapshots_dir, mode=mode)
            harvested = harvester.harvest_once(require_train_config=False)
        summary = {
            "status": "already_completed",
            "mode": mode,
            "start_step": resume_state["resumed_step"],
            "end_step": resume_state["resumed_step"],
            "target_steps": target_steps,
            "latest_checkpoint": resume_state["checkpoint_path"],
            "harvested_steps": harvested,
            "output_dir": str(out_dir),
            "finished_utc": _utc_now(),
        }
        write_json_atomic(out_dir / "train_summary.json", summary)
        if args.drive_out_dir:
            eff_sync = (mode == "lora") if args.sync_snapshots is None else bool(args.sync_snapshots)
            db = OmniDriveBackup(
                output_dir=out_dir,
                drive_out_dir=args.drive_out_dir,
                snapshots_dir=args.snapshots_dir,
                every_minutes=args.backup_interval_minutes,
                sync_snapshots=eff_sync,
                cu_ledger_path=args.cu_ledger,
            )
            db.maybe(now=True, block=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    cfg = build_train_config(
        mode=mode,
        init_from_checkpoint=args.init_from_checkpoint,
        resume_from_checkpoint=resume_state["checkpoint_path"],
        steps=target_steps,
        learning_rate=args.lr,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        keep_last_n_checkpoints=args.keep_last_n,
        batch_tokens=args.batch_tokens,
        gradient_accumulation_steps=args.grad_accum,
        num_workers=num_workers,
        logging_steps=args.logging_steps,
        seed=args.seed,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        min_sample_tokens=args.min_sample_tokens,
        max_sample_tokens=args.max_sample_tokens,
        max_batch_size=args.max_batch_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        validate_init_dir=True,
    )
    cfg_path = write_json_atomic(out_dir / "train_config.json", cfg)
    cmd = build_accelerate_train_cmd(
        train_config_path=cfg_path,
        data_config_path=data_cfg_path,
        output_dir=out_dir,
        omnivoice_python=args.omnivoice_python,
        accelerate_bin=args.accelerate_bin,
        gpu_ids=args.gpu_ids,
        num_processes=args.num_processes,
    )
    print(
        f"[train] mode={mode} action={resume_state['action']} start_step={resume_state['resumed_step']} "
        f"target_steps={target_steps} cmd={' '.join(cmd)}",
        flush=True,
    )

    ledger = CULedger(
        ledger_path=args.cu_ledger,
        cu_cap=args.cu_cap,
        cu_per_hour=args.cu_per_hour,
        prior_cu_fallback=args.prior_cu,
        session_id=args.session_id,
        session_start_wall=args.session_start_ts,
        task_name=f"omnivoice_train_{mode}",
    )

    summary = supervise_omnivoice_training(
        cmd=cmd,
        mode=mode,
        output_dir=out_dir,
        target_steps=target_steps,
        start_step=int(resume_state["resumed_step"]),
        snapshots_dir=args.snapshots_dir,
        drive_out_dir=args.drive_out_dir,
        backup_interval_minutes=args.backup_interval_minutes,
        sync_snapshots=args.sync_snapshots,
        harvest_poll_seconds=args.harvest_poll_seconds,
        cu_ledger=ledger,
        cu_reserve=args.cu_reserve,
        max_minutes=args.max_minutes,
        sigterm_grace_secs=args.sigterm_grace_secs,
        cwd=REPO_ROOT,
        env=_env_with_venv_bin(args.omnivoice_python),
    )
    summary_out = {k: v for k, v in summary.items() if k != "events"}
    print(json.dumps(summary_out, ensure_ascii=False, indent=2), flush=True)
    return 0


def cmd_merge_lora(args: argparse.Namespace) -> int:
    info = merge_lora_checkpoint(
        lora_adapter=args.lora_adapter,
        base_model=args.base_model,
        output_dir=args.output_dir,
        omnivoice_python=args.omnivoice_python,
        prefer_fallback=args.prefer_fallback,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. install-py313-patch
    p_patch = sub.add_parser(
        "install-py313-patch",
        help="Idempotently patch sitecustomize.py in OmniVoice venv (torchaudio.load -> soundfile.read)",
    )
    p_patch.add_argument("--venv-python", required=True, help="Path to venv python executable")

    # 2. stage-base
    p_stage = sub.add_parser(
        "stage-base",
        help="Filtered snapshot_download of ghananlpcommunity/omnivoice-ghana checkpoint-45000 (~2.46 GB)",
    )
    p_stage.add_argument("--out-dir", required=True, help="Local staging root directory")
    p_stage.add_argument("--repo", default=OMNIVOICE_GHANA_REPO, help="HuggingFace repo ID")
    p_stage.add_argument("--subfolder", default=OMNIVOICE_GHANA_SUBFOLDER, help="Checkpoint subfolder")
    p_stage.add_argument("--force", action="store_true", help="Re-download even if base files already exist")

    # 3. prepare-data
    p_prep = sub.add_parser(
        "prepare-data",
        help="Clean 24 kHz waxal_twi, export OmniVoice JSONLs, extract Higgs V2 tokens, & cache tars",
    )
    p_prep.add_argument("--clean-dir", required=True, help="Local directory for clean 24 kHz WAVs + manifest")
    p_prep.add_argument("--tokens-dir", required=True, help="Local directory for JSONLs, Higgs tokens, & data_config.json")
    p_prep.add_argument("--omnivoice-python", default=None, help="Python executable inside OmniVoice venv")
    p_prep.add_argument("--drive-cache-dir", default=None, help="Drive cache directory for 24 kHz WAV & token tars")
    p_prep.add_argument("--clean-cache-tar", default=None, help="Explicit path for waxal_twi_clean_24000.tar")
    p_prep.add_argument("--tokens-cache-tar", default=None, help="Explicit path for waxal_twi_higgs_tokens_24k.tar")
    p_prep.add_argument(
        "--extra-exclude",
        action="append",
        default=None,
        help="Extra waxal_twi clip IDs to exclude (default: twi_968; repeatable or comma-separated)",
    )
    p_prep.add_argument("--language-id", default=DEFAULT_LANGUAGE_ID)
    p_prep.add_argument("--tokenizer-path", default=HIGGS_TOKENIZER_PATH)
    p_prep.add_argument("--target-sr", type=int, default=DEFAULT_TARGET_SR)
    p_prep.add_argument("--audio-format", choices=("wav", "flac"), default=DEFAULT_AUDIO_FORMAT)
    p_prep.add_argument("--val-per-speaker", type=int, default=30)
    p_prep.add_argument("--split-seed", type=int, default=42)
    p_prep.add_argument("--max-chunk-sec", type=float, default=20.0)
    p_prep.add_argument("--min-chunk-sec", type=float, default=1.0)
    p_prep.add_argument("--max-ctc-cer", type=float, default=0.45)
    p_prep.add_argument("--target-rms-dbfs", type=float, default=-24.0)
    p_prep.add_argument("--align-device", default="auto")
    p_prep.add_argument("--waxal-twi-files", nargs="*", default=None)
    p_prep.add_argument("--waxal-aka-test-file", default=None)
    p_prep.add_argument("--exclude-eval-30", default=None)
    p_prep.add_argument("--exclude-eval-220", default=None)
    p_prep.add_argument("--exclude-file", action="append", default=[])
    p_prep.add_argument("--no-exclude-waxal-test", action="store_true")
    p_prep.add_argument("--no-leakage-check", action="store_true")
    p_prep.add_argument("--drop-fante", action="store_true", default=False)
    p_prep.add_argument("--limit", type=int, default=0)
    p_prep.add_argument("--train-min-shards", type=int, default=16)
    p_prep.add_argument("--dev-min-shards", type=int, default=4)
    p_prep.add_argument("--nj-per-gpu", type=int, default=1)
    p_prep.add_argument("--loader-workers", type=int, default=2)
    p_prep.add_argument("--token-min-length", type=float, default=1.5)
    p_prep.add_argument("--token-max-length", type=float, default=25.0)
    p_prep.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    p_prep.add_argument("--num-gpus", type=int, default=1)
    p_prep.add_argument("--num-workers", type=int, default=4)

    # 4. probe
    p_probe = sub.add_parser(
        "probe",
        help="Run a 50-step probe and write/update probe_projection.json with CU projections",
    )
    p_probe.add_argument("--mode", choices=("lora", "full_sft"), required=True)
    p_probe.add_argument("--init-from-checkpoint", required=True, help="Local staged checkpoint-45000 directory")
    p_probe.add_argument("--data-config", required=True, help="Path to tokens data_config.json")
    p_probe.add_argument("--output-dir", required=True, help="Local output directory for probe run")
    p_probe.add_argument("--projection-json", default=None, help="Path to probe_projection.json to write/update")
    p_probe.add_argument("--omnivoice-python", default=None, help="Python executable inside OmniVoice venv")
    p_probe.add_argument("--accelerate-bin", default=None, help="Optional explicit accelerate executable")
    p_probe.add_argument("--gpu-ids", default="0")
    p_probe.add_argument("--num-processes", type=int, default=1)
    p_probe.add_argument("--probe-steps", type=int, default=DEFAULT_PROBE_STEPS)
    p_probe.add_argument("--target-steps", type=int, default=None, help="Target full steps (default 1500 LoRA / 1000 Full SFT)")
    p_probe.add_argument("--lr", type=float, default=None)
    p_probe.add_argument("--batch-tokens", type=int, default=None)
    p_probe.add_argument("--grad-accum", type=int, default=None)
    p_probe.add_argument("--num-workers", type=int, default=4)
    p_probe.add_argument("--logging-steps", type=int, default=None)
    p_probe.add_argument("--seed", type=int, default=None)
    p_probe.add_argument("--lora-r", type=int, default=None)
    p_probe.add_argument("--lora-alpha", type=int, default=None)
    p_probe.add_argument("--lora-dropout", type=float, default=None)
    p_probe.add_argument("--cu-ledger", default=None, help="Path to persistent cu_ledger.json")
    p_probe.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    p_probe.add_argument("--cu-reserve", type=float, default=0.0)
    p_probe.add_argument("--cu-per-hour", "--cu-rate", dest="cu_per_hour", type=float, default=DEFAULT_CU_PER_HOUR)
    p_probe.add_argument("--prior-cu", type=float, default=0.0)
    p_probe.add_argument("--session-id", default=None)
    p_probe.add_argument("--session-start-ts", type=float, default=None)
    p_probe.add_argument("--max-minutes", type=float, default=0.0)
    p_probe.add_argument("--sigterm-grace-secs", type=float, default=30.0)
    p_probe.add_argument("--drive-out-dir", default=None, help="Optional Drive dir to sync probe_projection.json")
    p_probe.add_argument("--fail-on-over-cap", action="store_true", help="Exit non-zero if projection exceeds CU cap")

    # 5. train
    p_train = sub.add_parser(
        "train",
        help="Run supervised OmniVoice LoRA or Full SFT with harvester, 30-min Drive sync, and CU watchdog",
    )
    p_train.add_argument("--mode", choices=("lora", "full_sft"), required=True)
    p_train.add_argument("--init-from-checkpoint", required=True, help="Local staged checkpoint-45000 directory")
    p_train.add_argument("--data-config", required=True, help="Path to tokens data_config.json")
    p_train.add_argument("--output-dir", required=True, help="Local checkpoint output directory")
    p_train.add_argument("--snapshots-dir", default=None, help="Directory for harvested pruned step_<step:07d> snapshots")
    p_train.add_argument("--drive-out-dir", default=None, help="Drive directory for 30-min backups, logs, and LoRA snapshots")
    p_train.add_argument("--omnivoice-python", default=None, help="Python executable inside OmniVoice venv")
    p_train.add_argument("--accelerate-bin", default=None, help="Optional explicit accelerate executable")
    p_train.add_argument("--gpu-ids", default="0")
    p_train.add_argument("--num-processes", type=int, default=1)
    p_train.add_argument("--resume", action="store_true", help="Resume from latest valid checkpoint-<step> (< steps)")
    p_train.add_argument("--overwrite", action="store_true", help="Allow starting fresh when checkpoints exist in --output-dir")
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument("--eval-steps", type=int, default=None)
    p_train.add_argument("--save-steps", type=int, default=None)
    p_train.add_argument("--keep-last-n", type=int, default=None)
    p_train.add_argument("--batch-tokens", type=int, default=None)
    p_train.add_argument("--grad-accum", type=int, default=None)
    p_train.add_argument("--num-workers", type=int, default=None)
    p_train.add_argument("--logging-steps", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--warmup-ratio", type=float, default=None)
    p_train.add_argument("--weight-decay", type=float, default=None)
    p_train.add_argument("--max-grad-norm", type=float, default=None)
    p_train.add_argument("--min-sample-tokens", type=int, default=None)
    p_train.add_argument("--max-sample-tokens", type=int, default=None)
    p_train.add_argument("--max-batch-size", type=int, default=None)
    p_train.add_argument("--lora-r", type=int, default=None)
    p_train.add_argument("--lora-alpha", type=int, default=None)
    p_train.add_argument("--lora-dropout", type=float, default=None)
    p_train.add_argument("--backup-interval-minutes", type=float, default=DEFAULT_BACKUP_INTERVAL_MINUTES)
    p_train.add_argument("--harvest-poll-seconds", type=float, default=DEFAULT_HARVEST_POLL_SECONDS)
    p_train.add_argument("--sync-snapshots", action=argparse.BooleanOptionalAction, default=None)
    p_train.add_argument("--cu-ledger", default=None, help="Path to persistent cu_ledger.json")
    p_train.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    p_train.add_argument("--cu-reserve", type=float, default=0.0)
    p_train.add_argument("--cu-per-hour", "--cu-rate", dest="cu_per_hour", type=float, default=DEFAULT_CU_PER_HOUR)
    p_train.add_argument("--prior-cu", type=float, default=0.0)
    p_train.add_argument("--session-id", default=None)
    p_train.add_argument("--session-start-ts", type=float, default=None)
    p_train.add_argument("--max-minutes", type=float, default=0.0)
    p_train.add_argument("--sigterm-grace-secs", type=float, default=30.0)

    # 6. merge-lora
    p_merge = sub.add_parser(
        "merge-lora",
        help="Merge LoRA adapter with base model via omnivoice-merge-lora (with in-memory fallback)",
    )
    p_merge.add_argument("--lora-adapter", required=True, help="LoRA adapter directory (adapter_config.json + safetensors)")
    p_merge.add_argument("--base-model", required=True, help="Local staged base checkpoint-45000 directory")
    p_merge.add_argument("--output-dir", required=True, help="Output directory for merged standalone OmniVoice checkpoint")
    p_merge.add_argument("--omnivoice-python", default=None, help="Python executable inside OmniVoice venv")
    p_merge.add_argument("--prefer-fallback", action="store_true", help="Skip CLI and use in-memory fallback merge")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "install-py313-patch":
        return cmd_install_py313_patch(args)
    if args.cmd == "stage-base":
        return cmd_stage_base(args)
    if args.cmd == "prepare-data":
        return cmd_prepare_data(args)
    if args.cmd == "probe":
        return cmd_probe(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "merge-lora":
        return cmd_merge_lora(args)
    raise SystemExit(f"error: unknown command {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
