#!/usr/bin/env python3
"""Stage 3 Round 3: VoxCPM LoRA / Full fine-tuning pipeline on clean studio `waxal_twi`.

Subcommands:
  prepare                Export clean CTC-chunked 16 kHz WAV `waxal_twi` + VoxCPM v1 JSONLs
                         (`train.jsonl`, `val.jsonl`, `manifest_full.jsonl`, `prep_stats.json`,
                         `sources.json`) with optional Drive single-tar cache.
  _run-upstream-trainer  Trampoline run inside the isolated `/content/venvs/voxcpm` venv:
                         monkey-patches `torchaudio.load` -> `soundfile.read`, sets
                         `TORCHDYNAMO_DISABLE=1`, enables TF32, prepends `<upstream_repo>/src`
                         to `sys.path`, and executes `scripts/train_voxcpm_finetune.py --config_path`.
  train                  Pre-downloads `--init-model` (skipping 5.22 GB `optimizer.pth`), builds
                         validated YAML (`num_iters == max_steps`, `max_grad_norm: 1.0`,
                         `sample_rate: 16000`, `out_sample_rate: 16000`, `max_batch_tokens: 8192`),
                         supervises `--voxcpm-python` with `BudgetMonitor`, 30-min atomic rotating
                         `TarDriveBackup` (`ckpt_backup_{a,b}.tar`), `--probe-updates`, clean
                         `SIGTERM` budget stop, Drive `lora_steps/` mirror, and `train_summary.json`.
  sweep                  Discovers/deduplicates step checkpoints (local + Drive `lora_steps/` +
                         fallback `ckpt_backup_{a,b}.tar`, skipping `step_0000000`), synthesizes
                         via `--voxcpm-python scripts/stage3_bakeoff.py synth-worker-batch` across
                         `{waxal_s4, bible, native_asante}`, scores DunDun tone gate + single-load
                         `Qlerqly/griot-nano-1` ASR, optionally benchmarks winner `optimize=True`
                         vs `False` RTF, writes `sweep_summary.{json,md}`, `best_model_meta.json`,
                         `best_{bible,waxal_s4,native_asante}/`, `ear_test_wavs/`, and copies winner
                         to `checkpoints/model_best/`.

All heavy imports (`torch`, `voxcpm`, `transformers`, `datasets`, `parselmouth`, `librosa`) are
strictly lazy so this coordinator runs cleanly in base Python as well as CPU test runners.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import runpy
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage3_bakeoff as B  # noqa: E402
import train_tts_f5 as F5  # noqa: E402

DEFAULT_INIT_MODEL = B.VOXCPM_MODEL_ID  # "ghananlpcommunity/ghana-tts-72k"
DEFAULT_VOXCPM_COMMIT = "300e4260b5"
DEFAULT_LANG_TAG = "<|lang:twi-asante|>"
DEFAULT_SENTENCES = B.DEFAULT_SENTENCES
DEFAULT_BASELINE_CSV = B.DEFAULT_BASELINE_CSV
DEFAULT_BASELINE_SET = "f5v2_ref_bible"

BACKUP_SLOTS = ("ckpt_backup_a.tar", "ckpt_backup_b.tar")
LORA_WEIGHT_FILES = ("lora_weights.safetensors", "lora_weights.ckpt")
FULL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
LORA_LIGHTWEIGHT_FILES = (
    "lora_weights.safetensors",
    "lora_weights.ckpt",
    "lora_config.json",
    "training_state.json",
)
SMALL_TRAIN_FILES = (
    "train_config.yaml",
    "probe_projection.json",
    "train_summary.json",
    "train.log",
)

TRAIN_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "lora": {
        "batch_size": 8,
        "grad_accum_steps": 2,
        "max_steps": 1200,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "log_interval": 25,
        "valid_interval": 75,
        "save_interval": 150,
        "max_grad_norm": 1.0,
        "max_batch_tokens": 8192,
        "sample_rate": 16000,
        "out_sample_rate": 16000,
        "num_workers": 2,
        "preprocessing_num_workers": 4,
        "lora": {
            "enable_lm": True,
            "enable_dit": True,
            "enable_proj": False,
            "r": 32,
            "alpha": 64,
            "dropout": 0.05,
        },
        "distribute": True,
    },
    "full": {
        "batch_size": 8,
        "grad_accum_steps": 2,
        "max_steps": 450,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "warmup_steps": 50,
        "log_interval": 25,
        "valid_interval": 75,
        "save_interval": 75,
        "max_grad_norm": 1.0,
        "max_batch_tokens": 8192,
        "sample_rate": 16000,
        "out_sample_rate": 16000,
        "num_workers": 2,
        "preprocessing_num_workers": 4,
        "lora": None,
        "distribute": False,
    },
}

STAGE3_REFERENCE_BASELINES = (
    {
        "name": "real_warp (ceiling)",
        "tone_bacc_mean": 0.921,
        "tone_bacc_median": 0.930,
        "cer_pct": None,
        "notes": "PSOLA +4 st / tempo warp ceiling (n=30)",
    },
    {
        "name": "f5_r1_waxal_s4 (bakeoff #1)",
        "tone_bacc_mean": 0.5371,
        "tone_bacc_median": None,
        "cer_pct": 8.3,
        "notes": "Round 1 F5 + waxal_s4 ref (FAIL)",
    },
    {
        "name": "f5_r2_u9300_ema_bible (Round 2 #1)",
        "tone_bacc_mean": 0.5287,
        "tone_bacc_median": None,
        "cer_pct": 11.8,
        "notes": "Round 2 clean-data F5 best (p=0.40, FAIL)",
    },
    {
        "name": "f5v2_ref_bible (gate baseline)",
        "tone_bacc_mean": 0.5182,
        "tone_bacc_median": 0.5220,
        "cer_pct": None,
        "notes": "Locked Stage 3 baseline (bible ref)",
    },
    {
        "name": "voxcpm_ghana72k zero-shot best",
        "tone_bacc_mean": 0.4988,
        "tone_bacc_median": None,
        "cer_pct": 8.84,
        "notes": "Zero-shot ghana-tts-72k (bakeoff, RTF 1.08 eager)",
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

_STEP_DIR_RE = re.compile(r"^(?:step_|checkpoint-)(\d+)$")
_LOG_LINE_RE = re.compile(r"^\[(train|val)\]\s+step\s+(\d+):\s*(.+)$")
_LOG_INTERVAL_RE = re.compile(r"log interval:\s*([0-9]+(?:\.[0-9]+)?)s\s*$")
_METRIC_KV_RE = re.compile(r"([A-Za-z0-9_/\-]+):\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")


def _free_mem_safe() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _gpu_name() -> str:
    try:
        import torch

        return str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _fmt_val(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return f"{fv:{fmt}}{suffix}"


# ---------------------------------------------------------------------------
# Pretrained model download & YAML builder
# ---------------------------------------------------------------------------
def resolve_pretrained_model(
    init_model: str,
    local_dir: Path | None = None,
) -> Path:
    """Resolve `--init-model` to a local directory, skipping 5.22 GB `optimizer.pth` on Hub."""
    cand = Path(init_model)
    if cand.is_dir():
        return cand.resolve()

    from huggingface_hub import snapshot_download

    kw: dict[str, Any] = {
        "repo_id": str(init_model),
        "ignore_patterns": list(B.VOXCPM_IGNORE_PATTERNS),
    }
    if local_dir is not None:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        kw["local_dir"] = str(local_dir)
    path_str = snapshot_download(**kw)
    return Path(path_str).resolve()


def build_voxcpm_train_yaml(
    *,
    pretrained_path: str | Path,
    train_manifest: str | Path,
    save_path: str | Path,
    val_manifest: str | Path | None = None,
    tensorboard: str | Path | None = None,
    train_mode: str = "lora",
    hf_model_id: str = DEFAULT_INIT_MODEL,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    max_steps: int | None = None,
    num_iters: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    warmup_steps: int | None = None,
    max_grad_norm: float | None = None,
    max_batch_tokens: int | None = None,
    sample_rate: int | None = None,
    out_sample_rate: int | None = None,
    log_interval: int | None = None,
    valid_interval: int | None = None,
    save_interval: int | None = None,
    num_workers: int | None = None,
    preprocessing_num_workers: int | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
    lora_enable_lm: bool | None = None,
    lora_enable_dit: bool | None = None,
    lora_enable_proj: bool | None = None,
    distribute: bool | None = None,
) -> dict[str, Any]:
    """Build a validated `OpenBMB/VoxCPM@300e4260b5` training YAML dict for LoRA or full SFT.

    Enforces critical upstream contracts:
      - `num_iters == max_steps` (PR #437 mismatch guard)
      - `max_grad_norm: 1.0` (upstream v1 template defaults to 0.0 = disabled)
      - `sample_rate: 16000`, `out_sample_rate: 16000`, `max_batch_tokens: 8192`
      - `lambdas: {"loss/diff": 1.0, "loss/stop": 1.0}`
      - LoRA mode includes `lora`, `hf_model_id`, `distribute: true`; full mode omits `lora`.
    """
    mode = str(train_mode).strip().lower()
    if mode not in TRAIN_MODE_DEFAULTS:
        raise ValueError(f"Unsupported train_mode {train_mode!r}; expected 'lora' or 'full'")
    defaults = TRAIN_MODE_DEFAULTS[mode]

    if max_steps is not None and num_iters is not None and int(max_steps) != int(num_iters):
        raise ValueError(
            f"Upstream VoxCPM requires num_iters == max_steps; got num_iters={num_iters}, max_steps={max_steps}"
        )
    steps_val = int(
        max_steps
        if max_steps is not None
        else (num_iters if num_iters is not None else defaults["max_steps"])
    )
    if steps_val <= 0:
        raise ValueError(f"max_steps/num_iters must be > 0; got {steps_val}")

    sr_val = int(sample_rate if sample_rate is not None else defaults["sample_rate"])
    out_sr_val = int(out_sample_rate if out_sample_rate is not None else sr_val)
    tb_path = Path(tensorboard) if tensorboard else (Path(save_path) / "tensorboard")
    val_str = str(Path(val_manifest).resolve()) if (val_manifest and str(val_manifest).strip()) else ""

    cfg: dict[str, Any] = {
        "pretrained_path": str(Path(pretrained_path).resolve())
        if Path(pretrained_path).exists()
        else str(pretrained_path),
        "train_manifest": str(Path(train_manifest).resolve()),
        "val_manifest": val_str,
        "sample_rate": sr_val,
        "out_sample_rate": out_sr_val,
        "batch_size": int(batch_size if batch_size is not None else defaults["batch_size"]),
        "grad_accum_steps": int(
            grad_accum_steps if grad_accum_steps is not None else defaults["grad_accum_steps"]
        ),
        "num_workers": int(num_workers if num_workers is not None else defaults["num_workers"]),
        "preprocessing_num_workers": int(
            preprocessing_num_workers
            if preprocessing_num_workers is not None
            else defaults["preprocessing_num_workers"]
        ),
        "num_iters": steps_val,
        "max_steps": steps_val,
        "learning_rate": float(learning_rate if learning_rate is not None else defaults["learning_rate"]),
        "weight_decay": float(weight_decay if weight_decay is not None else defaults["weight_decay"]),
        "warmup_steps": int(warmup_steps if warmup_steps is not None else defaults["warmup_steps"]),
        "max_grad_norm": float(max_grad_norm if max_grad_norm is not None else defaults["max_grad_norm"]),
        "max_batch_tokens": int(
            max_batch_tokens if max_batch_tokens is not None else defaults["max_batch_tokens"]
        ),
        "log_interval": int(log_interval if log_interval is not None else defaults["log_interval"]),
        "valid_interval": int(valid_interval if valid_interval is not None else defaults["valid_interval"]),
        "save_interval": int(save_interval if save_interval is not None else defaults["save_interval"]),
        "save_path": str(Path(save_path).resolve()),
        "tensorboard": str(tb_path.resolve()),
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
    }

    if mode == "lora":
        base_lora = dict(defaults["lora"])
        if lora_enable_lm is not None:
            base_lora["enable_lm"] = bool(lora_enable_lm)
        if lora_enable_dit is not None:
            base_lora["enable_dit"] = bool(lora_enable_dit)
        if lora_enable_proj is not None:
            base_lora["enable_proj"] = bool(lora_enable_proj)
        if lora_r is not None:
            base_lora["r"] = int(lora_r)
        if lora_alpha is not None:
            base_lora["alpha"] = int(lora_alpha)
        if lora_dropout is not None:
            base_lora["dropout"] = float(lora_dropout)
        cfg["lora"] = base_lora
        dist_flag = bool(defaults["distribute"] if distribute is None else distribute)
        cfg["hf_model_id"] = str(hf_model_id or DEFAULT_INIT_MODEL)
        cfg["distribute"] = dist_flag
        if dist_flag and not cfg["hf_model_id"]:
            raise ValueError("hf_model_id is required when distribute=True")

    assert cfg["num_iters"] == cfg["max_steps"]
    return cfg


def write_voxcpm_train_yaml(cfg: dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    return B.write_text_atomic(path, text)


# ---------------------------------------------------------------------------
# Tar validation, TarDriveBackup, resume & LoRA step mirroring
# ---------------------------------------------------------------------------
def _validate_tar_member(member: tarfile.TarInfo, out_dir_resolved: Path) -> Path:
    """Guard against path traversal, absolute paths, symlinks, and special files."""
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Disallowed tar member type (symlink/link/special): {member.name!r}")
    name = member.name
    if not name or name.startswith("/") or name.startswith("\\"):
        raise ValueError(f"Absolute path in tar archive: {name!r}")
    parts = Path(name.replace("\\", "/")).parts
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal in tar archive: {name!r}")
    dest = (out_dir_resolved / Path(*parts)).resolve()
    try:
        dest.relative_to(out_dir_resolved)
    except ValueError as exc:
        raise ValueError(f"Tar member escapes destination: {name!r}") from exc
    return dest


def _has_weights_in_dir(d: Path) -> tuple[bool, str]:
    if not d.is_dir():
        return False, ""
    if any((d / f).is_file() and (d / f).stat().st_size > 0 for f in LORA_WEIGHT_FILES):
        return True, "lora"
    if any((d / f).is_file() and (d / f).stat().st_size > 0 for f in FULL_WEIGHT_FILES):
        return True, "full"
    return False, ""


def read_training_step(ckpt_folder: Path) -> int:
    """Read integer `step` from `training_state.json`, falling back to `step_NNNNNNN` name."""
    state_p = Path(ckpt_folder) / "training_state.json"
    if state_p.is_file():
        try:
            obj = json.loads(state_p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "step" in obj:
                return int(obj["step"])
        except (OSError, ValueError, TypeError):
            pass
    m = _STEP_DIR_RE.match(Path(ckpt_folder).name)
    return int(m.group(1)) if m else -1


def is_complete_tar_backup(path: Path) -> bool:
    """Return True iff `path` is a readable, path-safe tar with valid `latest/` state + weights."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    probe_root = Path("/tmp/voxcpm_tar_probe").resolve()
    try:
        with tarfile.open(path, "r:*") as tf:
            members = tf.getmembers()
            if not members:
                return False
            by_name: dict[str, tarfile.TarInfo] = {}
            for m in members:
                _validate_tar_member(m, probe_root)
                if m.isfile():
                    by_name[m.name.lstrip("./")] = m

            state_m = by_name.get("latest/training_state.json")
            if state_m is None or state_m.size <= 0:
                return False
            f_state = tf.extractfile(state_m)
            if f_state is None:
                return False
            state = json.loads(f_state.read().decode("utf-8"))
            if not isinstance(state, dict) or "step" not in state:
                return False
            int(state["step"])

            has_weight = any(
                (f"latest/{w}" in by_name and by_name[f"latest/{w}"].size > 0)
                for w in (*LORA_WEIGHT_FILES, *FULL_WEIGHT_FILES)
            )
            return bool(has_weight)
    except (tarfile.TarError, OSError, EOFError, ValueError, TypeError, UnicodeDecodeError):
        return False


def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> list[str]:
    dst_resolved = Path(dst_dir).resolve()
    dst_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            _validate_tar_member(m, dst_resolved)
        for m in members:
            dest = _validate_tar_member(m, dst_resolved)
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(m)
                if src_f is None:
                    continue
                tmp = dest.with_name(dest.name + ".tmp")
                with open(tmp, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                os.replace(tmp, dest)
                extracted.append(m.name.lstrip("./"))
    return extracted


def create_voxcpm_backup_tar(
    ckpt_dir: Path,
    dst_tar: Path,
    *,
    train_mode: str = "lora",
) -> bool:
    """Create a self-contained tar snapshot of `latest/` (full resume state) + lightweight
    LoRA `step_NNNNNNN/` weight files + small metadata files. Returns False if `latest/` missing."""
    ckpt_dir = Path(ckpt_dir)
    latest_link = ckpt_dir / "latest"
    if not latest_link.exists():
        return False
    latest_real = latest_link.resolve()
    ok_w, detected_mode = _has_weights_in_dir(latest_real)
    if not ok_w or not (latest_real / "training_state.json").is_file():
        return False

    effective_mode = detected_mode or str(train_mode).lower()
    dst_tar = Path(dst_tar)
    dst_tar.parent.mkdir(parents=True, exist_ok=True)

    # Stage snapshot via hardlink/copy so concurrent trainer updates cannot tear files mid-tar
    stage_dir = ckpt_dir / ".backup_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    def _stage_file(src: Path, rel_arc: str) -> None:
        if not src.is_file():
            return
        dst = stage_dir / rel_arc
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    try:
        # 1. Full latest/ directory (resolved real files, never a dangling symlink)
        for p in sorted(latest_real.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                rel = p.relative_to(latest_real).as_posix()
                _stage_file(p, f"latest/{rel}")

        # 2. All lightweight LoRA step_NNNNNNN/ weight files (omit heavy optimizer.pth/scheduler.pth)
        if effective_mode == "lora":
            for child in sorted(ckpt_dir.iterdir()):
                if not child.is_dir() or not _STEP_DIR_RE.match(child.name):
                    continue
                for fname in LORA_LIGHTWEIGHT_FILES:
                    fp = child / fname
                    if fp.is_file():
                        _stage_file(fp, f"{child.name}/{fname}")

        # 3. Small training metadata / logs
        for fname in SMALL_TRAIN_FILES:
            fp = ckpt_dir / fname
            if fp.is_file():
                _stage_file(fp, fname)

        with tarfile.open(dst_tar, "w") as tf:
            for p in sorted(stage_dir.rglob("*")):
                if p.is_file():
                    arc = p.relative_to(stage_dir).as_posix()
                    # Clear inode cache so hardlinked latest/ + step_NNNNNNN/ files
                    # are each stored as self-contained regular files (never LNKTYPE).
                    tf.inodes.clear()
                    tf.add(p, arcname=arc, recursive=False)
        return True
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def mirror_lora_steps_to_drive(
    ckpt_dir: Path,
    drive_lora_steps_dir: Path,
    *,
    skip_step_zero: bool = True,
) -> list[str]:
    """Atomically mirror lightweight LoRA `step_NNNNNNN/` weight files to Drive `lora_steps/`."""
    ckpt_dir = Path(ckpt_dir)
    drive_lora_steps_dir = Path(drive_lora_steps_dir)
    if not ckpt_dir.is_dir():
        return []
    mirrored: list[str] = []
    for child in sorted(ckpt_dir.iterdir()):
        if not child.is_dir():
            continue
        m = _STEP_DIR_RE.match(child.name)
        if not m:
            continue
        step = read_training_step(child)
        if skip_step_zero and step == 0:
            continue
        ok_w, mode = _has_weights_in_dir(child)
        if not ok_w or mode != "lora":
            continue
        dst_step = drive_lora_steps_dir / child.name
        copied_any = False
        for fname in LORA_LIGHTWEIGHT_FILES:
            src_f = child / fname
            if not src_f.is_file():
                continue
            dst_f = dst_step / fname
            if not dst_f.exists() or dst_f.stat().st_size != src_f.stat().st_size:
                B.copy_file_atomic(src_f, dst_f)
                copied_any = True
        if copied_any or dst_step.is_dir():
            mirrored.append(child.name)
    return mirrored


def restore_voxcpm_backup(
    ckpt_dir: Path,
    backup_dir: Path | None,
) -> dict[str, Any] | None:
    """Restore newest valid `ckpt_backup_{a,b}.tar` into `ckpt_dir` unless local `latest/` exists."""
    ckpt_dir = Path(ckpt_dir)
    local_latest = ckpt_dir / "latest"
    if local_latest.exists():
        ok_w, _ = _has_weights_in_dir(local_latest.resolve())
        if ok_w and (local_latest.resolve() / "training_state.json").is_file():
            return {
                "source": "local",
                "step": read_training_step(local_latest.resolve()),
                "latest_dir": str(local_latest),
            }

    if not backup_dir:
        return None
    bdir = Path(backup_dir)
    if not bdir.is_dir():
        return None

    cands = [bdir / name for name in BACKUP_SLOTS if (bdir / name).is_file()]
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for tar_path in cands:
        if not is_complete_tar_backup(tar_path):
            print(f"[resume] skipping invalid/truncated backup tar: {tar_path}", flush=True)
            continue
        print(f"[resume] restoring validated backup {tar_path} -> {ckpt_dir} ...", flush=True)
        _safe_extract_tar(tar_path, ckpt_dir)
        step = read_training_step((ckpt_dir / "latest").resolve())
        return {
            "source": str(tar_path),
            "step": step,
            "latest_dir": str(ckpt_dir / "latest"),
        }
    return None


def resolve_voxcpm_start_mode(
    ckpt_dir: Path,
    backup_dir: Path | None,
    *,
    resume: bool,
) -> tuple[str, int]:
    """Decide cleanly between `resume` and `init`, refusing to clobber unresumed local runs."""
    ckpt_dir = Path(ckpt_dir)
    local_latest = ckpt_dir / "latest"
    local_valid = (
        local_latest.exists()
        and _has_weights_in_dir(local_latest.resolve())[0]
        and (local_latest.resolve() / "training_state.json").is_file()
    )

    if resume:
        info = restore_voxcpm_backup(ckpt_dir, backup_dir)
        if info is not None:
            return "resume", max(0, int(info["step"]))
        print(
            f"[train] --resume set but no valid backup found in {ckpt_dir} or {backup_dir}; "
            "starting fresh from --init-model",
            flush=True,
        )
        return "init", 0

    if local_valid:
        raise SystemExit(
            f"error: {ckpt_dir}/latest already contains a checkpoint. "
            "Pass --resume to continue that run, or choose a fresh --out directory."
        )
    return "init", 0


class TarDriveBackup:
    """30-minute atomic rotating Drive tar backups (`ckpt_backup_a.tar` / `ckpt_backup_b.tar`).

    Mirrors `train_tts_f5.DriveBackup`:
      - Snapshots to dot-prefixed `.backup_snapshot.tar` (invisible to `step_*` globs).
      - Always writes the OLDER (or missing) rotating slot first so a resumed session never
        clobbers its newest backup before the alternate slot holds a newer copy.
      - Replaces the target slot via `train_tts_f5.replace_atomically`.
    """

    SNAPSHOT_NAME = ".backup_snapshot.tar"

    def __init__(
        self,
        ckpt_dir: Path,
        backup_dir: Path,
        every_min: float = 30.0,
        *,
        train_mode: str = "lora",
        clock: Callable[[], float] | None = None,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.backup_dir = Path(backup_dir)
        self.every = float(every_min) * 60.0
        self.train_mode = str(train_mode).lower()
        self.clock = clock or time.time
        self.last = self.clock()
        self.thread: threading.Thread | None = None
        self.last_error: str = ""
        self.backup_count: int = 0

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        (self.ckpt_dir / self.SNAPSHOT_NAME).unlink(missing_ok=True)

        mtimes = [
            (self.backup_dir / n).stat().st_mtime if (self.backup_dir / n).exists() else -1.0
            for n in BACKUP_SLOTS
        ]
        self.slot = 0 if mtimes[0] <= mtimes[1] else 1

    def maybe(self, now: bool = False, block: bool = False) -> bool:
        """Back up if interval elapsed or `now=True`. Returns True if a backup was started/run."""
        if self.thread and self.thread.is_alive():
            if not now:
                return False
            self.thread.join()
        if not now and (self.clock() - self.last) < self.every:
            return False

        snap = self.ckpt_dir / self.SNAPSHOT_NAME
        snap.unlink(missing_ok=True)
        try:
            ok = create_voxcpm_backup_tar(self.ckpt_dir, snap, train_mode=self.train_mode)
        except OSError as exc:
            self.last_error = repr(exc)
            snap.unlink(missing_ok=True)
            print(f"[backup] snapshot skipped due to transient OS error: {exc!r}", flush=True)
            return False

        if not ok or not snap.is_file():
            snap.unlink(missing_ok=True)
            return False

        dst = self.backup_dir / BACKUP_SLOTS[self.slot]
        self.slot = 1 - self.slot
        self.last = self.clock()

        def _copy() -> None:
            try:
                F5.replace_atomically(snap, dst)
                snap.unlink(missing_ok=True)
                for fname in SMALL_TRAIN_FILES:
                    fp = self.ckpt_dir / fname
                    if fp.is_file():
                        F5.replace_atomically(fp, self.backup_dir / fname)
                self.backup_count += 1
                print(
                    f"[backup] Backed up latest + step weights to {dst} "
                    f"({dst.stat().st_size / 1e6:.1f} MB)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                snap.unlink(missing_ok=True)
                print(f"[backup] WARNING backup to {dst} failed: {exc!r}", flush=True)

        self.thread = threading.Thread(target=_copy, daemon=True)
        self.thread.start()
        if block:
            self.thread.join()
        return True


# ---------------------------------------------------------------------------
# Upstream log parsing & probe projection
# ---------------------------------------------------------------------------
def parse_voxcpm_log_line(line: str) -> dict[str, Any] | None:
    """Parse a console line emitted by `OpenBMB/VoxCPM` `TrainingTracker.log_metrics`.

    Example:
      `[train] step 25: loss/diff: 0.452100, loss/stop: 0.012300, lr: 0.000025, epoch: 0.163399, grad_norm: 1.234567, log interval: 18.42s`
    """
    m = _LOG_LINE_RE.match((line or "").strip())
    if not m:
        return None
    split, step_str, rest = m.group(1), m.group(2), m.group(3)
    interval_secs: float | None = None
    im = _LOG_INTERVAL_RE.search(rest)
    if im:
        interval_secs = float(im.group(1))
        rest = rest[: im.start()].rstrip(", ")

    metrics: dict[str, float] = {}
    for km in _METRIC_KV_RE.finditer(rest):
        key, val_s = km.group(1), km.group(2)
        if key == "interval":
            continue
        try:
            metrics[key] = float(val_s)
        except ValueError:
            pass
    return {
        "split": split,
        "step": int(step_str),
        "metrics": metrics,
        "log_interval_secs": interval_secs,
    }


def compute_probe_projection(
    events: list[dict[str, Any]],
    *,
    start_step: int,
    planned_steps: int,
    updates_per_epoch: int,
    cu_per_hour: float,
    cu_cap: float,
    cu_reserve: float,
    cu_spent_before: float,
    elapsed_seconds: float,
    stop_reason: str,
    gpu_name: str = "",
    probe_updates: int = 0,
) -> dict[str, Any]:
    """Compute steady-state sec/step, CU/epoch, and total CU projection from parsed log events.

    Excludes the first interval (CUDA warmup + step-0 val/save) and any interval interrupted
    by a `[val]` event so throughput reflects pure training steps.
    """
    train_events = [e for e in events if e.get("split") == "train"]
    val_events = [e for e in events if e.get("split") == "val"]

    interval_sec_per_step: list[float] = []
    all_sec_per_step: list[float] = []
    prev_train: dict[str, Any] | None = None
    saw_val_since_prev = False

    for ev in events:
        if ev.get("split") == "val":
            saw_val_since_prev = True
            continue
        if ev.get("split") != "train":
            continue
        if prev_train is not None:
            d_steps = int(ev["step"]) - int(prev_train["step"])
            if d_steps > 0:
                dt: float | None = None
                if not saw_val_since_prev and ev.get("log_interval_secs") is not None:
                    dt = float(ev["log_interval_secs"])
                elif ev.get("ts") is not None and prev_train.get("ts") is not None:
                    dt = max(0.0, float(ev["ts"]) - float(prev_train["ts"]))
                if dt is not None and dt > 0.0:
                    spu = dt / float(d_steps)
                    all_sec_per_step.append(spu)
                    if not saw_val_since_prev:
                        interval_sec_per_step.append(spu)
        prev_train = ev
        saw_val_since_prev = False

    samples = interval_sec_per_step if interval_sec_per_step else all_sec_per_step
    if len(samples) > 1:
        steady_samples = samples[1:]  # drop first warmup interval
    else:
        steady_samples = samples

    steady_spu = float(np.mean(steady_samples)) if steady_samples else None
    steady_sps = (1.0 / steady_spu) if (steady_spu and steady_spu > 0) else None

    end_step = int(train_events[-1]["step"]) if train_events else int(start_step)
    updates_this_run = max(0, end_step - int(start_step))
    planned_epochs = (
        round(float(planned_steps) / float(updates_per_epoch), 3) if updates_per_epoch > 0 else None
    )
    hours_per_epoch = (
        (steady_spu * float(updates_per_epoch) / 3600.0)
        if (steady_spu and updates_per_epoch > 0)
        else None
    )
    cu_per_epoch = (
        (hours_per_epoch * float(cu_per_hour)) if (hours_per_epoch and cu_per_hour > 0) else None
    )
    hours_total = (
        (steady_spu * float(planned_steps) / 3600.0) if (steady_spu and planned_steps > 0) else None
    )
    cu_total_planned = (
        (hours_total * float(cu_per_hour)) if (hours_total and cu_per_hour > 0) else None
    )

    cu_this_run = (float(elapsed_seconds) / 3600.0) * float(cu_per_hour) if cu_per_hour > 0 else 0.0
    cu_now = float(cu_spent_before) + cu_this_run
    avail_cu = max(0.0, float(cu_cap) - cu_now - float(cu_reserve)) if cu_cap > 0 else None
    steps_within_cap = (
        int(avail_cu / (steady_spu / 3600.0 * float(cu_per_hour)))
        if (avail_cu is not None and steady_spu and steady_spu > 0 and cu_per_hour > 0)
        else None
    )

    return {
        "stop_reason": stop_reason,
        "gpu_name": gpu_name,
        "start_step": int(start_step),
        "end_step": int(end_step),
        "updates_this_run": int(updates_this_run),
        "probe_updates": int(probe_updates),
        "planned_steps": int(planned_steps),
        "updates_per_epoch": int(updates_per_epoch),
        "planned_epochs": planned_epochs,
        "n_steady_intervals": len(steady_samples),
        "steady_sec_per_step": round(steady_spu, 4) if steady_spu is not None else None,
        "steady_sec_per_update": round(steady_spu, 4) if steady_spu is not None else None,
        "steady_steps_per_sec": round(steady_sps, 3) if steady_sps is not None else None,
        "steady_updates_per_sec": round(steady_sps, 3) if steady_sps is not None else None,
        "projected_hours_per_epoch": round(hours_per_epoch, 4) if hours_per_epoch is not None else None,
        "projected_cu_per_epoch": round(cu_per_epoch, 3) if cu_per_epoch is not None else None,
        "projected_hours_total": round(hours_total, 4) if hours_total is not None else None,
        "projected_cu_total": round(cu_total_planned, 2) if cu_total_planned is not None else None,
        "projected_cu_for_planned_steps": round(cu_total_planned, 2)
        if cu_total_planned is not None
        else None,
        "projected_steps_within_remaining_cu": steps_within_cap,
        "cu_cap": float(cu_cap),
        "cu_per_hour": float(cu_per_hour),
        "cu_spent_before": round(float(cu_spent_before), 3),
        "cu_reserve": float(cu_reserve),
        "cu_elapsed_this_run": round(cu_this_run, 3),
        "cu_total_est": round(cu_now, 3),
        "elapsed_minutes": round(float(elapsed_seconds) / 60.0, 2),
        "last_train_metrics": train_events[-1]["metrics"] if train_events else {},
        "last_val_metrics": val_events[-1]["metrics"] if val_events else {},
    }


def _count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())


# ---------------------------------------------------------------------------
# Subcommand: prepare
# ---------------------------------------------------------------------------
def cmd_prepare(args) -> int:
    import waxal_twi_clean as W

    out_dir = Path(args.out).resolve()
    stats = W.export_clean_waxal_dataset(
        out_dir=out_dir,
        target_sr=args.target_sr,
        audio_format=args.audio_format,
        lang_tag=args.lang_tag,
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
        cache_tar=args.cache_tar,
    )

    sources = [
        {
            "source": "waxal_twi",
            "repo": W.WAXAL_TWI_REPO,
            "license": "CC-BY-4.0",
            "target_sr": stats.get("target_sr"),
            "audio_format": stats.get("audio_format"),
            "lang_tag": stats.get("lang_tag"),
            "clips": stats.get("total_clips"),
            "hours": stats.get("total_hours"),
            "train_clips": stats.get("train_clips"),
            "train_hours": stats.get("train_hours"),
            "val_clips": stats.get("val_clips"),
            "val_hours": stats.get("val_hours"),
            "cache_fingerprint": stats.get("cache_fingerprint"),
            "restored_from_cache": stats.get("restored_from_cache", False),
            "drop_fante": bool(args.drop_fante),
            "filter_stats": stats.get("filter_stats", {}),
        }
    ]
    F5.write_json_atomic(out_dir / "sources.json", sources)
    # Refresh cache tar if it was just created so sources.json is included too
    if args.cache_tar and not stats.get("restored_from_cache", False):
        W.save_clean_dataset_tar(out_dir, args.cache_tar)

    print(
        f"[prepare] VoxCPM clean waxal_twi ready in {out_dir}: "
        f"train={stats['train_clips']} ({stats['train_hours']} h) | "
        f"val={stats['val_clips']} ({stats['val_hours']} h) | "
        f"sr={stats['target_sr']} Hz | fingerprint={stats['cache_fingerprint']} | "
        f"restored_from_cache={stats.get('restored_from_cache', False)}",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: _run-upstream-trainer (runs inside isolated VoxCPM venv)
# ---------------------------------------------------------------------------
def cmd_run_upstream_trainer(args) -> int:
    upstream_repo = Path(args.upstream_repo).resolve()
    config_path = Path(args.config_path).resolve()
    trainer_script = upstream_repo / "scripts" / "train_voxcpm_finetune.py"
    if not trainer_script.is_file():
        raise FileNotFoundError(f"Upstream VoxCPM trainer script not found: {trainer_script}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Training YAML config not found: {config_path}")

    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    B._patch_torchaudio_soundfile()

    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except ImportError:
        pass

    src_dir = str(upstream_repo / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    sys.argv = [str(trainer_script), "--config_path", str(config_path)]
    runpy.run_path(str(trainer_script), run_name="__main__")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: train (supervises isolated upstream trainer with BudgetMonitor)
# ---------------------------------------------------------------------------
def _send_sigterm_and_drain(
    proc: subprocess.Popen,
    events: list[dict[str, Any]],
    *,
    grace_secs: float = 180.0,
    log_fp=None,
) -> int:
    """Send SIGTERM so upstream saves emergency checkpoint + exits 0, draining pipe safely."""
    if proc.poll() is None:
        try:
            proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + max(5.0, float(grace_secs))
    if proc.stdout is not None:
        while proc.poll() is None and time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout], [], [], 1.0)
            if ready:
                line = proc.stdout.readline()
                if not line:
                    break
                if log_fp is not None:
                    log_fp.write(line)
                    log_fp.flush()
                print(line, end="", flush=True)
                ev = parse_voxcpm_log_line(line)
                if ev is not None:
                    ev["ts"] = time.monotonic()
                    events.append(ev)
        # Drain any remaining buffered lines after exit
        if proc.poll() is not None:
            for line in proc.stdout:
                if log_fp is not None:
                    log_fp.write(line)
                print(line, end="", flush=True)
                ev = parse_voxcpm_log_line(line)
                if ev is not None:
                    ev["ts"] = time.monotonic()
                    events.append(ev)

        # Wait cleanly for exit after pipe EOF before escalating to SIGKILL
        rem = max(0.5, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                pass

    if proc.poll() is None:
        print(f"[train] WARNING: trainer did not exit within {grace_secs:.0f}s after SIGTERM; killing.", flush=True)
        proc.kill()
        proc.wait(timeout=30)
    return int(proc.returncode if proc.returncode is not None else 0)


def supervise_voxcpm_training(
    *,
    cmd: list[str],
    ckpt_dir: Path,
    planned_steps: int,
    updates_per_epoch: int,
    start_step: int,
    train_mode: str = "lora",
    backup_dir: Path | None = None,
    backup_every_min: float = 30.0,
    cu_cap: float = 25.0,
    cu_per_hour: float = 9.6,
    cu_spent_before: float = 0.0,
    cu_reserve: float = 6.0,
    max_minutes: float = 0.0,
    probe_updates: int = 0,
    sigterm_grace_secs: float = 180.0,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    clock: Callable[[], float] | None = None,
    gpu_name: str | None = None,
) -> dict[str, Any]:
    """Run upstream VoxCPM trainer subprocess under `BudgetMonitor` & `TarDriveBackup`."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    planned_epochs = max(1, int(math.ceil(planned_steps / max(1, updates_per_epoch))))
    mono_clock = clock or time.monotonic

    monitor = F5.BudgetMonitor(
        cu_cap=cu_cap,
        cu_per_hour=cu_per_hour,
        cu_spent_before=cu_spent_before,
        cu_reserve=cu_reserve,
        max_minutes=max_minutes,
        probe_updates=probe_updates,
        updates_per_epoch=updates_per_epoch,
        planned_epochs=planned_epochs,
        start_update=start_step,
        clock=mono_clock,
    )
    drive = (
        TarDriveBackup(ckpt_dir, Path(backup_dir), every_min=backup_every_min, train_mode=train_mode)
        if backup_dir
        else None
    )

    run_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    events: list[dict[str, Any]] = []
    stop_reason = "completed"
    sent_sigterm = False
    last_step_seen = int(start_step)

    def _check_time_budget() -> str | None:
        if monitor.max_minutes > 0 and monitor.elapsed_minutes() >= monitor.max_minutes:
            return f"max_minutes ({monitor.elapsed_minutes():.2f} >= {monitor.max_minutes:.2f} min)"
        if (
            monitor.cu_cap > 0
            and monitor.cu_per_hour > 0
            and (monitor.cu_total() + monitor.cu_reserve) >= monitor.cu_cap
        ):
            return (
                f"cu_cap ({monitor.cu_total():.2f} spent + {monitor.cu_reserve:.2f} reserve "
                f">= {monitor.cu_cap:.2f} CU)"
            )
        return None

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        cwd=str(cwd) if cwd else None,
        env=run_env,
    )
    assert proc.stdout is not None

    try:
        while True:
            # Check budget & periodic 30-min backup even between log intervals
            breason = _check_time_budget()
            if breason is not None:
                stop_reason = breason
                sent_sigterm = True
                print(f"[train] budget stop ({stop_reason}); sending SIGTERM for clean checkpoint...", flush=True)
                rc = _send_sigterm_and_drain(proc, events, grace_secs=sigterm_grace_secs)
                break

            if drive is not None:
                drive.maybe()

            ready, _, _ = select.select([proc.stdout], [], [], 2.0)
            if ready:
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        rc = int(proc.returncode)
                        break
                    continue
                print(line, end="", flush=True)
                ev = parse_voxcpm_log_line(line)
                if ev is not None:
                    ev["ts"] = mono_clock()
                    events.append(ev)
                    if ev["split"] == "train":
                        step = int(ev["step"])
                        delta = max(0, step - last_step_seen)
                        last_step_seen = max(last_step_seen, step)
                        try:
                            for _ in range(delta):
                                monitor.on_update()
                            if delta == 0:
                                # Still enforce step-0 / probe=0 / time checks
                                br = _check_time_budget()
                                if br is not None:
                                    raise F5._StopTraining(br)
                        except F5._StopTraining as st:
                            stop_reason = st.reason
                            sent_sigterm = True
                            print(
                                f"[train] clean stop at step {step}: {stop_reason}; sending SIGTERM...",
                                flush=True,
                            )
                            rc = _send_sigterm_and_drain(proc, events, grace_secs=sigterm_grace_secs)
                            break
            else:
                if proc.poll() is not None:
                    # Drain any unread lines
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        ev = parse_voxcpm_log_line(line)
                        if ev is not None:
                            ev["ts"] = mono_clock()
                            events.append(ev)
                    rc = int(proc.returncode)
                    break
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass

    if rc != 0:
        # Upstream's SIGTERM handler calls os._exit(0); tolerate -SIGTERM only if we requested it & latest exists
        sigterm_ok = (
            sent_sigterm
            and rc in (-signal.SIGTERM, 128 + signal.SIGTERM)
            and (ckpt_dir / "latest" / "training_state.json").is_file()
        )
        if not sigterm_ok:
            raise RuntimeError(f"Upstream VoxCPM trainer exited with code {rc} (stop_reason={stop_reason})")

    summary = compute_probe_projection(
        events,
        start_step=start_step,
        planned_steps=planned_steps,
        updates_per_epoch=updates_per_epoch,
        cu_per_hour=cu_per_hour,
        cu_cap=cu_cap,
        cu_reserve=cu_reserve,
        cu_spent_before=cu_spent_before,
        elapsed_seconds=monitor.elapsed_seconds(),
        stop_reason=stop_reason,
        gpu_name=gpu_name if gpu_name is not None else _gpu_name(),
        probe_updates=probe_updates,
    )
    # Also include disk step in case SIGTERM saved a newer step than the last log_interval
    latest_path = ckpt_dir / "latest"
    if latest_path.exists():
        disk_step = read_training_step(latest_path.resolve())
        if disk_step >= 0:
            summary["latest_ckpt_step"] = disk_step
            summary["end_step"] = max(int(summary["end_step"]), disk_step)
    summary["train_mode"] = train_mode
    summary["ckpt_dir"] = str(ckpt_dir)
    summary["sent_sigterm"] = sent_sigterm
    summary["returncode"] = rc

    F5.write_json_atomic(ckpt_dir / "train_summary.json", summary)
    if probe_updates > 0:
        F5.write_json_atomic(ckpt_dir / "probe_projection.json", summary)

    if drive is not None:
        drive.maybe(now=True, block=True)
        if train_mode == "lora":
            mirrored = mirror_lora_steps_to_drive(ckpt_dir, Path(backup_dir) / "lora_steps")
            summary["mirrored_lora_steps"] = mirrored
            F5.write_json_atomic(ckpt_dir / "train_summary.json", summary)
        for fname in ("train_summary.json", "probe_projection.json", "train_config.yaml"):
            fp = ckpt_dir / fname
            if fp.is_file():
                F5.replace_atomically(fp, Path(backup_dir) / fname)

    return summary


def cmd_train(args) -> int:
    data_dir = Path(args.data).resolve()
    train_manifest = data_dir / "train.jsonl"
    val_manifest = data_dir / "val.jsonl"
    if not train_manifest.is_file():
        raise SystemExit(f"error: train.jsonl not found in {data_dir} — run `prepare` first.")

    ckpt_dir = Path(args.out).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir).resolve() if args.backup_dir else None

    start_mode, start_step = resolve_voxcpm_start_mode(ckpt_dir, backup_dir, resume=args.resume)
    pretrained_dir = resolve_pretrained_model(
        args.init_model,
        local_dir=Path(args.init_model_dir) if args.init_model_dir else None,
    )

    val_arg = val_manifest if (val_manifest.is_file() and _count_jsonl_rows(val_manifest) > 0) else None
    cfg = build_voxcpm_train_yaml(
        pretrained_path=pretrained_dir,
        train_manifest=train_manifest,
        val_manifest=val_arg,
        save_path=ckpt_dir,
        train_mode=args.train_mode,
        hf_model_id=args.hf_model_id or args.init_model,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        max_batch_tokens=args.max_batch_tokens,
        sample_rate=args.sample_rate,
        out_sample_rate=args.out_sample_rate,
        log_interval=args.log_interval,
        valid_interval=args.valid_interval,
        save_interval=args.save_interval,
        num_workers=args.workers,
        preprocessing_num_workers=args.preprocessing_workers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    # During short probe runs, log more frequently while keeping num_iters == max_steps intact
    # so the cosine LR schedule saved into `latest/scheduler.pth` remains exact for full resume.
    if args.probe_updates > 0:
        cfg["log_interval"] = min(int(cfg["log_interval"]), max(1, int(args.probe_updates) // 5))

    yaml_path = write_voxcpm_train_yaml(cfg, ckpt_dir / "train_config.yaml")

    n_train = max(1, _count_jsonl_rows(train_manifest))
    eff_bs = max(1, int(cfg["batch_size"]) * int(cfg["grad_accum_steps"]))
    updates_per_epoch = max(1, n_train // eff_bs)

    voxcpm_py = str(args.voxcpm_python or sys.executable)
    upstream_repo = Path(args.upstream_repo).resolve()
    cmd = [
        voxcpm_py,
        str(Path(__file__).resolve()),
        "_run-upstream-trainer",
        "--upstream-repo",
        str(upstream_repo),
        "--config-path",
        str(yaml_path),
    ]
    print(
        f"[train] mode={args.train_mode} start_mode={start_mode} start_step={start_step} | "
        f"train_rows={n_train} eff_bs={eff_bs} (~{updates_per_epoch} steps/ep) | "
        f"max_steps={cfg['max_steps']} probe={args.probe_updates}",
        flush=True,
    )
    print(f"[train] cmd: {' '.join(cmd)}", flush=True)

    summary = supervise_voxcpm_training(
        cmd=cmd,
        ckpt_dir=ckpt_dir,
        planned_steps=int(cfg["max_steps"]),
        updates_per_epoch=updates_per_epoch,
        start_step=start_step,
        train_mode=args.train_mode,
        backup_dir=backup_dir,
        backup_every_min=args.backup_every,
        cu_cap=args.cu_cap,
        cu_per_hour=args.cu_rate,
        cu_spent_before=args.prior_cu,
        cu_reserve=args.cu_reserve,
        max_minutes=args.max_minutes,
        probe_updates=args.probe_updates,
        sigterm_grace_secs=args.sigterm_grace_secs,
        cwd=REPO_ROOT,
    )
    summary["start_mode"] = start_mode
    summary["init_model"] = str(args.init_model)
    summary["pretrained_dir"] = str(pretrained_dir)
    summary["data_dir"] = str(data_dir)
    F5.write_json_atomic(ckpt_dir / "train_summary.json", summary)
    if args.probe_updates > 0:
        F5.write_json_atomic(ckpt_dir / "probe_projection.json", summary)
        print(f"[probe] {json.dumps(summary, indent=2)}", flush=True)
    else:
        print(f"[train] summary: {json.dumps(summary, indent=2)}", flush=True)
    if backup_dir:
        F5.replace_atomically(ckpt_dir / "train_summary.json", backup_dir / "train_summary.json")
        if args.probe_updates > 0:
            F5.replace_atomically(ckpt_dir / "probe_projection.json", backup_dir / "probe_projection.json")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: sweep (discover/dedup ckpts, batch synth, tone gate, single-load Griot)
# ---------------------------------------------------------------------------
def discover_and_select_voxcpm_checkpoints(
    ckpt_dir: Path | None = None,
    *,
    drive_lora_steps_dir: Path | None = None,
    fallback_backup_dir: Path | None = None,
    extract_dir: Path | None = None,
    max_ckpts: int = 6,
    skip_step_zero: bool = True,
) -> list[dict[str, Any]]:
    """Discover & deduplicate VoxCPM step checkpoints across:
      1. Local `ckpt_dir` (`step_NNNNNNN/` + `latest/`)
      2. Drive `lora_steps/` (`step_NNNNNNN/`)
      3. Fallback `ckpt_backup_{a,b}.tar` (safely extracted into `extract_dir`)

    Skips `step_0000000` by default and selects up to `max_ckpts` evenly spaced steps
    (always preserving earliest and latest).
    """
    candidates: list[dict[str, Any]] = []

    def _scan_dir(root: Path, source_label: str, base_priority: int) -> None:
        if not root.is_dir():
            return
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            is_numbered = bool(_STEP_DIR_RE.match(child.name))
            is_latest = child.name == "latest"
            if not (is_numbered or is_latest):
                continue
            resolved = child.resolve()
            ok_w, mode = _has_weights_in_dir(resolved)
            if not ok_w:
                continue
            step = read_training_step(resolved)
            if step < 0:
                continue
            if skip_step_zero and step == 0:
                continue
            prio = base_priority + (0 if is_numbered else 1)
            candidates.append(
                {
                    "step": int(step),
                    "tag": f"s{int(step)}",
                    "name": f"step_{int(step):07d}" if is_latest else child.name,
                    "path": resolved,
                    "mode": mode,
                    "source": source_label,
                    "is_numbered": is_numbered,
                    "priority": prio,
                    "mtime": resolved.stat().st_mtime,
                }
            )

    if ckpt_dir is not None:
        _scan_dir(Path(ckpt_dir), "local", base_priority=0)
    if drive_lora_steps_dir is not None:
        _scan_dir(Path(drive_lora_steps_dir), "drive_lora_steps", base_priority=2)

    # Also check backup_dir/lora_steps automatically if fallback_backup_dir is provided
    if fallback_backup_dir is not None:
        fb = Path(fallback_backup_dir)
        auto_ls = fb / "lora_steps"
        if auto_ls.is_dir() and (drive_lora_steps_dir is None or auto_ls.resolve() != Path(drive_lora_steps_dir).resolve()):
            _scan_dir(auto_ls, "drive_lora_steps", base_priority=2)

        # Extract valid backup tar(s) if no checkpoints found yet (or to rescue steps only in tar)
        if not candidates and fb.is_dir():
            tars = sorted(
                [fb / n for n in BACKUP_SLOTS if (fb / n).is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for idx, tar_p in enumerate(tars):
                if not is_complete_tar_backup(tar_p):
                    continue
                target_ext = (
                    Path(extract_dir) / f"backup_{idx}"
                    if extract_dir is not None
                    else (fb / f".extracted_backup_{idx}")
                )
                _safe_extract_tar(tar_p, target_ext)
                _scan_dir(target_ext, f"backup_tar:{tar_p.name}", base_priority=4)
                if candidates:
                    break

    if not candidates:
        raise FileNotFoundError(
            f"No valid VoxCPM checkpoints found in ckpt_dir={ckpt_dir}, "
            f"drive_lora_steps_dir={drive_lora_steps_dir}, fallback_backup_dir={fallback_backup_dir}"
        )

    # Deduplicate by integer step (lowest priority number wins, then newest mtime)
    by_step: dict[int, dict[str, Any]] = {}
    for entry in candidates:
        st = entry["step"]
        prev = by_step.get(st)
        if prev is None:
            by_step[st] = entry
        elif entry["priority"] < prev["priority"]:
            by_step[st] = entry
        elif entry["priority"] == prev["priority"] and entry["mtime"] > prev["mtime"]:
            by_step[st] = entry

    ordered = sorted(by_step.values(), key=lambda e: e["step"])
    k = max(1, int(max_ckpts))
    if len(ordered) <= k:
        return ordered
    if k == 1:
        return [ordered[-1]]
    idxs = sorted({int(round(i * (len(ordered) - 1) / (k - 1))) for i in range(k)})
    return [ordered[i] for i in idxs]


def _copy_winning_voxcpm_ckpt(src_ckpt_dir: Path, dst_model_best_dir: Path, mode: str) -> Path:
    """Atomically copy winning VoxCPM checkpoint weights (without optimizer.pth) to `model_best/`."""
    src_ckpt_dir = Path(src_ckpt_dir)
    dst_model_best_dir = Path(dst_model_best_dir)
    if dst_model_best_dir.exists():
        shutil.rmtree(dst_model_best_dir)
    dst_model_best_dir.mkdir(parents=True, exist_ok=True)

    skip_names = {"optimizer.pth", "scheduler.pth"}
    if mode == "lora":
        for fname in LORA_LIGHTWEIGHT_FILES:
            fp = src_ckpt_dir / fname
            if fp.is_file():
                B.copy_file_atomic(fp, dst_model_best_dir / fname)
    else:
        for fp in sorted(src_ckpt_dir.rglob("*")):
            if fp.is_file() and fp.name not in skip_names and not fp.name.endswith(".tmp"):
                rel = fp.relative_to(src_ckpt_dir)
                B.copy_file_atomic(fp, dst_model_best_dir / rel)
    return dst_model_best_dir


def _run_batch_synth_subprocess(voxcpm_python: str, batch_spec: dict[str, Any], spec_path: Path) -> dict[str, Any]:
    out_results_path = Path(batch_spec["out_results_json"])
    if out_results_path.exists():
        out_results_path.unlink()
    F5.write_json_atomic(spec_path, batch_spec)

    cmd = [
        str(voxcpm_python),
        str(SCRIPTS_DIR / "stage3_bakeoff.py"),
        "synth-worker-batch",
        "--batch-spec-json",
        str(spec_path),
    ]
    print(f"[sweep] synth-worker-batch: {' '.join(cmd)}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-8000:]
        raise RuntimeError(f"synth-worker-batch failed (exit {proc.returncode}):\n{err_tail}")
    if not out_results_path.is_file():
        raise RuntimeError(f"synth-worker-batch exited 0 but did not write {out_results_path}")
    return json.loads(out_results_path.read_text(encoding="utf-8"))


def format_voxcpm_sweep_markdown(sweep_summary: dict[str, Any]) -> str:
    """Render ranked `sweep_summary.md` across all checkpoint x ref conditions."""
    lines = [
        "# Stage 3 Round 3 — Multi-Checkpoint VoxCPM Fine-Tune Evaluation Sweep",
        "",
        f"Generated: `{sweep_summary['generated_utc']}` | "
        f"Checkpoints: `{len(sweep_summary['checkpoints_selected'])}` | "
        f"Runs: `{sweep_summary['counts']['ok']}/{sweep_summary['counts']['total']}` | "
        f"Gate PASS: `{sweep_summary['counts']['passed_gate']}`",
        "",
        "| Rank | Run | Ckpt | Step | Ref | `tone_bacc` (mean ± SD) | Median | Trimmed (`gold_L≥3`) | `p` vs bible (`0.5182`) | `p` vs waxal_s4 (`0.4987`) | Gate | Griot CER | Griot WER | RTF | Opt |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|",
    ]
    for r in sweep_summary["runs"]:
        mean_sd = f"{_fmt_val(r.get('tone_bacc_mean'), '.4f')} ± {_fmt_val(r.get('tone_bacc_sd'), '.3f')}"
        verdict = f"**{r.get('gate_verdict', 'FAIL')}**"
        opt_flag = "Y" if r.get("optimize_used") else "N"
        lines.append(
            f"| {r['rank']} | `{r['run_id']}` | `{r['ckpt_name']}` | {r['step']} | `{r['ref_name']}` | "
            f"{mean_sd} | {_fmt_val(r.get('tone_bacc_median'), '.4f')} | "
            f"{_fmt_val(r.get('trimmed_tone_bacc_mean'), '.4f')} | "
            f"{_fmt_val(r.get('wilcoxon_p_vs_bible'), '.4g')} | "
            f"{_fmt_val(r.get('wilcoxon_p_vs_waxal_s4'), '.4g')} | {verdict} | "
            f"{_fmt_val(r.get('cer_pct'), '.2f', '%')} | "
            f"{_fmt_val(r.get('wer_pct'), '.2f', '%')} | "
            f"{_fmt_val(r.get('rtf'), '.3f')} | {opt_flag} |"
        )

    lines.extend(["", "## Winners", ""])
    for key, label in (
        ("best_overall", "Best overall"),
        ("best_bible", "Best `bible` ref (official Stage 3 gate)"),
        ("best_waxal_s4", "Best `waxal_s4` ref"),
        ("best_native_asante", "Best `native_asante` ref"),
    ):
        w = sweep_summary.get(key)
        if w:
            lines.append(
                f"- **{label}**: `{w['run_id']}` (`{w['ckpt_name']}`, step={w['step']}, ref={w['ref_name']}) — "
                f"`tone_bacc={_fmt_val(w['tone_bacc_mean'])}` (median `{_fmt_val(w['tone_bacc_median'])}`, "
                f"trimmed `{_fmt_val(w['trimmed_tone_bacc_mean'])}`), "
                f"`p_bible={_fmt_val(w['wilcoxon_p_vs_bible'], '.4g')}`, "
                f"`p_s4={_fmt_val(w['wilcoxon_p_vs_waxal_s4'], '.4g')}`, "
                f"CER `{_fmt_val(w.get('cer_pct'), '.2f', '%')}`, RTF `{_fmt_val(w.get('rtf'), '.3f')}`, "
                f"Gate: **{w['gate_verdict']}**"
            )

    opt_bm = sweep_summary.get("optimize_benchmark")
    if opt_bm:
        lines.extend(
            [
                "",
                "## Winner `optimize=True` vs `optimize=False` RTF Benchmark",
                "",
                f"- Winner: `{opt_bm.get('run_id')}` ({opt_bm.get('n_clips')} clips)",
                f"- `optimize=True` (`used={opt_bm.get('optimize_true', {}).get('optimize_used')}`): "
                f"RTF `{_fmt_val(opt_bm.get('optimize_true', {}).get('rtf'), '.3f')}`"
                + (
                    f" (fallback: `{opt_bm['optimize_true']['optimize_fallback_error']}`)"
                    if opt_bm.get("optimize_true", {}).get("optimize_fallback_error")
                    else ""
                ),
                f"- `optimize=False`: RTF `{_fmt_val(opt_bm.get('optimize_false', {}).get('rtf'), '.3f')}`",
                f"- Speedup: `{_fmt_val(opt_bm.get('speedup_x'), '.2f', 'x')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Reference Baselines (Same 30 WAXAL Sentences)",
            "",
            "| Reference | `tone_bacc` Mean | Median | Griot CER | Notes |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for b in STAGE3_REFERENCE_BASELINES:
        lines.append(
            f"| `{b['name']}` | {_fmt_val(b.get('tone_bacc_mean'), '.4f')} | "
            f"{_fmt_val(b.get('tone_bacc_median'), '.4f')} | "
            f"{_fmt_val(b.get('cer_pct'), '.2f', '%')} | {b.get('notes', '')} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_voxcpm_sweep(
    *,
    ckpt_dir: Path | None,
    base_model_id: str,
    out_dir: Path,
    refs: dict[str, tuple[Path, str]],
    sentences_path: Path = DEFAULT_SENTENCES,
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    real_parquet: Path | None = None,
    real_dir: Path | None = None,
    drive_lora_steps_dir: Path | None = None,
    fallback_backup_dir: Path | None = None,
    max_ckpts: int = 6,
    skip_step_zero: bool = True,
    voxcpm_python: str | None = None,
    device: str = "cuda",
    cu_per_hour: float = 9.6,
    seed: int = 0,
    optimize: bool = True,
    cfg_value: float = B.VOXCPM_CFG,
    inference_timesteps: int = B.VOXCPM_STEPS,
    lang_tag: str = B.VOXCPM_LANG_TAG,
    use_lang_tag: bool = True,
    workers: int = 2,
    min_tone_bacc: float = 0.60,
    max_p_value: float = 0.05,
    run_griot_asr: bool = True,
    griot_dir: str | None = None,
    asr_device: str | None = None,
    benchmark_optimize: bool = False,
    benchmark_clips: int = 10,
    best_ckpt_out: Path | None = None,
    batch_synth_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    asr_transcribe_fn: Callable[[np.ndarray, dict], str] | None = None,
) -> dict[str, Any]:
    """Run multi-checkpoint VoxCPM sweep across `{waxal_s4, bible, native_asante}`."""
    import stage3_eval_gate as G

    if not refs:
        raise ValueError("At least one reference clip is required for VoxCPM sweep")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ear_dir = out_dir / "ear_test_wavs"
    ear_dir.mkdir(parents=True, exist_ok=True)

    sentences = G.load_sentences(Path(sentences_path))
    selected_ckpts = discover_and_select_voxcpm_checkpoints(
        ckpt_dir=Path(ckpt_dir) if ckpt_dir else None,
        drive_lora_steps_dir=Path(drive_lora_steps_dir) if drive_lora_steps_dir else None,
        fallback_backup_dir=Path(fallback_backup_dir) if fallback_backup_dir else None,
        extract_dir=out_dir / "_extracted_ckpts",
        max_ckpts=max_ckpts,
        skip_step_zero=skip_step_zero,
    )

    # Order refs canonically: waxal_s4, bible, native_asante, then any custom ref
    canonical_order = ("waxal_s4", "bible", "native_asante")
    ordered_ref_names = [r for r in canonical_order if r in refs] + [
        r for r in refs if r not in canonical_order
    ]

    # Build single batch spec so base model loads ONCE and hot-swaps LoRA weights in-place
    batch_runs: list[dict[str, Any]] = []
    run_plan: list[tuple[dict[str, Any], str, str, Path]] = []
    for ck in selected_ckpts:
        for ref_name in ordered_ref_names:
            ref_wav, ref_text = refs[ref_name]
            run_id = f"r3_{ck['tag']}_{ref_name}"
            run_dir = out_dir / "runs" / run_id
            wav_dir = run_dir / "wavs"
            run_entry: dict[str, Any] = {
                "run_id": run_id,
                "ckpt_tag": ck["tag"],
                "ref_name": ref_name,
                "ref_wav": str(Path(ref_wav).resolve()),
                "ref_text": str(ref_text),
                "out_wav_dir": str(wav_dir),
                "params": {
                    "lang_tag": lang_tag,
                    "use_lang_tag": use_lang_tag,
                    "cfg_value": cfg_value,
                    "inference_timesteps": inference_timesteps,
                    "normalize": False,
                },
            }
            if ck["mode"] == "lora":
                run_entry["lora_weights_path"] = str(Path(ck["path"]).resolve())
                run_entry["model_id"] = str(base_model_id)
            else:
                run_entry["lora_weights_path"] = None
                run_entry["model_id"] = str(Path(ck["path"]).resolve())
            batch_runs.append(run_entry)
            run_plan.append((ck, ref_name, run_id, run_dir))

    batch_spec: dict[str, Any] = {
        "base_model_id": str(base_model_id),
        "sentences_path": str(Path(sentences_path).resolve()),
        "device": device,
        "cu_per_hour": float(cu_per_hour),
        "seed": int(seed),
        "optimize": bool(optimize),
        "lang_tag": lang_tag,
        "use_lang_tag": bool(use_lang_tag),
        "cfg_value": float(cfg_value),
        "inference_timesteps": int(inference_timesteps),
        "normalize": False,
        "out_results_json": str(out_dir / "batch_results.json"),
        "runs": batch_runs,
    }
    spec_path = out_dir / "batch_spec.json"
    if batch_synth_fn is not None:
        F5.write_json_atomic(spec_path, batch_spec)
        batch_results = batch_synth_fn(batch_spec)
        if not (out_dir / "batch_results.json").exists():
            F5.write_json_atomic(out_dir / "batch_results.json", batch_results)
    else:
        batch_results = _run_batch_synth_subprocess(
            voxcpm_python or sys.executable,
            batch_spec,
            spec_path,
        )

    synth_metas = dict(batch_results.get("runs") or {})

    # Score tone gate for each run (run_griot_asr=False here; Griot loads ONCE below)
    run_records: list[dict[str, Any]] = []
    run_dirs_by_id: dict[str, Path] = {}
    run_summaries_by_id: dict[str, dict[str, Any]] = {}
    ckpt_by_run_id: dict[str, dict[str, Any]] = {}

    for ck, ref_name, run_id, run_dir in run_plan:
        wav_dir = run_dir / "wavs"
        smeta = synth_metas.get(run_id) or B.read_json_safe(run_dir / "synth_meta.json") or {}
        summary = G.run_eval(
            sentences_path=Path(sentences_path),
            cand_dir=wav_dir,
            out_dir=run_dir,
            baseline_csv=Path(baseline_csv),
            baseline_set=DEFAULT_BASELINE_SET,
            real_parquet=Path(real_parquet) if real_parquet else None,
            real_dir=Path(real_dir) if real_dir else None,
            set_name=run_id,
            min_tone_bacc=min_tone_bacc,
            max_p_value=max_p_value,
            workers=workers,
            synth_meta=smeta,
            run_griot_asr=False,
            ear_test_dir=ear_dir,
            ear_test_name=run_id,
        )
        sb = summary["sidebar"]
        trimmed = sb["trimmed_gold_L_ge_3"]
        p_bible = (
            sb["vs_f5v2_ref_bible"]["paired"]["wilcoxon_p"]
            if sb.get("vs_f5v2_ref_bible")
            else summary["paired"]["wilcoxon_p"]
        )
        p_s4 = (
            sb["vs_f5v2_ref_waxal_s4"]["paired"]["wilcoxon_p"]
            if sb.get("vs_f5v2_ref_waxal_s4")
            else None
        )
        rec = {
            "run_id": run_id,
            "ckpt_path": str(ck["path"]),
            "ckpt_name": ck["name"],
            "ckpt_tag": ck["tag"],
            "ckpt_mode": ck["mode"],
            "step": int(ck["step"]),
            "ref_name": ref_name,
            "n_scored": summary["n_scored"],
            "expected_n": summary["expected_n"],
            "tone_bacc_mean": summary["candidate"]["tone_bacc_mean"],
            "tone_bacc_sd": summary["candidate"]["tone_bacc_sd"],
            "tone_bacc_median": summary["candidate"]["tone_bacc_median"],
            "trimmed_tone_bacc_mean": trimmed["tone_bacc_mean"],
            "trimmed_tone_bacc_median": trimmed["tone_bacc_median"],
            "trimmed_excluded_ks": trimmed["excluded_ks"],
            "unit_r_mean": summary["candidate"].get("unit_r_mean"),
            "frame_r_mean": summary["candidate"].get("frame_r_mean"),
            "wilcoxon_p_vs_bible": p_bible,
            "wilcoxon_p_vs_waxal_s4": p_s4,
            "gate_passed": summary["gate"]["passed"],
            "gate_verdict": summary["gate"]["verdict"],
            "cer_pct": None,
            "wer_pct": None,
            "rtf": smeta.get("rtf"),
            "peak_vram_gb": smeta.get("peak_vram_gb"),
            "optimize_requested": smeta.get("optimize_requested"),
            "optimize_used": smeta.get("optimize_used"),
            "optimize_fallback_error": smeta.get("optimize_fallback_error"),
            "run_dir": str(run_dir),
        }
        run_records.append(rec)
        run_dirs_by_id[run_id] = run_dir
        run_summaries_by_id[run_id] = summary
        ckpt_by_run_id[run_id] = ck

    # Single-load Qlerqly/griot-nano-1 ASR across all runs
    if run_griot_asr and run_records:
        dev_asr = asr_device or device
        griot_model = None
        transcribe_fn = asr_transcribe_fn
        if transcribe_fn is None:
            import compare_asr as ASR

            griot_model = ASR.Griot(griot_dir, dev_asr)

            def _shared_transcribe(wav_16k: np.ndarray, _sent: dict) -> str:
                return griot_model.transcribe(wav_16k, "aka")

            transcribe_fn = _shared_transcribe

        try:
            for rec in run_records:
                run_id = rec["run_id"]
                run_dir = run_dirs_by_id[run_id]
                asr_summary = B.score_asr_griot(
                    sentences=sentences,
                    cand_wav_dir=run_dir / "wavs",
                    cond_out_dir=run_dir,
                    device=dev_asr,
                    griot_dir=griot_dir,
                    transcribe_fn=transcribe_fn,
                )
                rec["cer_pct"] = asr_summary.get("cer_pct")
                rec["wer_pct"] = asr_summary.get("wer_pct")
                summary_obj = run_summaries_by_id[run_id]
                summary_obj["asr_griot"] = asr_summary
                G.write_json_atomic(run_dir / "summary.json", summary_obj)
        finally:
            if griot_model is not None:
                del griot_model
                _free_mem_safe()

    # Rank by tone_bacc_mean desc, tie-break trimmed desc, CER asc, run_id asc
    def _rank_key(r: dict[str, Any]):
        tb = r.get("tone_bacc_mean")
        tb_v = float(tb) if (tb is not None and math.isfinite(float(tb))) else -1.0
        tr = r.get("trimmed_tone_bacc_mean")
        tr_v = float(tr) if (tr is not None and math.isfinite(float(tr))) else -1.0
        cer = r.get("cer_pct")
        cer_v = float(cer) if (cer is not None and math.isfinite(float(cer))) else 1e9
        return (-tb_v, -tr_v, cer_v, r["run_id"])

    ranked = sorted(run_records, key=_rank_key)
    for idx, r in enumerate(ranked, 1):
        r["rank"] = idx

    best_overall = ranked[0] if ranked else None
    best_bible = next((r for r in ranked if r["ref_name"] == "bible"), None)
    best_waxal_s4 = next((r for r in ranked if r["ref_name"] == "waxal_s4"), None)
    best_native = next((r for r in ranked if r["ref_name"] == "native_asante"), None)

    for winner, dirname in (
        (best_bible, "best_bible"),
        (best_waxal_s4, "best_waxal_s4"),
        (best_native, "best_native_asante"),
    ):
        if winner is not None:
            G._copy_winning_run_bundle(run_dirs_by_id[winner["run_id"]], out_dir / dirname)

    # Optional winner optimize=True vs optimize=False RTF benchmark
    opt_benchmark: dict[str, Any] | None = None
    if benchmark_optimize and best_overall is not None:
        win_id = best_overall["run_id"]
        win_ck = ckpt_by_run_id[win_id]
        win_ref_name = best_overall["ref_name"]
        win_ref_wav, win_ref_text = refs[win_ref_name]
        bm_dir = out_dir / "optimize_benchmark"
        bm_dir.mkdir(parents=True, exist_ok=True)
        n_bm = min(len(sentences), int(benchmark_clips)) if int(benchmark_clips) > 0 else len(sentences)
        bm_sents_path = F5.write_json_atomic(bm_dir / "bench_sentences.json", sentences[:n_bm])

        bm_results: dict[str, Any] = {}
        for opt_flag, label in ((True, "optimize_true"), (False, "optimize_false")):
            bm_run_id = f"{win_id}_{label}"
            bm_spec = {
                "base_model_id": str(base_model_id),
                "sentences_path": str(bm_sents_path),
                "device": device,
                "cu_per_hour": float(cu_per_hour),
                "seed": int(seed),
                "optimize": opt_flag,
                "lang_tag": lang_tag,
                "use_lang_tag": bool(use_lang_tag),
                "cfg_value": float(cfg_value),
                "inference_timesteps": int(inference_timesteps),
                "normalize": False,
                "out_results_json": str(bm_dir / f"{label}_results.json"),
                "runs": [
                    {
                        "run_id": bm_run_id,
                        "ckpt_tag": win_ck["tag"],
                        "ref_name": win_ref_name,
                        "ref_wav": str(Path(win_ref_wav).resolve()),
                        "ref_text": str(win_ref_text),
                        "out_wav_dir": str(bm_dir / label / "wavs"),
                        "lora_weights_path": str(Path(win_ck["path"]).resolve())
                        if win_ck["mode"] == "lora"
                        else None,
                        "model_id": str(base_model_id)
                        if win_ck["mode"] == "lora"
                        else str(Path(win_ck["path"]).resolve()),
                    }
                ],
            }
            if batch_synth_fn is not None:
                res = batch_synth_fn(bm_spec)
            else:
                res = _run_batch_synth_subprocess(
                    voxcpm_python or sys.executable,
                    bm_spec,
                    bm_dir / f"{label}_spec.json",
                )
            rmeta = (res.get("runs") or {}).get(bm_run_id) or {}
            bm_results[label] = {
                "optimize_requested": opt_flag,
                "optimize_used": rmeta.get("optimize_used"),
                "optimize_fallback_error": rmeta.get("optimize_fallback_error", ""),
                "rtf": rmeta.get("rtf"),
                "total_synth_secs": rmeta.get("total_synth_secs"),
                "total_audio_secs": rmeta.get("total_audio_secs"),
                "warmup_secs": rmeta.get("warmup_secs"),
                "model_load_secs": rmeta.get("model_load_secs"),
                "peak_vram_gb": rmeta.get("peak_vram_gb"),
            }

        rtf_t = bm_results["optimize_true"].get("rtf")
        rtf_f = bm_results["optimize_false"].get("rtf")
        speedup = (
            round(float(rtf_f) / float(rtf_t), 3)
            if (rtf_t and rtf_f and float(rtf_t) > 0)
            else None
        )
        opt_benchmark = {
            "run_id": win_id,
            "ckpt_name": best_overall["ckpt_name"],
            "ckpt_tag": best_overall["ckpt_tag"],
            "step": best_overall["step"],
            "ref_name": win_ref_name,
            "n_clips": n_bm,
            "optimize_true": bm_results["optimize_true"],
            "optimize_false": bm_results["optimize_false"],
            "speedup_x": speedup,
        }
        G.write_json_atomic(out_dir / "optimize_benchmark.json", opt_benchmark)

    # Copy winning checkpoint -> checkpoints/model_best/ + write best_model_meta.json
    best_model_meta: dict[str, Any] | None = None
    if best_overall is not None:
        best_model_meta = {
            "run_id": best_overall["run_id"],
            "ckpt": best_overall["ckpt_name"],
            "source_ckpt": best_overall["ckpt_path"],
            "ckpt_tag": best_overall["ckpt_tag"],
            "ckpt_mode": best_overall["ckpt_mode"],
            "step": best_overall["step"],
            "base_model_id": str(base_model_id),
            "ref": best_overall["ref_name"],
            "tone_bacc": best_overall["tone_bacc_mean"],
            "tone_bacc_median": best_overall["tone_bacc_median"],
            "trimmed_tone_bacc_mean": best_overall["trimmed_tone_bacc_mean"],
            "wilcoxon_p_vs_bible": best_overall["wilcoxon_p_vs_bible"],
            "wilcoxon_p_vs_waxal_s4": best_overall["wilcoxon_p_vs_waxal_s4"],
            "gate_verdict": best_overall["gate_verdict"],
            "cer_pct": best_overall["cer_pct"],
            "wer_pct": best_overall["wer_pct"],
            "rtf": best_overall["rtf"],
            "optimize_used": best_overall.get("optimize_used"),
        }
        target_best_dir = (
            Path(best_ckpt_out)
            if best_ckpt_out is not None
            else (out_dir / "checkpoints" / "model_best")
        )
        _copy_winning_voxcpm_ckpt(
            Path(best_overall["ckpt_path"]),
            target_best_dir,
            mode=best_overall["ckpt_mode"],
        )
        best_model_meta["saved_model_best_dir"] = str(target_best_dir)
        G.write_json_atomic(target_best_dir / "best_model_meta.json", best_model_meta)
        G.write_json_atomic(out_dir / "best_model_meta.json", best_model_meta)

    sweep_summary: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ckpt_dir": str(ckpt_dir) if ckpt_dir else None,
        "base_model_id": str(base_model_id),
        "refs": ordered_ref_names,
        "batch_meta": {
            "n_model_loads": batch_results.get("n_model_loads"),
            "n_lora_swaps": batch_results.get("n_lora_swaps"),
            "optimize_requested": batch_results.get("optimize_requested"),
            "optimize_used": batch_results.get("optimize_used"),
            "optimize_fallback_error": batch_results.get("optimize_fallback_error", ""),
        },
        "checkpoints_selected": [
            {
                "name": c["name"],
                "path": str(c["path"]),
                "tag": c["tag"],
                "step": int(c["step"]),
                "mode": c["mode"],
                "source": c["source"],
            }
            for c in selected_ckpts
        ],
        "counts": {
            "total": len(ranked),
            "ok": len(ranked),
            "passed_gate": sum(1 for r in ranked if r["gate_passed"]),
        },
        "best_overall": best_overall,
        "best_bible": best_bible,
        "best_waxal_s4": best_waxal_s4,
        "best_native_asante": best_native,
        "best_model_meta": best_model_meta,
        "optimize_benchmark": opt_benchmark,
        "runs": ranked,
    }
    G.write_json_atomic(out_dir / "sweep_summary.json", sweep_summary)
    G.write_text_atomic(out_dir / "sweep_summary.md", format_voxcpm_sweep_markdown(sweep_summary))
    return sweep_summary


def _parse_sweep_refs(args) -> dict[str, tuple[Path, str]]:
    want = [r.strip() for r in str(args.refs).split(",") if r.strip()]
    out: dict[str, tuple[Path, str]] = {}
    spec_map = {
        "waxal_s4": (args.waxal_s4_ref_wav, args.waxal_s4_ref_txt),
        "bible": (args.bible_ref_wav, args.bible_ref_txt),
        "native_asante": (args.native_asante_ref_wav, args.native_asante_ref_txt),
    }
    for rname in want:
        if rname not in spec_map:
            raise ValueError(f"Unsupported VoxCPM sweep ref {rname!r}; expected waxal_s4, bible, native_asante")
        w, tf = spec_map[rname]
        if w and tf and Path(w).is_file() and Path(tf).is_file():
            txt = Path(tf).read_text(encoding="utf-8").strip()
            if txt:
                out[rname] = (Path(w), txt)
    return out


def cmd_sweep(args) -> int:
    refs = _parse_sweep_refs(args)
    if not refs:
        raise SystemExit(
            "error: sweep requires at least one valid ref pair "
            "(--waxal-s4-ref-wav/txt, --bible-ref-wav/txt, --native-asante-ref-wav/txt)"
        )
    device = args.device
    if not device:
        _, has_cuda = B._gpu_info()
        device = "cuda" if has_cuda else "cpu"

    sweep = run_voxcpm_sweep(
        ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None,
        base_model_id=args.base_model,
        out_dir=Path(args.out),
        refs=refs,
        sentences_path=Path(args.sentences),
        baseline_csv=Path(args.baseline_csv),
        real_parquet=Path(args.real_parquet) if args.real_parquet else None,
        real_dir=Path(args.real_dir) if args.real_dir else None,
        drive_lora_steps_dir=Path(args.drive_lora_steps_dir) if args.drive_lora_steps_dir else None,
        fallback_backup_dir=Path(args.fallback_backup_dir) if args.fallback_backup_dir else None,
        max_ckpts=args.max_ckpts,
        skip_step_zero=not args.include_step_zero,
        voxcpm_python=args.voxcpm_python,
        device=device,
        cu_per_hour=args.cu_rate,
        seed=args.seed,
        optimize=args.optimize,
        cfg_value=args.cfg_value,
        inference_timesteps=args.inference_timesteps,
        lang_tag=args.lang_tag,
        use_lang_tag=not args.no_lang_tag,
        workers=args.workers,
        min_tone_bacc=args.min_tone_bacc,
        max_p_value=args.max_p_value,
        run_griot_asr=not args.skip_asr,
        griot_dir=args.griot_dir,
        asr_device=args.asr_device,
        benchmark_optimize=args.benchmark_optimize,
        benchmark_clips=args.benchmark_clips,
        best_ckpt_out=Path(args.best_ckpt_out) if args.best_ckpt_out else None,
    )
    print("\n" + format_voxcpm_sweep_markdown(sweep), flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. prepare
    pp = sub.add_parser("prepare", help="Export clean 16 kHz WAV waxal_twi + VoxCPM JSONLs + tar cache")
    pp.add_argument("--out", required=True, help="Output directory for wavs/, train.jsonl, val.jsonl, stats")
    pp.add_argument("--target-sr", type=int, default=16000)
    pp.add_argument("--audio-format", choices=("wav", "flac"), default="wav")
    pp.add_argument("--lang-tag", default=DEFAULT_LANG_TAG)
    pp.add_argument("--val-per-speaker", type=int, default=30)
    pp.add_argument("--split-seed", type=int, default=42)
    pp.add_argument("--max-chunk-sec", type=float, default=20.0)
    pp.add_argument("--min-chunk-sec", type=float, default=1.0)
    pp.add_argument("--max-ctc-cer", type=float, default=0.45)
    pp.add_argument("--target-rms-dbfs", type=float, default=-24.0)
    pp.add_argument("--align-device", default="auto")
    pp.add_argument("--waxal-twi-files", nargs="*", default=None)
    pp.add_argument("--waxal-aka-test-file", default=None)
    pp.add_argument("--exclude-eval-30", default=None)
    pp.add_argument("--exclude-eval-220", default=None)
    pp.add_argument("--exclude-file", action="append", default=[])
    pp.add_argument("--no-exclude-waxal-test", action="store_true")
    pp.add_argument("--no-leakage-check", action="store_true")
    pp.add_argument("--drop-fante", action="store_true", default=False)
    pp.add_argument("--limit", type=int, default=0)
    pp.add_argument("--cache-tar", default=None, help="Drive .tar cache path (restore on hit, save on miss)")

    # 2. _run-upstream-trainer
    ut = sub.add_parser("_run-upstream-trainer", help="Internal trampoline run inside isolated VoxCPM venv")
    ut.add_argument("--upstream-repo", required=True, help="Path to cloned OpenBMB/VoxCPM@300e4260b5")
    ut.add_argument("--config-path", required=True, help="Path to generated YAML config")

    # 3. train
    tp = sub.add_parser("train", help="Supervise VoxCPM LoRA / full fine-tuning with BudgetMonitor & Drive backups")
    tp.add_argument("--data", required=True, help="Prepared dataset directory containing train.jsonl & val.jsonl")
    tp.add_argument("--out", required=True, help="Local checkpoint directory (saves step_NNNNNNN/ & latest/)")
    tp.add_argument("--upstream-repo", required=True, help="Path to cloned OpenBMB/VoxCPM@300e4260b5")
    tp.add_argument("--voxcpm-python", default=None, help="Python executable inside isolated VoxCPM venv")
    tp.add_argument("--init-model", default=DEFAULT_INIT_MODEL, help="Base model HF ID or local directory")
    tp.add_argument("--init-model-dir", default=None, help="Optional local staging directory for --init-model")
    tp.add_argument("--hf-model-id", default=DEFAULT_INIT_MODEL, help="Base HF model ID written to lora_config.json")
    tp.add_argument("--train-mode", choices=("lora", "full"), default="lora")
    tp.add_argument("--resume", action="store_true", help="Resume from local latest/ or Drive ckpt_backup_{a,b}.tar")
    tp.add_argument("--backup-dir", default=None, help="Drive checkpoints dir for 30-min ckpt_backup_{a,b}.tar")
    tp.add_argument("--backup-every", type=float, default=30.0, help="Minutes between Drive tar backups")
    tp.add_argument("--batch-size", type=int, default=None)
    tp.add_argument("--grad-accum-steps", type=int, default=None)
    tp.add_argument("--max-steps", type=int, default=None)
    tp.add_argument("--lr", type=float, default=None)
    tp.add_argument("--weight-decay", type=float, default=None)
    tp.add_argument("--warmup-steps", type=int, default=None)
    tp.add_argument("--max-grad-norm", type=float, default=None)
    tp.add_argument("--max-batch-tokens", type=int, default=None)
    tp.add_argument("--sample-rate", type=int, default=None)
    tp.add_argument("--out-sample-rate", type=int, default=None)
    tp.add_argument("--log-interval", type=int, default=None)
    tp.add_argument("--valid-interval", type=int, default=None)
    tp.add_argument("--save-interval", type=int, default=None)
    tp.add_argument("--lora-r", type=int, default=None)
    tp.add_argument("--lora-alpha", type=int, default=None)
    tp.add_argument("--lora-dropout", type=float, default=None)
    tp.add_argument("--workers", type=int, default=None)
    tp.add_argument("--preprocessing-workers", type=int, default=None)
    tp.add_argument("--probe-updates", type=int, default=0, help="Stop after N updates & write probe_projection.json")
    tp.add_argument("--cu-cap", type=float, default=25.0)
    tp.add_argument("--cu-reserve", type=float, default=6.0)
    tp.add_argument("--cu-rate", "--cu-per-hour", dest="cu_rate", type=float, default=9.6)
    tp.add_argument("--prior-cu", "--cu-spent-before", dest="prior_cu", type=float, default=0.0)
    tp.add_argument("--max-minutes", type=float, default=0.0)
    tp.add_argument("--sigterm-grace-secs", type=float, default=180.0)

    # 4. sweep
    sp = sub.add_parser("sweep", help="Multi-checkpoint VoxCPM sweep across {waxal_s4, bible, native_asante}")
    sp.add_argument("--ckpt-dir", default=None, help="Local training checkpoint dir (step_NNNNNNN/ & latest/)")
    sp.add_argument("--drive-lora-steps-dir", default=None, help="Optional Drive lora_steps/ directory")
    sp.add_argument("--fallback-backup-dir", default=None, help="Optional Drive backup dir (ckpt_backup_{a,b}.tar)")
    sp.add_argument("--base-model", default=DEFAULT_INIT_MODEL, help="Local dir or HF ID of base ghana-tts-72k")
    sp.add_argument("--out", required=True, help="Local output directory for sweep results")
    sp.add_argument("--voxcpm-python", default=None, help="Python executable inside isolated VoxCPM venv")
    sp.add_argument("--max-ckpts", type=int, default=6)
    sp.add_argument("--include-step-zero", action="store_true", help="Include step_0000000 (skipped by default)")
    sp.add_argument("--refs", default="waxal_s4,bible,native_asante")
    sp.add_argument("--waxal-s4-ref-wav", default=None)
    sp.add_argument("--waxal-s4-ref-txt", default=None)
    sp.add_argument("--bible-ref-wav", default=None)
    sp.add_argument("--bible-ref-txt", default=None)
    sp.add_argument("--native-asante-ref-wav", default=None)
    sp.add_argument("--native-asante-ref-txt", default=None)
    sp.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    sp.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV))
    sp.add_argument("--real-parquet", default=None)
    sp.add_argument("--real-dir", default=None)
    sp.add_argument("--device", default=None)
    sp.add_argument("--cu-rate", "--cu-per-hour", dest="cu_rate", type=float, default=9.6)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=True)
    sp.add_argument("--cfg-value", type=float, default=B.VOXCPM_CFG)
    sp.add_argument("--inference-timesteps", type=int, default=B.VOXCPM_STEPS)
    sp.add_argument("--lang-tag", default=B.VOXCPM_LANG_TAG)
    sp.add_argument("--no-lang-tag", action="store_true")
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--min-tone-bacc", type=float, default=0.60)
    sp.add_argument("--max-p-value", type=float, default=0.05)
    sp.add_argument("--skip-asr", action="store_true")
    sp.add_argument("--griot-dir", default=None)
    sp.add_argument("--asr-device", default=None)
    sp.add_argument("--benchmark-optimize", action="store_true", help="Benchmark winner optimize=True vs False RTF")
    sp.add_argument("--benchmark-clips", type=int, default=10)
    sp.add_argument("--best-ckpt-out", default=None, help="Output directory for winning model_best/ checkpoint")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "_run-upstream-trainer":
        return cmd_run_upstream_trainer(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "sweep":
        return cmd_sweep(args)
    raise SystemExit(f"error: unknown command {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
