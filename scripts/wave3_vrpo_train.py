#!/usr/bin/env python3
"""Stage 3 Wave 3 Step 3.2b — VRPO-Style Masked-ELBO APO-zero + Real-Twi V3 Anchor Trainer.

Implements the bug-proof `k2-fsa/OmniVoice@e3c7218c3b` Stage 3.2b contrastive alignment
trainer with:
  1. `extract-ckpt-from-tar`:
     Safe, streaming, selective extraction of a single checkpoint subdirectory (e.g.
     `checkpoint-200`) from a multi-checkpoint rotating backup `.tar` without unpacking
     other checkpoints. Enforces path-traversal & symlink rejection, atomic staging, and
     mandatory `--expected-sha256` verification of `model.safetensors`.
  2. `train-vrpo`:
     - Plain `omnivoice.models.omnivoice.OmniVoice` (`train=True`, `fp32` master weights,
       `bf16` autocast, `attn_implementation="sdpa"`, explicit 4D bidirectional
       `attention_mask [B, 1, L, L]`, `labels=None`).
     - LLM-only PEFT LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.0`, `bias="none"`,
       `target_modules=r"llm\\..*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"`)
       with zero-extra-VRAM `pi_ref` via `torch.no_grad()` + `peft_model.disable_adapter()`.
     - VRPO Antithetic Shared-Mask ELBO (`arXiv:2505.19223`): stratified `t_k = (k + u_k)/n_t`
       clamped to `[0.05, 0.95]` (`n_t=4`), non-empty `(8, T)` binary masks generated ONCE and
       shared identically between `pi_theta` and `pi_ref`, with OmniVoice `[8,8,6,6,4,4,2,2]`
       active-codebook-weighted length-normalized masked NLL (`B = -nll`).
     - `APO-zero` (`arXiv:2610.25292`, `arXiv:2408.06266`):
         delta_w = B_theta(y_w) - B_ref(y_w),  delta_l = B_theta(y_l) - B_ref(y_l)
         u_pos = beta * delta_w,               u_neg = beta * delta_l
         L_apo = pair_weight * (1 - sigmoid(u_pos) + sigmoid(u_neg))
       with default calibrated `beta=2.0` for length-normalized ELBO scale.
     - Real-Twi V3 `lambda_nll` Anchor (`--lambda-nll 0.20`): reads 4-column `data_v3_2cl.lst`
       WebDataset shards (`<id>.npy` + companion `txts_v3_2cl/shard-*.jsonl`) with exact
       OmniVoice conditioning (`drop_cond_ratio=0.1`, `language_ratio=0.8`,
       `prompt_ratio_range=(0.0, 0.3)`).
     - Clean wrapper-stripped standalone OmniVoice checkpoint export inside
       `peft_model.merge_adapter() ... finally: peft_model.unmerge_adapter()`, SHA-256
       verification (`sha256 != base_sha256`), resumable `adapter_ckpt/step-XXX/` state,
       streaming `vrpo_train_metrics.jsonl`, `--drive-sync-dir`, `--max-wall-seconds`, and
       `vrpo_train_summary.json`.

All heavy ML imports (`torch`, `peft`, `omnivoice`, `safetensors`, `transformers`) are
strictly lazy so CPU unit tests run cleanly without GPU packages installed.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
import time
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants: OmniVoice@e3c7218c3b & Stage 3.2b Calibrated Defaults
# ---------------------------------------------------------------------------
HIGGS_NUM_CODEBOOKS: int = 8
HIGGS_VOCAB_SIZE: int = 1025
HIGGS_AUDIO_MASK_ID: int = 1024
HIGGS_VOCAB_MAX_VALID: int = 1023
HIGGS_FRAME_RATE: float = 25.0

CODEBOOK_WEIGHTS_RAW: tuple[float, ...] = (8.0, 8.0, 6.0, 6.0, 4.0, 4.0, 2.0, 2.0)
CODEBOOK_WEIGHTS_NORM: tuple[float, ...] = tuple(
    w / sum(CODEBOOK_WEIGHTS_RAW) for w in CODEBOOK_WEIGHTS_RAW
)


def parse_codebook_weights(
    raw: str | Sequence[float] | np.ndarray | None,
) -> tuple[float, ...]:
    """Parse and normalize 8 positive finite Higgs codebook weights to sum to 1.0."""
    if raw is None:
        return CODEBOOK_WEIGHTS_NORM

    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != HIGGS_NUM_CODEBOOKS or any(not p for p in parts):
            raise ValueError(
                f"codebook_weights must be {HIGGS_NUM_CODEBOOKS} comma-separated positive floats, got {raw!r}"
            )
        vals: list[float] = []
        for p in parts:
            try:
                v = float(p)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid float in codebook_weights {raw!r}: {p!r}"
                ) from exc
            vals.append(v)
    else:
        raw_list = list(raw)
        if len(raw_list) != HIGGS_NUM_CODEBOOKS:
            raise ValueError(
                f"codebook_weights must have exactly {HIGGS_NUM_CODEBOOKS} values, got {len(raw_list)}"
            )
        vals = []
        for item in raw_list:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f"Boolean value not allowed in codebook_weights: {item!r}")
            vals.append(float(item))

    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError(
            f"All {HIGGS_NUM_CODEBOOKS} codebook_weights must be finite and > 0, got {vals!r}"
        )
    total = float(sum(vals))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"codebook_weights sum must be finite and > 0, got {total!r}")
    return tuple(v / total for v in vals)

OMNIVOICE_LANG_ID: str = "twi-asante"
OMNIVOICE_LORA_TARGET_REGEX: str = (
    r"llm\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)

FORBIDDEN_ANCHOR_JSONL_KEYS: frozenset[str] = frozenset(
    {
        "clean_start_token_idx",
        "instruct",
        "text_pinyin",
    }
)
DOT_FREE_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]+$")
SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
ADAPTER_STEP_RE: re.Pattern[str] = re.compile(r"^step-(\d+)$")

# Calibrated Stage 3.2b VRPO defaults
DEFAULT_N_T: int = 4
DEFAULT_T_MIN: float = 0.05
DEFAULT_T_MAX: float = 0.95
DEFAULT_BETA: float = 2.0
DEFAULT_LAMBDA_NLL: float = 0.20
DEFAULT_LORA_R: int = 16
DEFAULT_LORA_ALPHA: int = 32
DEFAULT_LORA_DROPOUT: float = 0.0
DEFAULT_LR: float = 2e-5
DEFAULT_WEIGHT_DECAY: float = 0.01
DEFAULT_WARMUP_RATIO: float = 0.10
DEFAULT_STEPS: int = 300
DEFAULT_SAVE_STEPS: int = 100
DEFAULT_GRAD_ACCUM: int = 4
DEFAULT_MAX_GRAD_NORM: float = 1.0
DEFAULT_MIXED_PRECISION: str = "bf16"
DEFAULT_SEED: int = 42
DEFAULT_ANCHOR_DROP_COND_RATIO: float = 0.10
DEFAULT_ANCHOR_LANGUAGE_RATIO: float = 0.80
DEFAULT_ANCHOR_PROMPT_RATIO_MAX: float = 0.30

BASE_CKPT_SKIP_PREFIXES: tuple[str, ...] = (
    "optimizer",
    "scheduler",
    "random_states",
    "adapter_",
    "trainer_state",
    "trainer_meta",
    "rng_state",
)
PEFT_FORBIDDEN_KEY_FRAGMENTS: tuple[str, ...] = (
    ".lora_A.",
    ".lora_B.",
    ".lora_embedding_A.",
    ".lora_embedding_B.",
    ".lora_magnitude_vector.",
    ".base_layer.",
    ".modules_to_save.",
    ".original_module.",
    "base_model.model.",
)


# ---------------------------------------------------------------------------
# General Helpers (Atomic I/O, SHA-256, RNG Serialization, LR Schedule)
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path | str, chunk_size: int = 4 * 1024 * 1024) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_sha256(value: str, *, label: str = "sha256") -> str:
    norm = str(value or "").strip().lower()
    if not SHA256_HEX_RE.fullmatch(norm):
        raise ValueError(f"Invalid {label} (expected 64 lowercase hex chars): {value!r}")
    return norm


def write_text_atomic(path: Path | str, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return p


def write_json_atomic(path: Path | str, obj: Any) -> Path:
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return write_text_atomic(path, text)


def append_jsonl_line(path: Path | str, row: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _truncate_metrics_jsonl_to_step(path: Path, max_step: int) -> None:
    if not path.is_file():
        return
    kept: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        step_val = int(obj.get("step", 0))
        if 1 <= step_val <= int(max_step):
            kept.append(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    write_text_atomic(path, ("\n".join(kept) + "\n") if kept else "")


def _load_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, Mapping):
            rows.append(dict(obj))
    return rows


def compute_calibration_health(
    rows: Sequence[Mapping[str, Any]],
    *,
    beta: float = DEFAULT_BETA,
    lambda_nll: float = DEFAULT_LAMBDA_NLL,
    window: int = 100,
) -> dict[str, Any]:
    """Summarize APO-zero calibration health from recorded metrics rows (last up to `window` steps vs initial)."""
    if not rows:
        return {
            "n_rows": 0,
            "initial_loss_apo": None,
            "mean_loss_apo_last100": None,
            "loss_apo_drop_pct": None,
            "mean_win_acc_last100": None,
            "mean_chosen_delta_pos_last100": None,
            "mean_margin_last100": None,
            "mean_beta_margin_last100": None,
            "mean_loss_anchor_weighted_last100": None,
        }

    tail = list(rows[-int(window) :]) if int(window) > 0 else list(rows)
    initial_loss_apo = float(rows[0]["loss_apo"])
    mean_loss_apo = float(np.mean([float(r["loss_apo"]) for r in tail]))
    if abs(initial_loss_apo) > 1e-12:
        loss_apo_drop_pct = ((initial_loss_apo - mean_loss_apo) / initial_loss_apo) * 100.0
    else:
        loss_apo_drop_pct = 0.0

    mean_win_acc = float(np.mean([float(r["win_acc"]) for r in tail]))
    mean_chosen_pos = float(np.mean([float(r["chosen_delta_pos_frac"]) for r in tail]))
    mean_margin = float(np.mean([float(r["margin_mean"]) for r in tail]))
    mean_beta_margin = float(
        np.mean(
            [
                float(r["beta_margin_mean"])
                if "beta_margin_mean" in r and r["beta_margin_mean"] is not None
                else float(beta) * float(r["margin_mean"])
                for r in tail
            ]
        )
    )
    mean_loss_anchor_weighted = float(
        np.mean(
            [
                float(r["loss_anchor_weighted"])
                if "loss_anchor_weighted" in r and r["loss_anchor_weighted"] is not None
                else float(lambda_nll) * float(r["loss_anchor"])
                for r in tail
            ]
        )
    )

    return {
        "n_rows": int(len(rows)),
        "initial_loss_apo": round(initial_loss_apo, 6),
        "mean_loss_apo_last100": round(mean_loss_apo, 6),
        "loss_apo_drop_pct": round(loss_apo_drop_pct, 4),
        "mean_win_acc_last100": round(mean_win_acc, 6),
        "mean_chosen_delta_pos_last100": round(mean_chosen_pos, 6),
        "mean_margin_last100": round(mean_margin, 6),
        "mean_beta_margin_last100": round(mean_beta_margin, 6),
        "mean_loss_anchor_weighted_last100": round(mean_loss_anchor_weighted, 6),
    }


def _serialize_np_rng_state(rng: np.random.Generator) -> dict[str, Any]:
    st = rng.bit_generator.state
    inner = st.get("state", {})
    return {
        "bit_generator": st["bit_generator"],
        "state": {k: int(v) for k, v in inner.items()},
        "has_uint32": int(st.get("has_uint32", 0)),
        "uinteger": int(st.get("uinteger", 0)),
    }


def _restore_np_rng_state(payload: Mapping[str, Any]) -> np.random.Generator:
    bg_name = str(payload.get("bit_generator", "PCG64"))
    if bg_name != "PCG64":
        raise ValueError(f"Unsupported numpy bit_generator in resume state: {bg_name!r}")
    bg = np.random.PCG64()
    bg.state = {
        "bit_generator": "PCG64",
        "state": {k: int(v) for k, v in payload["state"].items()},
        "has_uint32": int(payload.get("has_uint32", 0)),
        "uinteger": int(payload.get("uinteger", 0)),
    }
    return np.random.Generator(bg)


def _serialize_py_rng_state(rng: random.Random) -> list[Any]:
    version, internal, gauss = rng.getstate()
    return [int(version), [int(x) for x in internal], gauss]


def _restore_py_rng_state(payload: Sequence[Any]) -> random.Random:
    rng = random.Random()
    rng.setstate((int(payload[0]), tuple(int(x) for x in payload[1]), payload[2]))
    return rng


def compute_cosine_warmup_lr(
    step_idx_0based: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = DEFAULT_WARMUP_RATIO,
    min_lr_ratio: float = 0.0,
) -> float:
    """Exact cosine decay with linear warmup (step 0 gets base_lr / warmup_steps)."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if base_lr <= 0.0:
        raise ValueError(f"base_lr must be > 0, got {base_lr}")
    if not (0.0 <= warmup_ratio < 1.0):
        raise ValueError(f"warmup_ratio must be in [0.0, 1.0), got {warmup_ratio}")

    step = max(0, min(int(step_idx_0based), int(total_steps) - 1))
    warmup_steps = int(round(total_steps * warmup_ratio))
    if warmup_ratio > 0.0 and total_steps > 1:
        warmup_steps = max(1, min(warmup_steps, total_steps - 1))
    else:
        warmup_steps = 0

    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr) * float(step + 1) / float(warmup_steps)

    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine)


def combine_text_omnivoice(text: str, ref_text: str | None = None) -> str:
    """Matches `omnivoice.models.omnivoice._combine_text` exactly."""
    t = str(text or "").strip()
    rt = str(ref_text or "").strip()
    if rt:
        return f"{rt} {t}".strip()
    return t


# ---------------------------------------------------------------------------
# 1. Safe Selective Backup Tar Checkpoint Extractor (`extract-ckpt-from-tar`)
# ---------------------------------------------------------------------------
def _norm_tar_rel_path(name: str) -> str:
    s = name.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.rstrip("/")


def _validate_tar_member_safe(mem: tarfile.TarInfo, *, check_links_and_type: bool) -> str:
    raw = str(mem.name or "")
    if not raw:
        raise ValueError("Empty tar member name")
    if "\x00" in raw:
        raise ValueError(f"NUL byte in tar member name: {raw!r}")
    if raw.startswith("/") or raw.startswith("\\") or os.path.isabs(raw):
        raise ValueError(f"Unsafe absolute path in tar: {raw!r}")
    if re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"Unsafe drive-prefixed path in tar: {raw!r}")
    norm_slashes = raw.replace("\\", "/")
    raw_parts = [p for p in norm_slashes.split("/") if p not in ("", ".")]
    if ".." in raw_parts:
        raise ValueError(f"Unsafe path traversal (`..`) in tar member: {raw!r}")
    if check_links_and_type:
        if mem.issym() or mem.islnk():
            raise ValueError(f"Unsafe symlink/hardlink in tar: {raw!r}")
        if not (mem.isfile() or mem.isdir()):
            raise ValueError(f"Unsafe non-file/dir member in tar: {raw!r}")
    return _norm_tar_rel_path(raw)


def _match_member_to_prefix(
    mem_norm: str,
    prefix_norm: str,
) -> tuple[str | None, str | None]:
    """Return `(matched_root, relative_subpath)` if `mem_norm` belongs under `prefix_norm`."""
    if not mem_norm or not prefix_norm:
        return None, None
    if mem_norm == prefix_norm:
        return prefix_norm, ""
    if mem_norm.startswith(prefix_norm + "/"):
        return prefix_norm, mem_norm[len(prefix_norm) + 1 :]
    if "/" not in prefix_norm:
        parts = mem_norm.split("/")
        for idx, part in enumerate(parts):
            if part == prefix_norm:
                matched_root = "/".join(parts[: idx + 1])
                rel = "/".join(parts[idx + 1 :])
                return matched_root, rel
    return None, None


def _should_skip_extracted_rel(rel: str, *, include_optimizer_state: bool) -> bool:
    if not rel:
        return True
    name = Path(rel).name
    if name.endswith(".tmp") or ".tmp." in name:
        return True
    if not include_optimizer_state:
        lower_rel = rel.lower()
        for pat in ("optimizer", "scheduler", "random_states", "rng_state"):
            if lower_rel.startswith(pat) or f"/{pat}" in lower_rel:
                return True
    return False


def extract_ckpt_from_tar(
    *,
    tar_path: Path | str,
    member_prefix: str,
    out_dir: Path | str,
    expected_sha256: str,
    include_optimizer_state: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Selectively extract one checkpoint subdir from a rotating backup tar, atomically.

    Streams sequentially over the tar so multi-checkpoint 22 GB backup archives never unpack
    unrelated checkpoints or buffer full archives in memory. Rejects path traversal and
    symlinks/hardlinks/devices, and requires `model.safetensors` to match `expected_sha256`.
    """
    tar_p = Path(tar_path)
    if not tar_p.is_file():
        raise FileNotFoundError(f"Backup tar not found: {tar_p}")

    prefix_norm = _norm_tar_rel_path(str(member_prefix or "").strip())
    if not prefix_norm or ".." in prefix_norm.split("/") or prefix_norm.startswith("/"):
        raise ValueError(f"Invalid member_prefix: {member_prefix!r}")

    exp_sha = normalize_sha256(expected_sha256, label="expected_sha256")
    out_p = Path(out_dir).resolve()

    # Idempotent fast-path if destination already contains verified model.safetensors
    existing_weights = out_p / "model.safetensors"
    if existing_weights.is_file() and not overwrite:
        existing_sha = sha256_file(existing_weights)
        if existing_sha == exp_sha:
            return {
                "status": "already_present_verified",
                "tar_path": tar_p.resolve().as_posix(),
                "member_prefix": prefix_norm,
                "matched_root": prefix_norm,
                "out_dir": out_p.as_posix(),
                "model_safetensors_sha256": existing_sha,
                "extracted_files": [],
                "skipped_files": [],
                "bytes_extracted": 0,
            }
        raise FileExistsError(
            f"out_dir already exists with different model.safetensors sha256 "
            f"({existing_sha} != {exp_sha}); pass overwrite=True to replace: {out_p}"
        )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_p.parent / f".{out_p.name}.extract_tmp.{os.getpid()}.{time.time_ns()}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    matched_root: str | None = None
    extracted_files: list[str] = []
    skipped_files: list[str] = []
    bytes_extracted = 0
    weights_sha256: str | None = None

    try:
        with tarfile.open(str(tar_p), "r:*") as tf:
            for mem in tf:
                # Reject absolute paths & `..` traversal globally across the archive
                mem_norm = _validate_tar_member_safe(mem, check_links_and_type=False)
                root_hit, rel = _match_member_to_prefix(mem_norm, prefix_norm)
                if root_hit is None:
                    # Also reject symlinks/hardlinks whose target or name tries to spoof the prefix
                    continue

                # Strict symlink/hardlink/device rejection for matched prefix members
                _validate_tar_member_safe(mem, check_links_and_type=True)

                if matched_root is None:
                    matched_root = root_hit
                elif matched_root != root_hit:
                    raise ValueError(
                        f"Ambiguous member_prefix {prefix_norm!r}: matched both "
                        f"{matched_root!r} and {root_hit!r}"
                    )

                if not rel:
                    continue

                if _should_skip_extracted_rel(rel, include_optimizer_state=include_optimizer_state):
                    skipped_files.append(rel)
                    continue

                target = (staging_dir / rel).resolve()
                staging_resolved = staging_dir.resolve()
                try:
                    target.relative_to(staging_resolved)
                except ValueError as exc:
                    raise ValueError(
                        f"Tar member resolves outside staging directory: {mem.name!r}"
                    ) from exc

                if mem.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(mem)
                if src is None:
                    raise ValueError(f"Could not read regular tar member: {mem.name!r}")

                hasher = hashlib.sha256() if rel == "model.safetensors" else None
                with src, open(target, "wb") as dst:
                    while True:
                        buf = src.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
                        bytes_extracted += len(buf)
                        if hasher is not None:
                            hasher.update(buf)
                    dst.flush()
                    os.fsync(dst.fileno())

                extracted_files.append(rel)
                if hasher is not None:
                    weights_sha256 = hasher.hexdigest()

        if matched_root is None or not extracted_files:
            raise FileNotFoundError(
                f"No files matched member_prefix {prefix_norm!r} in {tar_p}"
            )
        if weights_sha256 is None:
            raise FileNotFoundError(
                f"Extracted member_prefix {prefix_norm!r} is missing required 'model.safetensors'"
            )
        if weights_sha256 != exp_sha:
            raise ValueError(
                f"model.safetensors SHA-256 mismatch for {prefix_norm!r}: "
                f"got {weights_sha256}, expected {exp_sha}"
            )

        # Atomic commit to out_p
        if not out_p.exists():
            os.replace(staging_dir, out_p)
        else:
            # Replace contents atomically if out_p already exists (empty dir or overwrite=True)
            is_empty = not any(out_p.iterdir())
            if not is_empty and not overwrite:
                raise FileExistsError(
                    f"out_dir already exists and is non-empty (pass overwrite=True): {out_p}"
                )
            backup_old: Path | None = None
            try:
                if is_empty:
                    out_p.rmdir()
                    os.replace(staging_dir, out_p)
                else:
                    backup_old = out_p.parent / f".{out_p.name}.old.{os.getpid()}.{time.time_ns()}"
                    os.replace(out_p, backup_old)
                    os.replace(staging_dir, out_p)
                    shutil.rmtree(backup_old, ignore_errors=True)
                    backup_old = None
            except Exception:
                if backup_old is not None and backup_old.exists() and not out_p.exists():
                    os.replace(backup_old, out_p)
                raise

        return {
            "status": "extracted_verified",
            "tar_path": tar_p.resolve().as_posix(),
            "member_prefix": prefix_norm,
            "matched_root": matched_root,
            "out_dir": out_p.as_posix(),
            "model_safetensors_sha256": weights_sha256,
            "extracted_files": sorted(extracted_files),
            "skipped_files": sorted(skipped_files),
            "bytes_extracted": int(bytes_extracted),
        }
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. VRPO Antithetic Masks, Codebook-Weighted ELBO, and APO-zero Math
# ---------------------------------------------------------------------------
def sample_vrpo_antithetic_masks(
    rng: np.random.Generator,
    *,
    n_t: int,
    t_w: int,
    t_l: int,
    num_codebooks: int = HIGGS_NUM_CODEBOOKS,
    t_min: float = DEFAULT_T_MIN,
    t_max: float = DEFAULT_T_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample VRPO stratified timesteps `t_k` and shared non-empty binary masks.

    Returns:
      t_values: float64 `[n_t]`, stratified `t_k = clip((k + u_k) / n_t, t_min, t_max)`
      masks_w:  bool `[n_t, C, t_w]`, each `(C, t_w)` mask guaranteed non-empty
      masks_l:  bool `[n_t, C, t_l]`, each `(C, t_l)` mask guaranteed non-empty

    The exact same `(masks_w, masks_l)` are passed to BOTH `pi_theta` and `pi_ref`.
    """
    if not (1 <= int(n_t) <= 8):
        raise ValueError(f"n_t must be in [1, 8], got {n_t}")
    if int(t_w) < 1 or int(t_l) < 1:
        raise ValueError(f"t_w and t_l must be >= 1, got t_w={t_w}, t_l={t_l}")
    if int(num_codebooks) < 1:
        raise ValueError(f"num_codebooks must be >= 1, got {num_codebooks}")
    if not (0.0 < float(t_min) <= float(t_max) < 1.0):
        raise ValueError(f"Require 0 < t_min <= t_max < 1, got [{t_min}, {t_max}]")

    k_idx = np.arange(int(n_t), dtype=np.float64)
    u = rng.uniform(0.0, 1.0, size=int(n_t))
    t_values = np.clip((k_idx + u) / float(n_t), float(t_min), float(t_max))

    masks_w = np.zeros((int(n_t), int(num_codebooks), int(t_w)), dtype=np.bool_)
    masks_l = np.zeros((int(n_t), int(num_codebooks), int(t_l)), dtype=np.bool_)

    for k in range(int(n_t)):
        tk = float(t_values[k])
        mw = rng.random((int(num_codebooks), int(t_w))) < tk
        if not bool(mw.any()):
            c0 = int(rng.integers(0, int(num_codebooks)))
            f0 = int(rng.integers(0, int(t_w)))
            mw[c0, f0] = True
        masks_w[k] = mw

        ml = rng.random((int(num_codebooks), int(t_l))) < tk
        if not bool(ml.any()):
            c1 = int(rng.integers(0, int(num_codebooks)))
            f1 = int(rng.integers(0, int(t_l)))
            ml[c1, f1] = True
        masks_l[k] = ml

    return t_values, masks_w, masks_l


def sample_anchor_mask(
    rng: np.random.Generator,
    *,
    target_len: int,
    num_codebooks: int = HIGGS_NUM_CODEBOOKS,
    mask_ratio_min: float = 0.0,
    mask_ratio_max: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Sample OmniVoice-style random mask ratio in `[min, max]` with non-empty guarantee."""
    if int(target_len) < 1:
        raise ValueError(f"target_len must be >= 1, got {target_len}")
    ratio = float(rng.uniform(float(mask_ratio_min), float(mask_ratio_max)))
    mask = rng.random((int(num_codebooks), int(target_len))) < ratio
    if not bool(mask.any()):
        c0 = int(rng.integers(0, int(num_codebooks)))
        f0 = int(rng.integers(0, int(target_len)))
        mask[c0, f0] = True
    return ratio, mask.astype(np.bool_, copy=False)


def compute_per_sample_masked_nll_np(
    logits: np.ndarray,
    clean_ids: np.ndarray,
    mask: np.ndarray,
    codebook_weights: Sequence[float] | np.ndarray = CODEBOOK_WEIGHTS_NORM,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy exact per-sample active-codebook-weighted length-normalized masked NLL.

    Args:
      logits:    `[B, C, L, V]` float
      clean_ids: `[B, C, L]` int (valid tokens in `[0, V-2]` where `mask` is True)
      mask:      `[B, C, L]` bool (True ONLY at masked target-audio positions)
      codebook_weights: `[C]` positive weights (renormalized over active codebooks)

    Returns:
      per_sample_nll: float64 `[B]`
      counts:         int64 `[B, C]`
    """
    logits_f = np.asarray(logits, dtype=np.float64)
    clean_i = np.asarray(clean_ids, dtype=np.int64)
    mask_b = np.asarray(mask, dtype=np.bool_)
    if logits_f.ndim != 4:
        raise ValueError(f"Expected logits [B, C, L, V], got {logits_f.shape}")
    B, C, L, V = logits_f.shape
    if clean_i.shape != (B, C, L) or mask_b.shape != (B, C, L):
        raise ValueError(
            f"Shape mismatch: logits={logits_f.shape}, clean_ids={clean_i.shape}, mask={mask_b.shape}"
        )

    counts = mask_b.sum(axis=-1, dtype=np.int64)  # [B, C]
    if np.any(counts.sum(axis=-1) == 0):
        raise ValueError("Empty mask for one or more samples; non-empty mask is required.")

    if bool(mask_b.any()):
        masked_targets = clean_i[mask_b]
        if int(masked_targets.min()) < 0 or int(masked_targets.max()) >= V:
            raise ValueError(
                f"Target token out of range [0, {V - 1}]: min={masked_targets.min()}, max={masked_targets.max()}"
            )

    safe_targets = np.where(mask_b, clean_i, 0)
    max_logit = np.max(logits_f, axis=-1, keepdims=True)
    shifted = logits_f - max_logit
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1)) + max_logit[..., 0]
    target_logit = np.take_along_axis(logits_f, safe_targets[..., None], axis=-1)[..., 0]
    token_nll = log_sum_exp - target_logit  # [B, C, L]

    per_cb_nll = (token_nll * mask_b).sum(axis=-1) / np.maximum(counts, 1)  # [B, C]
    w = np.asarray(codebook_weights, dtype=np.float64)
    if w.shape != (C,):
        raise ValueError(f"Expected codebook_weights of shape ({C},), got {w.shape}")
    active_w = w[None, :] * (counts > 0).astype(np.float64)
    per_sample_nll = (per_cb_nll * active_w).sum(axis=-1) / np.maximum(
        active_w.sum(axis=-1), 1e-12
    )
    return per_sample_nll, counts


def compute_per_sample_masked_nll_torch(
    logits: Any,
    clean_ids: Any,
    mask: Any,
    codebook_weights: Any,
) -> tuple[Any, Any]:
    """PyTorch exact per-sample active-codebook-weighted length-normalized masked NLL."""
    import torch
    import torch.nn.functional as F

    logits_f32 = logits.float()
    B, C, L, V = logits_f32.shape
    mask_bool = mask.to(device=logits_f32.device, dtype=torch.bool)
    clean_dev = clean_ids.to(device=logits_f32.device, dtype=torch.long)
    safe_targets = torch.where(mask_bool, clean_dev, torch.zeros_like(clean_dev))

    counts = mask_bool.sum(dim=-1)  # [B, C]
    if bool((counts.sum(dim=-1) == 0).any().item()):
        raise ValueError("Empty mask for one or more samples; non-empty mask is required.")

    token_nll = F.cross_entropy(
        logits_f32.reshape(-1, V),
        safe_targets.reshape(-1),
        reduction="none",
    ).reshape(B, C, L)

    per_cb_nll = (token_nll * mask_bool).sum(dim=-1) / counts.clamp_min(1)
    if isinstance(codebook_weights, torch.Tensor):
        w = codebook_weights.to(device=logits_f32.device, dtype=torch.float32)
    else:
        w = torch.tensor(list(codebook_weights), device=logits_f32.device, dtype=torch.float32)
    active_w = w.unsqueeze(0) * (counts > 0).float()
    per_sample_nll = (per_cb_nll * active_w).sum(dim=-1) / active_w.sum(dim=-1).clamp_min(1e-12)
    return per_sample_nll, counts


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(
        arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(arr, -500.0, 500.0))),
        np.exp(np.clip(arr, -500.0, 500.0)) / (1.0 + np.exp(np.clip(arr, -500.0, 500.0))),
    )


def compute_apo_zero_loss_np(
    b_theta_w: np.ndarray | float,
    b_ref_w: np.ndarray | float,
    b_theta_l: np.ndarray | float,
    b_ref_l: np.ndarray | float,
    *,
    beta: float = DEFAULT_BETA,
    pair_weight: np.ndarray | float = 1.0,
) -> dict[str, np.ndarray | float]:
    """Compute APO-zero loss, metrics, and exact analytical gradients wrt B_theta_w / B_theta_l.

    `L_apo = pair_weight * (1 - sigmoid(beta * delta_w) + sigmoid(beta * delta_l))`
    where `delta_w = B_theta(y_w) - B_ref(y_w)` and `delta_l = B_theta(y_l) - B_ref(y_l)`.
    Minimizing `L_apo` strictly pushes `B_theta(y_w)` UP (`dL/dB_w < 0`) and `B_theta(y_l)`
    DOWN (`dL/dB_l > 0`).
    """
    if float(beta) <= 0.0 or not math.isfinite(float(beta)):
        raise ValueError(f"beta must be positive finite, got {beta}")

    btw = np.asarray(b_theta_w, dtype=np.float64)
    brw = np.asarray(b_ref_w, dtype=np.float64)
    btl = np.asarray(b_theta_l, dtype=np.float64)
    brl = np.asarray(b_ref_l, dtype=np.float64)
    pw = np.asarray(pair_weight, dtype=np.float64)
    if np.any(pw <= 0.0) or not bool(np.all(np.isfinite(pw))):
        raise ValueError("pair_weight must be strictly positive finite")

    delta_w = btw - brw
    delta_l = btl - brl
    u_pos = float(beta) * delta_w
    u_neg = float(beta) * delta_l
    sig_pos = _sigmoid_np(u_pos)
    sig_neg = _sigmoid_np(u_neg)

    loss_per_pair = pw * (1.0 - sig_pos + sig_neg)
    d_loss_d_bw = -pw * float(beta) * sig_pos * (1.0 - sig_pos)
    d_loss_d_bl = +pw * float(beta) * sig_neg * (1.0 - sig_neg)

    return {
        "loss": float(np.mean(loss_per_pair)),
        "loss_per_pair": loss_per_pair,
        "delta_w": delta_w,
        "delta_l": delta_l,
        "margin": delta_w - delta_l,
        "u_pos": u_pos,
        "u_neg": u_neg,
        "win_acc": float(np.mean(delta_w > delta_l)),
        "chosen_delta_pos_frac": float(np.mean(delta_w > 0.0)),
        "d_loss_d_bw": d_loss_d_bw,
        "d_loss_d_bl": d_loss_d_bl,
    }


def compute_apo_zero_loss_torch(
    b_theta_w: Any,
    b_ref_w: Any,
    b_theta_l: Any,
    b_ref_l: Any,
    *,
    beta: float = DEFAULT_BETA,
    pair_weight: Any = 1.0,
) -> dict[str, Any]:
    """PyTorch APO-zero loss matching `compute_apo_zero_loss_np` verbatim."""
    import torch

    if float(beta) <= 0.0 or not math.isfinite(float(beta)):
        raise ValueError(f"beta must be positive finite, got {beta}")

    delta_w = b_theta_w - b_ref_w.detach()
    delta_l = b_theta_l - b_ref_l.detach()
    u_pos = float(beta) * delta_w
    u_neg = float(beta) * delta_l
    pw = (
        pair_weight.to(device=delta_w.device, dtype=delta_w.dtype)
        if isinstance(pair_weight, torch.Tensor)
        else torch.as_tensor(pair_weight, device=delta_w.device, dtype=delta_w.dtype)
    )
    loss_per_pair = pw * (1.0 - torch.sigmoid(u_pos) + torch.sigmoid(u_neg))
    return {
        "loss": loss_per_pair.mean(),
        "loss_per_pair": loss_per_pair,
        "delta_w": delta_w,
        "delta_l": delta_l,
        "margin": delta_w - delta_l,
        "u_pos": u_pos,
        "u_neg": u_neg,
        "win_acc": (delta_w > delta_l).float().mean(),
        "chosen_delta_pos_frac": (delta_w > 0.0).float().mean(),
    }


# ---------------------------------------------------------------------------
# 3. Clean PEFT State-Dict Unwrapping (Verified Against `huggingface/peft`)
# ---------------------------------------------------------------------------
def extract_clean_merged_state_dict_from_raw(
    raw_state_dict: Mapping[str, Any],
    *,
    active_adapter: str = "default",
    expected_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Strip PEFT `LoraLinear` & `ModulesToSaveWrapper` artifacts from a merged state dict.

    Must be called while `peft_model.merge_adapter()` is active (and followed by
    `peft_model.unmerge_adapter()` in a `finally:` block). Handles:
      - Dropping `*.lora_A.*`, `*.lora_B.*`, `*.lora_embedding_*`, `*.lora_magnitude_vector.*`
      - Replacing `*.base_layer.<param>` -> `*.<param>`
      - Promoting `*.modules_to_save.<active_adapter>.<param>` -> `*.<param>` and dropping
        `*.original_module.<param>` + non-active adapters
      - Stripping leading `base_model.model.` if present
    """
    clean: dict[str, Any] = {}
    mts_marker = f".modules_to_save.{active_adapter}."

    for orig_key, val in raw_state_dict.items():
        key = str(orig_key)
        if key.startswith("base_model.model."):
            key = key[len("base_model.model.") :]

        # Drop LoRA adapter-only tensors
        if any(
            frag in key
            for frag in (
                ".lora_A.",
                ".lora_B.",
                ".lora_embedding_A.",
                ".lora_embedding_B.",
                ".lora_magnitude_vector.",
            )
        ) or key.endswith((".lora_A", ".lora_B")):
            continue

        # Handle ModulesToSaveWrapper
        if ".original_module." in key:
            continue
        if ".modules_to_save." in key:
            if mts_marker not in key:
                continue
            key = key.replace(mts_marker, ".")

        # Unwrap LoraLinear / BaseTunerLayer base_layer
        if ".base_layer." in key:
            key = key.replace(".base_layer.", ".")

        if key in clean:
            raise ValueError(f"Duplicate unwrapped state_dict key collision: {key!r}")
        clean[key] = val

    # Strict validation: zero PEFT wrapper fragments may survive
    bad_keys = [
        k for k in clean if any(frag in k for frag in PEFT_FORBIDDEN_KEY_FRAGMENTS)
    ]
    if bad_keys:
        raise AssertionError(
            f"Unwrapped state_dict still contains PEFT-prefixed keys: {bad_keys[:5]}"
        )

    if expected_keys is not None:
        got_keys = set(clean.keys())
        missing = sorted(expected_keys - got_keys)
        extra = sorted(got_keys - expected_keys)
        if missing or extra:
            raise AssertionError(
                f"Merged state_dict key mismatch vs base checkpoint: "
                f"missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})"
            )

    return clean


def copy_base_checkpoint_sidecars(
    base_ckpt: Path | str,
    out_dir: Path | str,
) -> list[str]:
    """Copy non-weight OmniVoice config/tokenizer sidecar files from `base_ckpt` to `out_dir`."""
    src_root = Path(base_ckpt)
    dst_root = Path(out_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for item in sorted(src_root.iterdir()):
        if not item.is_file():
            continue
        name = item.name
        if name == "model.safetensors" or name.endswith(".safetensors") or name.endswith(".bin"):
            continue
        if name.endswith(".tmp") or ".tmp." in name:
            continue
        if any(name.lower().startswith(p) for p in BASE_CKPT_SKIP_PREFIXES):
            continue
        dst = dst_root / name
        tmp = dst.with_name(f".{name}.tmp.{os.getpid()}.{time.time_ns()}")
        try:
            shutil.copy2(item, tmp)
            os.replace(tmp, dst)
            copied.append(name)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return copied


# ---------------------------------------------------------------------------
# 4. Data Loaders: Stage 3.2a VRPO Pair Shards, Refs, and Real-Twi V3 Anchor Shards
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VRPOPairRecord:
    pair_id: str
    prompt_id: str
    text: str
    language_id: str
    ref_id: str
    ref_text: str | None
    pair_category: str
    pair_weight: float
    w_tokens: np.ndarray  # int16/int64 (8, T_w) in [0, 1023]
    l_tokens: np.ndarray  # int16/int64 (8, T_l) in [0, 1023]
    ref_tokens: np.ndarray | None = None  # optional (8, T_ref) in [0, 1023]


@dataclass(frozen=True)
class AnchorRecord:
    sample_id: str
    text: str
    language_id: str
    tokens: np.ndarray  # int16/int64 (8, T) in [0, 1023]


def _validate_higgs_token_array(arr: np.ndarray, *, label: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2 or int(a.shape[0]) != HIGGS_NUM_CODEBOOKS or int(a.shape[1]) < 1:
        raise ValueError(f"{label}: expected shape (8, T>=1), got {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{label}: expected integer dtype, got {a.dtype}")
    mn = int(a.min())
    mx = int(a.max())
    if mn < 0 or mx > HIGGS_VOCAB_MAX_VALID:
        raise ValueError(
            f"{label}: token values out of valid Higgs range [0, {HIGGS_VOCAB_MAX_VALID}]: "
            f"min={mn}, max={mx}"
        )
    return np.ascontiguousarray(a, dtype=np.int16)


def _load_refs_catalog(
    refs_manifest: Path | str | None = None,
    ref_tokens_dir: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load optional `ref_id -> {ref_text, ref_tokens_path, ref_audio, ref_tokens}` map."""
    catalog: dict[str, dict[str, Any]] = {}

    if refs_manifest is not None:
        mp = Path(refs_manifest)
        if not mp.is_file():
            raise FileNotFoundError(f"refs_manifest not found: {mp}")
        raw_text = mp.read_text(encoding="utf-8").strip()
        rows: list[tuple[str, Mapping[str, Any]]] = []
        if raw_text.startswith("{"):
            parsed = json.loads(raw_text)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("refs"), Mapping):
                for rid, val in parsed["refs"].items():
                    if isinstance(val, Mapping):
                        rows.append((str(rid), val))
            elif isinstance(parsed, Mapping) and isinstance(parsed.get("refs"), list):
                for val in parsed["refs"]:
                    if isinstance(val, Mapping):
                        rid = str(val.get("ref_id") or val.get("id") or "").strip()
                        if rid:
                            rows.append((rid, val))
            elif isinstance(parsed, Mapping):
                for rid, val in parsed.items():
                    if isinstance(val, Mapping):
                        rows.append((str(rid), val))
        elif raw_text.startswith("["):
            for val in json.loads(raw_text):
                if isinstance(val, Mapping):
                    rid = str(val.get("ref_id") or val.get("id") or "").strip()
                    if rid:
                        rows.append((rid, val))
        else:
            for line in raw_text.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                val = json.loads(line_s)
                if isinstance(val, Mapping):
                    rid = str(val.get("ref_id") or val.get("id") or "").strip()
                    if rid:
                        rows.append((rid, val))

        for rid, val in rows:
            entry = catalog.setdefault(rid, {})
            rtxt = val.get("ref_text") or val.get("toned_text") or val.get("text")
            if rtxt:
                entry["ref_text"] = str(rtxt).strip()
            for key in ("ref_tokens_path", "tokens_path", "token_path"):
                if val.get(key):
                    p = Path(str(val[key]))
                    if not p.is_file() and (mp.parent / str(val[key])).is_file():
                        p = (mp.parent / str(val[key])).resolve()
                    entry["ref_tokens_path"] = p.as_posix()
                    break
            for key in ("ref_audio", "ref_wav", "audio_path", "wav_path", "path"):
                if val.get(key):
                    p = Path(str(val[key]))
                    if not p.is_file() and (mp.parent / str(val[key])).is_file():
                        p = (mp.parent / str(val[key])).resolve()
                    entry["ref_audio"] = p.as_posix()
                    break
            entry["preprocess_prompt"] = bool(val.get("preprocess_prompt", True))

    if ref_tokens_dir is not None:
        rdir = Path(ref_tokens_dir)
        if not rdir.is_dir():
            raise FileNotFoundError(f"ref_tokens_dir not found: {rdir}")
        for npy_p in sorted(rdir.glob("*.npy")):
            rid = npy_p.stem
            entry = catalog.setdefault(rid, {})
            entry.setdefault("ref_tokens_path", npy_p.resolve().as_posix())

    # Eagerly load any available .npy ref tokens
    for rid, entry in catalog.items():
        tp = entry.get("ref_tokens_path")
        if tp and Path(tp).is_file():
            arr = np.load(tp, allow_pickle=False)
            entry["ref_tokens"] = _validate_higgs_token_array(arr, label=f"ref_tokens:{rid}")

    return catalog


def _resolve_pair_tar_paths(
    *,
    pair_lst: Path | str | None = None,
    pair_shards_dir: Path | str | None = None,
) -> list[Path]:
    tars: list[Path] = []
    lst_p: Path | None = None
    if pair_lst is not None:
        lst_p = Path(pair_lst)
        if not lst_p.is_file():
            raise FileNotFoundError(f"pair_lst not found: {lst_p}")
    elif pair_shards_dir is not None:
        d = Path(pair_shards_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"pair_shards_dir not found: {d}")
        cand_lst = d / "vrpo_pairs.lst"
        if cand_lst.is_file():
            lst_p = cand_lst
        else:
            tars = sorted(d.glob("vrpo_pairs_*.tar")) or sorted(d.glob("*.tar"))
            if not tars:
                raise FileNotFoundError(f"No .tar pair shards found in {d}")
            return [t.resolve() for t in tars]
    else:
        raise ValueError("Provide either --pair-lst or --pair-shards-dir")

    assert lst_p is not None
    for lineno, raw in enumerate(lst_p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        first_col = line.split()[0]
        cand = Path(first_col)
        if not cand.is_file():
            alt = lst_p.parent / Path(first_col).name
            if alt.is_file():
                cand = alt
            elif (lst_p.parent / first_col).is_file():
                cand = lst_p.parent / first_col
        if not cand.is_file():
            raise FileNotFoundError(
                f"{lst_p} line {lineno}: pair shard tar not found: {first_col!r}"
            )
        tars.append(cand.resolve())
    if not tars:
        raise ValueError(f"Empty pair_lst: {lst_p}")
    return tars


def load_vrpo_pair_shards(
    *,
    pair_lst: Path | str | None = None,
    pair_shards_dir: Path | str | None = None,
    refs_catalog: Mapping[str, Mapping[str, Any]] | None = None,
    strict: bool = True,
) -> tuple[list[VRPOPairRecord], dict[str, Any]]:
    """Read Stage 3.2a packed pair `.tar` shards (`{pair_id}.json`, `.w.npy`, `.l.npy`)."""
    tar_paths = _resolve_pair_tar_paths(pair_lst=pair_lst, pair_shards_dir=pair_shards_dir)
    records: list[VRPOPairRecord] = []
    seen_ids: set[str] = set()
    skipped = 0
    category_counts: dict[str, int] = {}

    for tar_p in tar_paths:
        grouped: dict[str, dict[str, bytes]] = {}
        with tarfile.open(str(tar_p), "r:*") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                name = Path(mem.name).name
                src = tf.extractfile(mem)
                if src is None:
                    continue
                payload = src.read()
                if name.endswith(".w.npy"):
                    pid = name[: -len(".w.npy")]
                    grouped.setdefault(pid, {})["w"] = payload
                elif name.endswith(".l.npy"):
                    pid = name[: -len(".l.npy")]
                    grouped.setdefault(pid, {})["l"] = payload
                elif name.endswith(".json"):
                    pid = name[: -len(".json")]
                    grouped.setdefault(pid, {})["json"] = payload
                elif strict:
                    raise ValueError(f"{tar_p.name}: unexpected pair tar member {name!r}")

        for pid in sorted(grouped.keys()):
            parts = grouped[pid]
            if not ({"json", "w", "l"} <= set(parts.keys())):
                msg = f"{tar_p.name}[{pid}]: incomplete pair members (got {sorted(parts.keys())})"
                if strict:
                    raise ValueError(msg)
                skipped += 1
                continue

            if pid in seen_ids:
                msg = f"{tar_p.name}[{pid}]: duplicate pair_id"
                if strict:
                    raise ValueError(msg)
                skipped += 1
                continue

            meta = json.loads(parts["json"].decode("utf-8"))
            w_arr = _validate_higgs_token_array(
                np.load(io.BytesIO(parts["w"]), allow_pickle=False),
                label=f"{tar_p.name}[{pid}].w",
            )
            l_arr = _validate_higgs_token_array(
                np.load(io.BytesIO(parts["l"]), allow_pickle=False),
                label=f"{tar_p.name}[{pid}].l",
            )
            if w_arr.shape == l_arr.shape and np.array_equal(w_arr, l_arr):
                msg = f"{tar_p.name}[{pid}]: degenerate identical winner and loser tokens"
                if strict:
                    raise ValueError(msg)
                skipped += 1
                continue

            text = str(meta.get("text") or "").strip()
            if not text:
                msg = f"{tar_p.name}[{pid}]: empty text"
                if strict:
                    raise ValueError(msg)
                skipped += 1
                continue

            pair_weight = float(meta.get("pair_weight", 1.0))
            if not math.isfinite(pair_weight) or pair_weight <= 0.0:
                raise ValueError(f"{tar_p.name}[{pid}]: invalid pair_weight {pair_weight!r}")

            ref_id = str(meta.get("ref_id") or "").strip()
            ref_info = (refs_catalog or {}).get(ref_id, {})
            ref_text_raw = meta.get("ref_text") or ref_info.get("ref_text")
            ref_text = str(ref_text_raw).strip() if ref_text_raw else None
            ref_tokens = ref_info.get("ref_tokens")

            cat = str(meta.get("pair_category") or "unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1
            seen_ids.add(pid)
            records.append(
                VRPOPairRecord(
                    pair_id=str(meta.get("pair_id") or pid),
                    prompt_id=str(meta.get("prompt_id") or pid),
                    text=text,
                    language_id=str(meta.get("language_id") or OMNIVOICE_LANG_ID),
                    ref_id=ref_id,
                    ref_text=ref_text,
                    pair_category=cat,
                    pair_weight=pair_weight,
                    w_tokens=w_arr,
                    l_tokens=l_arr,
                    ref_tokens=ref_tokens,
                )
            )

    if not records:
        raise ValueError(f"Loaded 0 valid VRPO pairs from {len(tar_paths)} shard(s)")

    stats = {
        "num_shards": len(tar_paths),
        "num_pairs": len(records),
        "skipped": skipped,
        "category_counts": dict(sorted(category_counts.items())),
        "mean_w_frames": round(float(np.mean([r.w_tokens.shape[1] for r in records])), 2),
        "mean_l_frames": round(float(np.mean([r.l_tokens.shape[1] for r in records])), 2),
        "refs_with_audio_tokens": int(sum(1 for r in records if r.ref_tokens is not None)),
    }
    return records, stats


def _resolve_anchor_lst_path(
    *,
    anchor_lst: Path | str | None = None,
    anchor_shards_dir: Path | str | None = None,
) -> Path:
    if anchor_lst is not None:
        p = Path(anchor_lst)
        if not p.is_file():
            raise FileNotFoundError(f"anchor_lst not found: {p}")
        return p.resolve()
    if anchor_shards_dir is not None:
        d = Path(anchor_shards_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"anchor_shards_dir not found: {d}")
        for rel in (
            "data_v3_2cl.lst",
            "train/data_v3_2cl.lst",
            "data.lst",
            "train/data.lst",
        ):
            cand = d / rel
            if cand.is_file():
                return cand.resolve()
        raise FileNotFoundError(
            f"Could not find data_v3_2cl.lst or data.lst under anchor_shards_dir: {d}"
        )
    raise ValueError("Provide either --anchor-lst or --anchor-shards-dir when lambda_nll > 0")


def _parse_anchor_data_lst(lst_path: Path) -> list[tuple[Path, Path, int, float]]:
    """Parse 4-col OmniVoice `data_v3_2cl.lst` with portable mount-root fallback."""
    entries: list[tuple[Path, Path, int, float]] = []
    for lineno, raw in enumerate(lst_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(
                f"{lst_path} line {lineno}: expected 4 columns (<tar> <jsonl> <count> <secs>), got {len(parts)}"
            )
        tar_raw, jsonl_raw, cnt_s, secs_s = parts
        cnt = int(cnt_s)
        secs = float(secs_s)

        def _find_tar(s: str) -> Path:
            for cand in (
                Path(s),
                lst_path.parent / s,
                lst_path.parent / "audios" / Path(s).name,
                lst_path.parent / Path(s).parent.name / Path(s).name,
            ):
                if cand.is_file():
                    return cand.resolve()
            raise FileNotFoundError(f"{lst_path} line {lineno}: anchor tar not found: {s!r}")

        def _find_jsonl(s: str) -> Path:
            for cand in (
                Path(s),
                lst_path.parent / s,
                lst_path.parent / Path(s).parent.name / Path(s).name,
                lst_path.parent / "txts_v3_2cl" / Path(s).name,
                lst_path.parent / "txts" / Path(s).name,
            ):
                if cand.is_file():
                    return cand.resolve()
            raise FileNotFoundError(f"{lst_path} line {lineno}: anchor jsonl not found: {s!r}")

        entries.append((_find_tar(tar_raw), _find_jsonl(jsonl_raw), cnt, secs))
    if not entries:
        raise ValueError(f"Empty anchor data_lst: {lst_path}")
    return entries


def load_real_v3_anchor_shards(
    *,
    anchor_lst: Path | str | None = None,
    anchor_shards_dir: Path | str | None = None,
    max_samples: int | None = None,
) -> tuple[list[AnchorRecord], dict[str, Any]]:
    """Load Real-Twi V3 WebDataset anchor shards (`<id>.npy` + companion `txts_v3_2cl/*.jsonl`)."""
    lst_p = _resolve_anchor_lst_path(anchor_lst=anchor_lst, anchor_shards_dir=anchor_shards_dir)
    shard_entries = _parse_anchor_data_lst(lst_p)
    records: list[AnchorRecord] = []
    seen_ids: set[str] = set()

    for tar_p, jsonl_p, _cnt, _secs in shard_entries:
        meta_by_id: dict[str, dict[str, Any]] = {}
        for lineno, raw in enumerate(jsonl_p.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            forb = sorted(FORBIDDEN_ANCHOR_JSONL_KEYS & set(row.keys()))
            if forb:
                raise ValueError(
                    f"{jsonl_p.name} line {lineno}: forbidden OmniVoice processor keys: {forb}"
                )
            sid = str(row.get("id") or "").strip()
            if not sid or not DOT_FREE_ID_RE.fullmatch(sid):
                raise ValueError(f"{jsonl_p.name} line {lineno}: invalid dot-free id {sid!r}")
            meta_by_id[sid] = row

        with tarfile.open(str(tar_p), "r:*") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                name = Path(mem.name).name
                if not name.endswith(".npy"):
                    continue
                sid = name[: -len(".npy")]
                row = meta_by_id.get(sid)
                if row is None or sid in seen_ids:
                    continue
                src = tf.extractfile(mem)
                if src is None:
                    continue
                arr = _validate_higgs_token_array(
                    np.load(io.BytesIO(src.read()), allow_pickle=False),
                    label=f"{tar_p.name}[{sid}]",
                )
                txt = str(row.get("text") or "").strip()
                if not txt:
                    continue
                seen_ids.add(sid)
                records.append(
                    AnchorRecord(
                        sample_id=sid,
                        text=txt,
                        language_id=str(row.get("language_id") or OMNIVOICE_LANG_ID),
                        tokens=arr,
                    )
                )
                if max_samples is not None and len(records) >= int(max_samples):
                    break
        if max_samples is not None and len(records) >= int(max_samples):
            break

    if not records:
        raise ValueError(f"Loaded 0 valid Real-Twi V3 anchor samples from {lst_p}")

    stats = {
        "anchor_lst": lst_p.as_posix(),
        "num_shards": len(shard_entries),
        "num_samples": len(records),
        "mean_frames": round(float(np.mean([r.tokens.shape[1] for r in records])), 2),
    }
    return records, stats


# ---------------------------------------------------------------------------
# 5. Sequence Packing & Backend Protocol (Torch OmniVoice + Injectable Test Backend)
# ---------------------------------------------------------------------------
class VRPOBackend(Protocol):
    base_sha256: str
    trainable_params: int
    total_params: int

    def verify_step0_identity(
        self,
        pair: VRPOPairRecord,
        masks_w: np.ndarray,
        masks_l: np.ndarray,
    ) -> float: ...

    def forward_backward_pair(
        self,
        pair: VRPOPairRecord,
        masks_w: np.ndarray,
        masks_l: np.ndarray,
        *,
        beta: float,
        grad_scale: float,
    ) -> dict[str, float]: ...

    def forward_backward_anchor(
        self,
        anchor: AnchorRecord,
        *,
        drop_cond: bool,
        lang_id: str,
        prompt_length: int,
        mask: np.ndarray,
        lambda_nll: float,
        grad_scale: float,
    ) -> float: ...

    def optimizer_step(
        self,
        *,
        lr: float,
        max_grad_norm: float,
    ) -> tuple[float, float]: ...

    def export_merged_checkpoint(
        self,
        out_dir: Path,
        *,
        base_ckpt: Path,
    ) -> dict[str, Any]: ...

    def save_adapter_state(self, adapter_dir: Path) -> None: ...

    def load_adapter_state(self, adapter_dir: Path) -> None: ...


class TorchOmniVoiceBackend:
    """Production 1x Colab A100-40GB backend for `k2-fsa/OmniVoice@e3c7218c3b`."""

    def __init__(
        self,
        *,
        base_ckpt: Path,
        expected_base_sha256: str | None,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        modules_to_save: list[str] | None,
        attn_implementation: str,
        lr: float,
        weight_decay: float,
        mixed_precision: str,
        export_dtype: str,
        gradient_checkpointing: bool,
        seed: int,
        refs_catalog: dict[str, dict[str, Any]] | None = None,
        encode_refs_if_needed: bool = True,
        codebook_weights: str | Sequence[float] | np.ndarray | None = None,
    ) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from safetensors import safe_open
        from transformers import AutoTokenizer
        from omnivoice.models.omnivoice import (
            OmniVoice,
            _combine_text,
            _tokenize_with_nonverbal_tags,
        )

        self._torch = torch
        self._combine_text = _combine_text
        self._tokenize_with_nonverbal_tags = _tokenize_with_nonverbal_tags
        self.mixed_precision = str(mixed_precision)
        self.export_dtype = str(export_dtype)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        base_weights_path = base_ckpt / "model.safetensors"
        if not base_weights_path.is_file():
            raise FileNotFoundError(f"Base checkpoint missing model.safetensors: {base_ckpt}")
        self.base_sha256 = sha256_file(base_weights_path)
        if expected_base_sha256 is not None:
            exp = normalize_sha256(expected_base_sha256, label="expected_base_sha256")
            if self.base_sha256 != exp:
                raise ValueError(
                    f"Base checkpoint SHA-256 mismatch: got {self.base_sha256}, expected {exp}"
                )

        # Inspect base checkpoint key set & floating dtype for exact export verification
        self._base_weight_keys: set[str] = set()
        self._base_float_dtype = torch.float32
        with safe_open(str(base_weights_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if not k.startswith("audio_tokenizer."):
                    self._base_weight_keys.add(k)
            for k in sf.keys():
                t = sf.get_tensor(k)
                if t.is_floating_point():
                    self._base_float_dtype = t.dtype
                    break

        # Optionally encode any reference audio WAVs that lack pre-extracted .npy tokens
        if refs_catalog and encode_refs_if_needed:
            self._maybe_encode_missing_refs(base_ckpt, refs_catalog)

        # Load plain OmniVoice with train=True (skips HiggsAudioV2TokenizerModel ~1.5 GB VRAM)
        try:
            base_model = OmniVoice.from_pretrained(
                str(base_ckpt),
                train=True,
                dtype=torch.float32,
                attn_implementation=str(attn_implementation),
            )
        except TypeError:
            base_model = OmniVoice.from_pretrained(
                str(base_ckpt),
                train=True,
                torch_dtype=torch.float32,
                attn_implementation=str(attn_implementation),
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(base_ckpt))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.pad_token_id = int(self.tokenizer.pad_token_id)

        if gradient_checkpointing and hasattr(base_model.llm, "gradient_checkpointing_enable"):
            try:
                base_model.llm.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                base_model.llm.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                try:
                    base_model.enable_input_require_grads()
                except NotImplementedError:
                    if hasattr(base_model.llm, "enable_input_require_grads"):
                        base_model.llm.enable_input_require_grads()
            elif hasattr(base_model.llm, "enable_input_require_grads"):
                base_model.llm.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            bias="none",
            target_modules=OMNIVOICE_LORA_TARGET_REGEX,
            modules_to_save=list(modules_to_save) if modules_to_save else None,
        )
        self.peft_model = get_peft_model(base_model, lora_cfg)
        self.peft_model.to(self.device)
        # Keep model in eval() mode (matches RAWD-TTS & omnivoice-vrpo-spec §3.2):
        # LoRA params retain requires_grad=True while eliminating dropout variance between pi_theta & pi_ref.
        self.peft_model.eval()

        self._trainable_param_list = [
            p for p in self.peft_model.parameters() if p.requires_grad
        ]
        if not self._trainable_param_list:
            raise RuntimeError("No trainable parameters found after PEFT LoRA wrapping")
        self.trainable_params = int(sum(p.numel() for p in self._trainable_param_list))
        self.total_params = int(sum(p.numel() for p in self.peft_model.parameters()))

        self.optimizer = torch.optim.AdamW(
            self._trainable_param_list,
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
        cb_weights = parse_codebook_weights(codebook_weights)
        self.codebook_weights = torch.tensor(
            list(cb_weights), dtype=torch.float32, device=self.device
        )

    def _maybe_encode_missing_refs(
        self,
        base_ckpt: Path,
        refs_catalog: dict[str, dict[str, Any]],
    ) -> None:
        missing = [
            (rid, info)
            for rid, info in refs_catalog.items()
            if info.get("ref_tokens") is None and info.get("ref_audio") and Path(info["ref_audio"]).is_file()
        ]
        if not missing:
            return
        import torch
        from omnivoice.models.omnivoice import OmniVoice

        try:
            tmp_model = OmniVoice.from_pretrained(str(base_ckpt), train=False, dtype=torch.float32)
        except TypeError:
            tmp_model = OmniVoice.from_pretrained(str(base_ckpt), train=False, torch_dtype=torch.float32)

        audio_tok = getattr(tmp_model, "audio_tokenizer", None)
        if audio_tok is None:
            del tmp_model
            raise RuntimeError(
                "OmniVoice loaded with train=False has no audio_tokenizer; cannot encode missing refs"
            )
        audio_tok = audio_tok.to(self.device).eval()
        tmp_model.audio_tokenizer = audio_tok
        try:
            vcp_sig = inspect.signature(tmp_model.create_voice_clone_prompt)
            supports_preprocess = "preprocess_prompt" in vcp_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in vcp_sig.parameters.values()
            )
            with torch.inference_mode():
                for rid, info in missing:
                    vcp_kw: dict[str, Any] = {
                        "ref_audio": str(info["ref_audio"]),
                        "ref_text": info.get("ref_text"),
                    }
                    if supports_preprocess:
                        vcp_kw["preprocess_prompt"] = bool(info.get("preprocess_prompt", True))
                    prompt = tmp_model.create_voice_clone_prompt(**vcp_kw)
                    vp = prompt[0] if isinstance(prompt, (list, tuple)) and len(prompt) > 0 else prompt

                    tok_obj: Any = None
                    if isinstance(vp, Mapping):
                        tok_obj = vp.get("ref_audio_tokens")
                        if tok_obj is None:
                            tok_obj = vp.get("audio_tokens")
                    else:
                        tok_obj = getattr(vp, "ref_audio_tokens", None)
                        if tok_obj is None:
                            tok_obj = getattr(vp, "audio_tokens", None)
                    if tok_obj is None:
                        raise RuntimeError(
                            f"create_voice_clone_prompt returned no ref_audio_tokens/audio_tokens for ref {rid!r}"
                        )

                    if hasattr(tok_obj, "detach"):
                        arr = tok_obj.detach().cpu().numpy()
                    else:
                        arr = np.asarray(tok_obj)
                    if arr.ndim == 3:
                        arr = arr[0]
                    if arr.ndim == 2 and arr.shape[0] != HIGGS_NUM_CODEBOOKS and arr.shape[1] == HIGGS_NUM_CODEBOOKS:
                        arr = arr.T
                    info["ref_tokens"] = _validate_higgs_token_array(arr, label=f"encoded_ref:{rid}")

                    vcp_ref_text = (
                        vp.get("ref_text") if isinstance(vp, Mapping) else getattr(vp, "ref_text", None)
                    )
                    if vcp_ref_text is not None and str(vcp_ref_text).strip():
                        info["ref_text"] = str(vcp_ref_text).strip()
        finally:
            del audio_tok
            del tmp_model
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _autocast_ctx(self) -> Any:
        torch = self._torch
        if self.device.type == "cuda" and self.mixed_precision == "bf16":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if self.device.type == "cuda" and self.mixed_precision == "fp16":
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _build_sequence_tensors(
        self,
        *,
        text: str,
        lang_id: str,
        target_tokens: np.ndarray,
        ref_text: str | None = None,
        ref_tokens: np.ndarray | None = None,
        drop_cond: bool = False,
        prompt_length: int = 0,
    ) -> tuple[Any, Any, int, int]:
        """Build OmniVoice `(clean_ids [8, L], audio_mask [L], target_start, target_len)`."""
        torch = self._torch
        tgt = torch.as_tensor(target_tokens, dtype=torch.long)  # [8, T]
        T_tgt = int(tgt.shape[1])

        if drop_cond:
            clean_ids = tgt
            audio_mask = torch.ones(T_tgt, dtype=torch.bool)
            return clean_ids, audio_mask, 0, T_tgt

        style_str = f"<|lang_start|>{lang_id}<|lang_end|><|instruct_start|>None<|instruct_end|>"
        style_ids = self.tokenizer(style_str, return_tensors="pt").input_ids[0].unsqueeze(0).repeat(
            HIGGS_NUM_CODEBOOKS, 1
        )
        eff_ref_text = ref_text if ref_tokens is not None else None
        full_text = self._combine_text(text=text, ref_text=eff_ref_text)
        wrapped_text = f"<|text_start|>{full_text}<|text_end|>"
        text_toks = self._tokenize_with_nonverbal_tags(wrapped_text, self.tokenizer)
        if isinstance(text_toks, torch.Tensor):
            if text_toks.ndim == 2:
                text_ids = text_toks[0].unsqueeze(0).repeat(HIGGS_NUM_CODEBOOKS, 1)
            else:
                text_ids = text_toks.unsqueeze(0).repeat(HIGGS_NUM_CODEBOOKS, 1)
        else:
            text_ids = torch.tensor(list(text_toks), dtype=torch.long).unsqueeze(0).repeat(
                HIGGS_NUM_CODEBOOKS, 1
            )

        prefix_len = int(style_ids.shape[1] + text_ids.shape[1])
        if ref_tokens is not None:
            ref_t = torch.as_tensor(ref_tokens, dtype=torch.long)
            audio_ids = torch.cat([ref_t, tgt], dim=1)
            target_start = prefix_len + int(ref_t.shape[1])
            target_len = T_tgt
        else:
            audio_ids = tgt
            p_len = max(0, min(int(prompt_length), T_tgt - 1))
            target_start = prefix_len + p_len
            target_len = T_tgt - p_len

        clean_ids = torch.cat([style_ids, text_ids, audio_ids], dim=1)  # [8, L]
        L = int(clean_ids.shape[1])
        audio_mask = torch.zeros(L, dtype=torch.bool)
        audio_mask[prefix_len:] = True
        return clean_ids, audio_mask, target_start, target_len

    def _run_masked_elbo_batch(
        self,
        *,
        clean_ids_1: Any,       # [8, L]
        audio_mask_1: Any,      # [L]
        target_start: int,
        masks_np: np.ndarray,   # [n_t, 8, T_target]
        disable_adapter: bool,
    ) -> Any:
        """Compute mean ELBO `B = -mean_k nll_k` across `n_t` masks in one batched forward."""
        torch = self._torch
        n_t = int(masks_np.shape[0])
        L = int(clean_ids_1.shape[1])
        T_tgt = int(masks_np.shape[2])

        clean_b = clean_ids_1.unsqueeze(0).expand(n_t, HIGGS_NUM_CODEBOOKS, L).contiguous().to(self.device)
        full_mask = torch.zeros((n_t, HIGGS_NUM_CODEBOOKS, L), dtype=torch.bool, device=self.device)
        full_mask[:, :, target_start : target_start + T_tgt] = torch.as_tensor(
            masks_np, dtype=torch.bool, device=self.device
        )

        corrupted = torch.where(
            full_mask,
            torch.full_like(clean_b, HIGGS_AUDIO_MASK_ID),
            clean_b,
        )
        audio_mask_b = audio_mask_1.unsqueeze(0).expand(n_t, L).contiguous().to(self.device)
        valid = torch.ones((n_t, L), dtype=torch.bool, device=self.device)
        attention_mask = valid[:, None, None, :].expand(n_t, 1, L, L).contiguous()
        position_ids = torch.arange(L, dtype=torch.long, device=self.device).unsqueeze(0).expand(n_t, L).contiguous()

        if disable_adapter:
            with torch.no_grad(), self.peft_model.disable_adapter(), self._autocast_ctx():
                out = self.peft_model(
                    input_ids=corrupted,
                    audio_mask=audio_mask_b,
                    labels=None,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
            per_draw_nll, _ = compute_per_sample_masked_nll_torch(
                out.logits, clean_b, full_mask, self.codebook_weights
            )
            return (-per_draw_nll).mean().detach()

        with self._autocast_ctx():
            out = self.peft_model(
                input_ids=corrupted,
                audio_mask=audio_mask_b,
                labels=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        per_draw_nll, _ = compute_per_sample_masked_nll_torch(
            out.logits, clean_b, full_mask, self.codebook_weights
        )
        return (-per_draw_nll).mean()

    def verify_step0_identity(
        self,
        pair: VRPOPairRecord,
        masks_w: np.ndarray,
        masks_l: np.ndarray,
    ) -> float:
        torch = self._torch
        clean_w, am_w, ts_w, _ = self._build_sequence_tensors(
            text=pair.text,
            lang_id=pair.language_id,
            target_tokens=pair.w_tokens,
            ref_text=pair.ref_text,
            ref_tokens=pair.ref_tokens,
        )
        with torch.no_grad():
            b_ref = self._run_masked_elbo_batch(
                clean_ids_1=clean_w,
                audio_mask_1=am_w,
                target_start=ts_w,
                masks_np=masks_w[:1],
                disable_adapter=True,
            )
            b_th = self._run_masked_elbo_batch(
                clean_ids_1=clean_w,
                audio_mask_1=am_w,
                target_start=ts_w,
                masks_np=masks_w[:1],
                disable_adapter=False,
            )
        return float(abs(float(b_th.item()) - float(b_ref.item())))

    def forward_backward_pair(
        self,
        pair: VRPOPairRecord,
        masks_w: np.ndarray,
        masks_l: np.ndarray,
        *,
        beta: float,
        grad_scale: float,
    ) -> dict[str, float]:
        clean_w, am_w, ts_w, _ = self._build_sequence_tensors(
            text=pair.text,
            lang_id=pair.language_id,
            target_tokens=pair.w_tokens,
            ref_text=pair.ref_text,
            ref_tokens=pair.ref_tokens,
        )
        clean_l, am_l, ts_l, _ = self._build_sequence_tensors(
            text=pair.text,
            lang_id=pair.language_id,
            target_tokens=pair.l_tokens,
            ref_text=pair.ref_text,
            ref_tokens=pair.ref_tokens,
        )

        # 1. Zero-VRAM pi_ref under torch.no_grad() + disable_adapter() using IDENTICAL masks
        b_ref_w = self._run_masked_elbo_batch(
            clean_ids_1=clean_w,
            audio_mask_1=am_w,
            target_start=ts_w,
            masks_np=masks_w,
            disable_adapter=True,
        )
        b_ref_l = self._run_masked_elbo_batch(
            clean_ids_1=clean_l,
            audio_mask_1=am_l,
            target_start=ts_l,
            masks_np=masks_l,
            disable_adapter=True,
        )

        # 2. pi_theta using the EXACT SAME masks
        b_th_w = self._run_masked_elbo_batch(
            clean_ids_1=clean_w,
            audio_mask_1=am_w,
            target_start=ts_w,
            masks_np=masks_w,
            disable_adapter=False,
        )
        b_th_l = self._run_masked_elbo_batch(
            clean_ids_1=clean_l,
            audio_mask_1=am_l,
            target_start=ts_l,
            masks_np=masks_l,
            disable_adapter=False,
        )

        apo = compute_apo_zero_loss_torch(
            b_th_w,
            b_ref_w,
            b_th_l,
            b_ref_l,
            beta=float(beta),
            pair_weight=float(pair.pair_weight),
        )
        loss_val = float(apo["loss"].item())
        dw = float(apo["delta_w"].item())
        dl = float(apo["delta_l"].item())
        if not (math.isfinite(loss_val) and math.isfinite(dw) and math.isfinite(dl)):
            raise FloatingPointError(
                f"Non-finite APO-zero values on pair {pair.pair_id}: "
                f"loss={loss_val}, delta_w={dw}, delta_l={dl}"
            )

        (apo["loss"] * float(grad_scale)).backward()
        return {
            "loss_apo": loss_val,
            "delta_w": dw,
            "delta_l": dl,
            "margin": float(apo["margin"].item()),
            "u_pos": float(apo["u_pos"].item()),
            "u_neg": float(apo["u_neg"].item()),
            "win_acc": float(apo["win_acc"].item()),
            "chosen_delta_pos": float(apo["chosen_delta_pos_frac"].item()),
        }

    def forward_backward_anchor(
        self,
        anchor: AnchorRecord,
        *,
        drop_cond: bool,
        lang_id: str,
        prompt_length: int,
        mask: np.ndarray,
        lambda_nll: float,
        grad_scale: float,
    ) -> float:
        clean_a, am_a, ts_a, _ = self._build_sequence_tensors(
            text=anchor.text,
            lang_id=lang_id,
            target_tokens=anchor.tokens,
            drop_cond=drop_cond,
            prompt_length=prompt_length,
        )
        elbo_a = self._run_masked_elbo_batch(
            clean_ids_1=clean_a,
            audio_mask_1=am_a,
            target_start=ts_a,
            masks_np=mask[None, :, :],
            disable_adapter=False,
        )
        nll_a = -elbo_a
        loss_val = float(nll_a.item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(
                f"Non-finite anchor NLL on sample {anchor.sample_id}: {loss_val}"
            )
        (nll_a * float(lambda_nll) * float(grad_scale)).backward()
        return loss_val

    def optimizer_step(
        self,
        *,
        lr: float,
        max_grad_norm: float,
    ) -> tuple[float, float]:
        torch = self._torch
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            self._trainable_param_list, max_norm=float(max_grad_norm)
        )
        grad_norm = float(grad_norm_t.item())
        if not math.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite grad_norm={grad_norm}; aborting before step")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        vram_gb = 0.0
        if self.device.type == "cuda":
            vram_gb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 ** 3)
        return grad_norm, vram_gb

    def export_merged_checkpoint(
        self,
        out_dir: Path,
        *,
        base_ckpt: Path,
    ) -> dict[str, Any]:
        torch = self._torch
        from safetensors.torch import save_file

        out_dir.mkdir(parents=True, exist_ok=True)
        target_dtype = (
            self._base_float_dtype
            if self.export_dtype == "auto"
            else (torch.bfloat16 if self.export_dtype == "bf16" else torch.float32)
        )

        self.peft_model.merge_adapter()
        try:
            raw_model = getattr(getattr(self.peft_model, "base_model", None), "model", self.peft_model)
            raw_sd = raw_model.state_dict()
            active_ad = getattr(self.peft_model, "active_adapter", "default")
            if isinstance(active_ad, (list, tuple)):
                active_ad = str(active_ad[0]) if active_ad else "default"
            clean_sd = extract_clean_merged_state_dict_from_raw(
                raw_sd,
                active_adapter=str(active_ad),
                expected_keys=self._base_weight_keys if self._base_weight_keys else None,
            )
            save_sd: dict[str, Any] = {}
            for k, t in clean_sd.items():
                t_cpu = t.detach().cpu()
                if t_cpu.is_floating_point():
                    t_cpu = t_cpu.to(dtype=target_dtype)
                save_sd[k] = t_cpu.contiguous().clone()

            weights_path = out_dir / "model.safetensors"
            tmp_weights = weights_path.with_name(
                f".model.safetensors.tmp.{os.getpid()}.{time.time_ns()}"
            )
            try:
                save_file(save_sd, str(tmp_weights), metadata={"format": "pt"})
                os.replace(tmp_weights, weights_path)
            finally:
                if tmp_weights.exists():
                    try:
                        tmp_weights.unlink()
                    except OSError:
                        pass
        finally:
            self.peft_model.unmerge_adapter()

        copied = copy_base_checkpoint_sidecars(base_ckpt, out_dir)
        exported_sha = sha256_file(out_dir / "model.safetensors")
        if exported_sha == self.base_sha256:
            raise AssertionError(
                f"Exported checkpoint SHA-256 equals base_sha256 ({exported_sha}); "
                f"adapter merge did not change weights!"
            )
        return {
            "checkpoint_dir": out_dir.resolve().as_posix(),
            "model_safetensors_sha256": exported_sha,
            "sidecars_copied": copied,
            "num_tensors": len(save_sd),
        }

    def save_adapter_state(self, adapter_dir: Path) -> None:
        torch = self._torch
        adapter_dir.mkdir(parents=True, exist_ok=True)
        self.peft_model.save_pretrained(str(adapter_dir))
        state = {
            "optimizer": self.optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
            ),
        }
        state_p = adapter_dir / "trainer_state.pt"
        tmp_p = state_p.with_name(f".trainer_state.pt.tmp.{os.getpid()}.{time.time_ns()}")
        try:
            torch.save(state, str(tmp_p))
            os.replace(tmp_p, state_p)
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass

    def load_adapter_state(self, adapter_dir: Path) -> None:
        torch = self._torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter_st = adapter_dir / "adapter_model.safetensors"
        adapter_bin = adapter_dir / "adapter_model.bin"
        if adapter_st.is_file():
            sd = load_file(str(adapter_st), device=str(self.device))
        elif adapter_bin.is_file():
            sd = torch.load(str(adapter_bin), map_location=self.device)
        else:
            raise FileNotFoundError(f"Adapter weights not found in {adapter_dir}")
        set_peft_model_state_dict(self.peft_model, sd)

        state_p = adapter_dir / "trainer_state.pt"
        if state_p.is_file():
            state = torch.load(str(state_p), map_location="cpu", weights_only=False)
            self.optimizer.load_state_dict(state["optimizer"])
            if state.get("torch_rng_state") is not None:
                torch.set_rng_state(state["torch_rng_state"])
            if self.device.type == "cuda" and state.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state(state["cuda_rng_state"], self.device)


# ---------------------------------------------------------------------------
# 6. Checkpoint Resume Discovery & Drive Sync Helpers
# ---------------------------------------------------------------------------
def _find_latest_adapter_step_dir(out_dir: Path) -> Path | None:
    root = out_dir / "adapter_ckpt"
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        m = ADAPTER_STEP_RE.fullmatch(child.name)
        if m and (child / "trainer_meta.json").is_file():
            candidates.append((int(m.group(1)), child))
    if not candidates:
        return None
    candidates.sort(key=lambda kv: kv[0])
    return candidates[-1][1]


def _sync_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.sync_tmp.{os.getpid()}.{time.time_ns()}")
    try:
        shutil.copy2(src, tmp)
        try:
            os.replace(tmp, dst)
        except OSError:
            if dst.exists():
                dst.unlink()
            os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _sync_dir_to_drive(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, _dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        for fname in files:
            if fname.startswith(".") and ".tmp." in fname:
                continue
            _sync_file_atomic(Path(root) / fname, dst_dir / rel_root / fname)


# ---------------------------------------------------------------------------
# 7. Main Stage 3.2b VRPO Training Orchestrator (`train_vrpo`)
# ---------------------------------------------------------------------------
def train_vrpo(
    *,
    base_ckpt: Path | str,
    out_dir: Path | str,
    pair_lst: Path | str | None = None,
    pair_shards_dir: Path | str | None = None,
    anchor_lst: Path | str | None = None,
    anchor_shards_dir: Path | str | None = None,
    refs_manifest: Path | str | None = None,
    ref_tokens_dir: Path | str | None = None,
    expected_base_sha256: str | None = None,
    lora_r: int = DEFAULT_LORA_R,
    lora_alpha: int = DEFAULT_LORA_ALPHA,
    lora_dropout: float = DEFAULT_LORA_DROPOUT,
    modules_to_save: Sequence[str] | None = None,
    attn_implementation: str = "sdpa",
    n_t: int = DEFAULT_N_T,
    t_min: float = DEFAULT_T_MIN,
    t_max: float = DEFAULT_T_MAX,
    beta: float = DEFAULT_BETA,
    lambda_nll: float = DEFAULT_LAMBDA_NLL,
    codebook_weights: str | Sequence[float] | np.ndarray | None = None,
    anchor_drop_cond_ratio: float = DEFAULT_ANCHOR_DROP_COND_RATIO,
    anchor_language_ratio: float = DEFAULT_ANCHOR_LANGUAGE_RATIO,
    anchor_prompt_ratio_max: float = DEFAULT_ANCHOR_PROMPT_RATIO_MAX,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    warmup_ratio: float = DEFAULT_WARMUP_RATIO,
    steps: int = DEFAULT_STEPS,
    save_steps: int = DEFAULT_SAVE_STEPS,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
    mixed_precision: str = DEFAULT_MIXED_PRECISION,
    export_dtype: str = "auto",
    gradient_checkpointing: bool = False,
    seed: int = DEFAULT_SEED,
    logging_steps: int = 1,
    resume: bool = False,
    resume_from: Path | str | None = None,
    drive_sync_dir: Path | str | None = None,
    max_wall_seconds: float = 0.0,
    strict_pairs: bool = True,
    encode_refs_if_needed: bool = True,
    verify_step0_identity: bool = True,
    backend: VRPOBackend | None = None,
) -> dict[str, Any]:
    """Run Stage 3.2b VRPO (`APO-zero` + Real-Twi V3 `lambda_nll` anchor) training loop."""
    # Validate hyperparameters upfront
    if not (1 <= int(n_t) <= 8):
        raise ValueError(f"n_t must be in [1, 8], got {n_t}")
    if float(beta) <= 0.0 or not math.isfinite(float(beta)):
        raise ValueError(f"beta must be positive finite, got {beta}")
    if float(lambda_nll) < 0.0 or not math.isfinite(float(lambda_nll)):
        raise ValueError(f"lambda_nll must be >= 0 finite, got {lambda_nll}")
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if int(save_steps) < 1:
        raise ValueError(f"save_steps must be >= 1, got {save_steps}")
    if int(grad_accum) < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if float(lr) <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")
    if float(max_grad_norm) <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
    cb_weights = parse_codebook_weights(codebook_weights)

    t_wall_start = time.monotonic()
    base_ckpt_p = Path(base_ckpt).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    drive_p = Path(drive_sync_dir).resolve() if drive_sync_dir is not None else None
    metrics_path = out_p / "vrpo_train_metrics.jsonl"
    summary_path = out_p / "vrpo_train_summary.json"

    # Load optional refs catalog
    refs_catalog = _load_refs_catalog(refs_manifest=refs_manifest, ref_tokens_dir=ref_tokens_dir)

    # Instantiate production backend if no synthetic backend was injected
    if backend is None:
        backend = TorchOmniVoiceBackend(
            base_ckpt=base_ckpt_p,
            expected_base_sha256=expected_base_sha256,
            lora_r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            modules_to_save=list(modules_to_save) if modules_to_save else None,
            attn_implementation=str(attn_implementation),
            lr=float(lr),
            weight_decay=float(weight_decay),
            mixed_precision=str(mixed_precision),
            export_dtype=str(export_dtype),
            gradient_checkpointing=bool(gradient_checkpointing),
            seed=int(seed),
            refs_catalog=refs_catalog,
            encode_refs_if_needed=bool(encode_refs_if_needed),
            codebook_weights=cb_weights,
        )
    elif expected_base_sha256 is not None:
        exp = normalize_sha256(expected_base_sha256, label="expected_base_sha256")
        if backend.base_sha256 != exp:
            raise ValueError(
                f"Base checkpoint SHA-256 mismatch: got {backend.base_sha256}, expected {exp}"
            )

    # Load pairs & anchor datasets
    pairs, pair_stats = load_vrpo_pair_shards(
        pair_lst=pair_lst,
        pair_shards_dir=pair_shards_dir,
        refs_catalog=refs_catalog,
        strict=bool(strict_pairs),
    )

    anchors: list[AnchorRecord] = []
    anchor_stats: dict[str, Any] = {"enabled": False, "num_samples": 0}
    if float(lambda_nll) > 0.0:
        anchors, anchor_stats = load_real_v3_anchor_shards(
            anchor_lst=anchor_lst,
            anchor_shards_dir=anchor_shards_dir,
        )
        anchor_stats["enabled"] = True

    # Initialize deterministic RNGs & dataset permutations
    np_rng = np.random.default_rng(int(seed))
    py_rng = random.Random(int(seed))
    pair_order = list(range(len(pairs)))
    py_rng.shuffle(pair_order)
    pair_cursor = 0

    anchor_order = list(range(len(anchors)))
    if anchor_order:
        py_rng.shuffle(anchor_order)
    anchor_cursor = 0

    start_step = 0
    prior_elapsed_s = 0.0
    checkpoints_saved: list[dict[str, Any]] = []

    # Optional resume from adapter_ckpt/step-XXX
    resume_dir: Path | None = None
    if resume_from is not None:
        resume_dir = Path(resume_from).resolve()
        if not (resume_dir / "trainer_meta.json").is_file():
            raise FileNotFoundError(f"Resume directory missing trainer_meta.json: {resume_dir}")
    elif resume:
        resume_dir = _find_latest_adapter_step_dir(out_p)

    if resume_dir is not None:
        meta = json.loads((resume_dir / "trainer_meta.json").read_text(encoding="utf-8"))
        saved_base_sha = str(meta.get("base_sha256") or "")
        if saved_base_sha and saved_base_sha != backend.base_sha256:
            raise ValueError(
                f"Resume base_sha256 mismatch: checkpoint has {saved_base_sha}, "
                f"current base_ckpt has {backend.base_sha256}"
            )
        backend.load_adapter_state(resume_dir)
        start_step = int(meta["step"])
        pair_cursor = int(meta["pair_cursor"])
        anchor_cursor = int(meta["anchor_cursor"])
        pair_order = [int(x) for x in meta["pair_order"]]
        anchor_order = [int(x) for x in meta.get("anchor_order", [])]
        np_rng = _restore_np_rng_state(meta["np_rng_state"])
        py_rng = _restore_py_rng_state(meta["py_rng_state"])
        prior_elapsed_s = float(meta.get("elapsed_s", 0.0))
        checkpoints_saved = list(meta.get("checkpoints_saved", []))
        _truncate_metrics_jsonl_to_step(metrics_path, start_step)
    else:
        if metrics_path.exists():
            metrics_path.unlink()

    # Step-0 sanity check: pi_theta == pi_ref before any update
    step0_diff: float | None = None
    if start_step == 0 and verify_step0_identity:
        probe_rng = np.random.default_rng(int(seed) + 99991)
        probe_pair = pairs[0]
        _, mw0, ml0 = sample_vrpo_antithetic_masks(
            probe_rng,
            n_t=1,
            t_w=int(probe_pair.w_tokens.shape[1]),
            t_l=int(probe_pair.l_tokens.shape[1]),
            t_min=float(t_min),
            t_max=float(t_max),
        )
        step0_diff = float(backend.verify_step0_identity(probe_pair, mw0, ml0))
        if not math.isfinite(step0_diff) or step0_diff > 1e-4:
            raise AssertionError(
                f"Step-0 pi_theta vs pi_ref identity check failed: diff={step0_diff} > 1e-4"
            )

    run_config: dict[str, Any] = {
        "base_ckpt": base_ckpt_p.as_posix(),
        "base_sha256": backend.base_sha256,
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "modules_to_save": list(modules_to_save) if modules_to_save else [],
        "attn_implementation": str(attn_implementation),
        "n_t": int(n_t),
        "t_min": float(t_min),
        "t_max": float(t_max),
        "beta": float(beta),
        "lambda_nll": float(lambda_nll),
        "codebook_weights": [float(w) for w in cb_weights],
        "anchor_drop_cond_ratio": float(anchor_drop_cond_ratio),
        "anchor_language_ratio": float(anchor_language_ratio),
        "anchor_prompt_ratio_max": float(anchor_prompt_ratio_max),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "warmup_ratio": float(warmup_ratio),
        "steps": int(steps),
        "save_steps": int(save_steps),
        "grad_accum": int(grad_accum),
        "max_grad_norm": float(max_grad_norm),
        "mixed_precision": str(mixed_precision),
        "export_dtype": str(export_dtype),
        "seed": int(seed),
        "trainable_params": int(backend.trainable_params),
        "total_params": int(backend.total_params),
    }

    def _next_pair() -> VRPOPairRecord:
        nonlocal pair_cursor
        if pair_cursor >= len(pair_order):
            py_rng.shuffle(pair_order)
            pair_cursor = 0
        rec = pairs[pair_order[pair_cursor]]
        pair_cursor += 1
        return rec

    def _next_anchor() -> AnchorRecord:
        nonlocal anchor_cursor
        if anchor_cursor >= len(anchor_order):
            py_rng.shuffle(anchor_order)
            anchor_cursor = 0
        rec = anchors[anchor_order[anchor_cursor]]
        anchor_cursor += 1
        return rec

    def _save_checkpoint_bundle(step_num: int, last_row: Mapping[str, Any] | None) -> dict[str, Any]:
        adapter_dir = out_p / "adapter_ckpt" / f"step-{step_num:03d}"
        ckpt_dir = out_p / f"checkpoint-{step_num}"

        backend.save_adapter_state(adapter_dir)
        exported = backend.export_merged_checkpoint(ckpt_dir, base_ckpt=base_ckpt_p)

        entry = {
            "step": int(step_num),
            "checkpoint_dir": exported["checkpoint_dir"],
            "model_safetensors_sha256": exported["model_safetensors_sha256"],
            "adapter_dir": adapter_dir.resolve().as_posix(),
            "saved_utc": _utc_now(),
        }
        checkpoints_saved.append(entry)

        meta_payload = {
            "step": int(step_num),
            "base_sha256": backend.base_sha256,
            "pair_cursor": int(pair_cursor),
            "anchor_cursor": int(anchor_cursor),
            "pair_order": list(pair_order),
            "anchor_order": list(anchor_order),
            "np_rng_state": _serialize_np_rng_state(np_rng),
            "py_rng_state": _serialize_py_rng_state(py_rng),
            "elapsed_s": round(prior_elapsed_s + (time.monotonic() - t_wall_start), 4),
            "last_metrics": dict(last_row) if last_row is not None else None,
            "checkpoints_saved": list(checkpoints_saved),
            "config": run_config,
        }
        write_json_atomic(adapter_dir / "trainer_meta.json", meta_payload)

        if drive_p is not None:
            _sync_dir_to_drive(adapter_dir, drive_p / "adapter_ckpt" / adapter_dir.name)
            _sync_dir_to_drive(ckpt_dir, drive_p / ckpt_dir.name)
            if metrics_path.is_file():
                _sync_file_atomic(metrics_path, drive_p / metrics_path.name)
        return entry

    initial_metrics: dict[str, Any] | None = None
    final_metrics: dict[str, Any] | None = None
    last_saved_step = start_step
    current_step = start_step
    stopped_reason = "completed"

    for step in range(start_step + 1, int(steps) + 1):
        wall_elapsed = time.monotonic() - t_wall_start
        if float(max_wall_seconds) > 0.0 and wall_elapsed >= float(max_wall_seconds):
            stopped_reason = "max_wall_seconds"
            break

        lr_now = compute_cosine_warmup_lr(
            step - 1,
            int(steps),
            float(lr),
            warmup_ratio=float(warmup_ratio),
        )
        grad_scale = 1.0 / float(grad_accum)

        acc_loss_apo: list[float] = []
        acc_loss_anchor: list[float] = []
        acc_dw: list[float] = []
        acc_dl: list[float] = []
        acc_margin: list[float] = []
        acc_upos: list[float] = []
        acc_uneg: list[float] = []
        acc_win: list[float] = []
        acc_pos: list[float] = []

        for _micro in range(int(grad_accum)):
            pair = _next_pair()
            _, masks_w, masks_l = sample_vrpo_antithetic_masks(
                np_rng,
                n_t=int(n_t),
                t_w=int(pair.w_tokens.shape[1]),
                t_l=int(pair.l_tokens.shape[1]),
                t_min=float(t_min),
                t_max=float(t_max),
            )
            p_res = backend.forward_backward_pair(
                pair,
                masks_w,
                masks_l,
                beta=float(beta),
                grad_scale=grad_scale,
            )
            acc_loss_apo.append(float(p_res["loss_apo"]))
            acc_dw.append(float(p_res["delta_w"]))
            acc_dl.append(float(p_res["delta_l"]))
            acc_margin.append(float(p_res["margin"]))
            acc_upos.append(float(p_res["u_pos"]))
            acc_uneg.append(float(p_res["u_neg"]))
            acc_win.append(float(p_res["win_acc"]))
            acc_pos.append(float(p_res["chosen_delta_pos"]))

            if float(lambda_nll) > 0.0:
                anc = _next_anchor()
                drop_cond = bool(np_rng.random() < float(anchor_drop_cond_ratio))
                lang_id = (
                    anc.language_id
                    if (not drop_cond and float(np_rng.random()) < float(anchor_language_ratio))
                    else "None"
                )
                T_anc = int(anc.tokens.shape[1])
                if drop_cond or T_anc <= 1:
                    prompt_len = 0
                else:
                    prompt_len = int(T_anc * float(np_rng.uniform(0.0, float(anchor_prompt_ratio_max))))
                    prompt_len = min(prompt_len, T_anc - 1)
                _, anc_mask = sample_anchor_mask(np_rng, target_len=T_anc - prompt_len)
                anc_loss = backend.forward_backward_anchor(
                    anc,
                    drop_cond=drop_cond,
                    lang_id=lang_id,
                    prompt_length=prompt_len,
                    mask=anc_mask,
                    lambda_nll=float(lambda_nll),
                    grad_scale=grad_scale,
                )
                acc_loss_anchor.append(float(anc_loss))
            else:
                acc_loss_anchor.append(0.0)

        grad_norm, vram_gb = backend.optimizer_step(
            lr=lr_now,
            max_grad_norm=float(max_grad_norm),
        )

        loss_apo_mean = float(np.mean(acc_loss_apo))
        loss_anchor_mean = float(np.mean(acc_loss_anchor))
        loss_anchor_weighted = float(lambda_nll) * loss_anchor_mean
        loss_total_mean = loss_apo_mean + loss_anchor_weighted
        margin_mean = float(np.mean(acc_margin))
        beta_margin_mean = float(beta) * margin_mean
        if not (
            math.isfinite(loss_total_mean)
            and math.isfinite(loss_apo_mean)
            and math.isfinite(loss_anchor_mean)
            and math.isfinite(grad_norm)
        ):
            raise FloatingPointError(
                f"Non-finite step {step} metrics: total={loss_total_mean}, "
                f"apo={loss_apo_mean}, anchor={loss_anchor_mean}, grad_norm={grad_norm}"
            )

        elapsed_total = prior_elapsed_s + (time.monotonic() - t_wall_start)
        row = {
            "step": int(step),
            "loss_total": round(loss_total_mean, 6),
            "loss_apo": round(loss_apo_mean, 6),
            "loss_anchor": round(loss_anchor_mean, 6),
            "loss_anchor_weighted": round(loss_anchor_weighted, 6),
            "delta_w_mean": round(float(np.mean(acc_dw)), 6),
            "delta_l_mean": round(float(np.mean(acc_dl)), 6),
            "margin_mean": round(margin_mean, 6),
            "beta_margin_mean": round(beta_margin_mean, 6),
            "u_pos_mean": round(float(np.mean(acc_upos)), 6),
            "u_neg_mean": round(float(np.mean(acc_uneg)), 6),
            "win_acc": round(float(np.mean(acc_win)), 6),
            "chosen_delta_pos_frac": round(float(np.mean(acc_pos)), 6),
            "grad_norm": round(float(grad_norm), 6),
            "lr": float(f"{lr_now:.8g}"),
            "vram_gb": round(float(vram_gb), 4),
            "elapsed_s": round(float(elapsed_total), 3),
        }
        append_jsonl_line(metrics_path, row)
        if initial_metrics is None:
            initial_metrics = row
        final_metrics = row
        current_step = step

        if int(logging_steps) > 0 and (step % int(logging_steps) == 0 or step == int(steps)):
            print(
                f"[VRPO step {step}/{steps}] loss={row['loss_total']:.4f} "
                f"(apo={row['loss_apo']:.4f}, anc={row['loss_anchor']:.4f}) "
                f"dw={row['delta_w_mean']:+.4f} dl={row['delta_l_mean']:+.4f} "
                f"win={row['win_acc']:.2f} pos={row['chosen_delta_pos_frac']:.2f} "
                f"gn={row['grad_norm']:.3f} lr={row['lr']:.2e}",
                flush=True,
            )

        if step % int(save_steps) == 0:
            _save_checkpoint_bundle(step, row)
            last_saved_step = step

    # Ensure final step (or wall-clock interrupted step) is saved cleanly
    if current_step > last_saved_step and current_step > 0:
        _save_checkpoint_bundle(current_step, final_metrics)
        last_saved_step = current_step

    recorded_rows = _load_metrics_jsonl(metrics_path)
    calibration_health = compute_calibration_health(
        recorded_rows,
        beta=float(beta),
        lambda_nll=float(lambda_nll),
    )

    summary = {
        "status": "ok",
        "stopped_reason": stopped_reason,
        "resumed_from": resume_dir.as_posix() if resume_dir is not None else None,
        "steps_completed": int(current_step),
        "target_steps": int(steps),
        "step0_identity_diff": step0_diff,
        "base_ckpt": base_ckpt_p.as_posix(),
        "base_sha256": backend.base_sha256,
        "out_dir": out_p.as_posix(),
        "metrics_jsonl": metrics_path.as_posix(),
        "config": run_config,
        "pair_stats": pair_stats,
        "anchor_stats": anchor_stats,
        "checkpoints": checkpoints_saved,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "calibration_health": calibration_health,
        "elapsed_s": round(prior_elapsed_s + (time.monotonic() - t_wall_start), 3),
        "created_utc": _utc_now(),
    }
    write_json_atomic(summary_path, summary)

    if drive_p is not None:
        if metrics_path.is_file():
            _sync_file_atomic(metrics_path, drive_p / metrics_path.name)
        _sync_file_atomic(summary_path, drive_p / summary_path.name)

    return summary


# ---------------------------------------------------------------------------
# 8. CLI Parser & Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wave3_vrpo_train.py",
        description="Stage 3.2b VRPO Masked-ELBO APO-zero + Real-Twi V3 Anchor Trainer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: extract-ckpt-from-tar
    p_ext = sub.add_parser(
        "extract-ckpt-from-tar",
        help="Safely extract a single checkpoint subdir from a rotating backup tar with mandatory SHA-256 verification.",
    )
    p_ext.add_argument("--tar-path", required=True, help="Path to rotating backup .tar/.tar.gz archive")
    p_ext.add_argument("--member-prefix", required=True, help="Checkpoint subdir prefix (e.g. checkpoint-200)")
    p_ext.add_argument("--out-dir", required=True, help="Destination directory for extracted checkpoint")
    p_ext.add_argument(
        "--expected-sha256",
        required=True,
        help="Mandatory expected lowercase 64-hex SHA-256 of model.safetensors",
    )
    p_ext.add_argument(
        "--include-optimizer-state",
        action="store_true",
        default=False,
        help="Also extract optimizer/scheduler/random_states files (default skips them).",
    )
    p_ext.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Replace an existing non-matching out-dir.",
    )

    # Subcommand 2: train-vrpo
    p_tr = sub.add_parser(
        "train-vrpo",
        help="Train OmniVoice LoRA via VRPO Antithetic Shared-Mask ELBO APO-zero + Real-Twi V3 lambda_nll anchor.",
    )
    p_tr.add_argument("--base-ckpt", required=True, help="Path to base OmniVoice checkpoint directory")
    p_tr.add_argument("--expected-base-sha256", default=None, help="Optional SHA-256 check on base model.safetensors")
    p_tr.add_argument("--out-dir", required=True, help="Output directory for metrics, adapters, and merged checkpoints")
    p_tr.add_argument("--pair-lst", default=None, help="Path to Stage 3.2a vrpo_pairs.lst (1-col tar list)")
    p_tr.add_argument("--pair-shards-dir", default=None, help="Directory with vrpo_pairs.lst or vrpo_pairs_*.tar")
    p_tr.add_argument("--anchor-lst", default=None, help="Path to Real-Twi V3 4-col data_v3_2cl.lst")
    p_tr.add_argument("--anchor-shards-dir", default=None, help="Directory containing Real-Twi V3 data_v3_2cl.lst")
    p_tr.add_argument("--refs-manifest", default=None, help="Optional JSON/JSONL mapping ref_id to ref_text/ref_tokens_path/ref_audio")
    p_tr.add_argument("--ref-tokens-dir", default=None, help="Optional directory containing <ref_id>.npy (8, T_ref) tokens")

    p_tr.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    p_tr.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    p_tr.add_argument(
        "--lora-dropout",
        type=float,
        default=DEFAULT_LORA_DROPOUT,
        help="LoRA dropout (default 0.0 per omnivoice-vrpo-spec for zero-variance pi_theta vs pi_ref).",
    )
    p_tr.add_argument(
        "--modules-to-save",
        default="",
        help="Optional comma-separated modules_to_save (default empty = LLM-only LoRA).",
    )
    p_tr.add_argument("--attn-implementation", default="sdpa")

    p_tr.add_argument("--n-t", type=int, default=DEFAULT_N_T, help="VRPO stratified timestep count (1..8, default 4)")
    p_tr.add_argument("--t-min", type=float, default=DEFAULT_T_MIN)
    p_tr.add_argument("--t-max", type=float, default=DEFAULT_T_MAX)
    p_tr.add_argument(
        "--beta",
        type=float,
        default=DEFAULT_BETA,
        help="APO-zero inverse temperature calibrated for length-normalized ELBO (default 2.0).",
    )
    p_tr.add_argument(
        "--lambda-nll",
        type=float,
        default=DEFAULT_LAMBDA_NLL,
        help="Real-Twi V3 anchor masked-CE weight (default 0.20).",
    )
    p_tr.add_argument(
        "--codebook-weights",
        default=None,
        help=(
            "Optional comma-separated 8 positive floats for Higgs codebook weighting "
            "(normalized to sum to 1.0; default None uses OmniVoice [8,8,6,6,4,4,2,2])."
        ),
    )
    p_tr.add_argument("--anchor-drop-cond-ratio", type=float, default=DEFAULT_ANCHOR_DROP_COND_RATIO)
    p_tr.add_argument("--anchor-language-ratio", type=float, default=DEFAULT_ANCHOR_LANGUAGE_RATIO)
    p_tr.add_argument("--anchor-prompt-ratio-max", type=float, default=DEFAULT_ANCHOR_PROMPT_RATIO_MAX)

    p_tr.add_argument("--lr", type=float, default=DEFAULT_LR)
    p_tr.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p_tr.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    p_tr.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p_tr.add_argument("--save-steps", type=int, default=DEFAULT_SAVE_STEPS)
    p_tr.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p_tr.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    p_tr.add_argument("--mixed-precision", choices=["bf16", "fp16", "no"], default=DEFAULT_MIXED_PRECISION)
    p_tr.add_argument("--export-dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p_tr.add_argument("--gradient-checkpointing", action="store_true", default=False)
    p_tr.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_tr.add_argument("--logging-steps", type=int, default=1)

    p_tr.add_argument("--resume", action="store_true", default=False, help="Auto-resume from latest adapter_ckpt/step-*")
    p_tr.add_argument("--resume-from", default=None, help="Explicit adapter_ckpt/step-XXX directory to resume from")
    p_tr.add_argument("--drive-sync-dir", default=None, help="Optional Google Drive sync destination")
    p_tr.add_argument("--max-wall-seconds", type=float, default=0.0, help="Graceful stop & save after N seconds (0=disabled)")
    p_tr.add_argument("--no-strict-pairs", action="store_true", default=False)
    p_tr.add_argument("--no-encode-refs-if-needed", action="store_true", default=False)
    p_tr.add_argument("--no-verify-step0-identity", action="store_true", default=False)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "extract-ckpt-from-tar":
        res = extract_ckpt_from_tar(
            tar_path=args.tar_path,
            member_prefix=args.member_prefix,
            out_dir=args.out_dir,
            expected_sha256=args.expected_sha256,
            include_optimizer_state=bool(args.include_optimizer_state),
            overwrite=bool(args.overwrite),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return 0

    if args.command == "train-vrpo":
        mts = [m.strip() for m in str(args.modules_to_save or "").split(",") if m.strip()]
        res = train_vrpo(
            base_ckpt=args.base_ckpt,
            out_dir=args.out_dir,
            pair_lst=args.pair_lst,
            pair_shards_dir=args.pair_shards_dir,
            anchor_lst=args.anchor_lst,
            anchor_shards_dir=args.anchor_shards_dir,
            refs_manifest=args.refs_manifest,
            ref_tokens_dir=args.ref_tokens_dir,
            expected_base_sha256=args.expected_base_sha256,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            modules_to_save=mts or None,
            attn_implementation=args.attn_implementation,
            n_t=args.n_t,
            t_min=args.t_min,
            t_max=args.t_max,
            beta=args.beta,
            lambda_nll=args.lambda_nll,
            codebook_weights=args.codebook_weights,
            anchor_drop_cond_ratio=args.anchor_drop_cond_ratio,
            anchor_language_ratio=args.anchor_language_ratio,
            anchor_prompt_ratio_max=args.anchor_prompt_ratio_max,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            steps=args.steps,
            save_steps=args.save_steps,
            grad_accum=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            mixed_precision=args.mixed_precision,
            export_dtype=args.export_dtype,
            gradient_checkpointing=bool(args.gradient_checkpointing),
            seed=args.seed,
            logging_steps=args.logging_steps,
            resume=bool(args.resume),
            resume_from=args.resume_from,
            drive_sync_dir=args.drive_sync_dir,
            max_wall_seconds=args.max_wall_seconds,
            strict_pairs=not bool(args.no_strict_pairs),
            encode_refs_if_needed=not bool(args.no_encode_refs_if_needed),
            verify_step0_identity=not bool(args.no_verify_step0_identity),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
