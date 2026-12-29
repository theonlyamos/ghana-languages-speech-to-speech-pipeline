#!/usr/bin/env python3
"""Stage 3 Wave 3 Step 3.1 — Zero-Codec-Roundtrip Verifier-RAFT Dataset & Manifest Pipeline.

Implements the complete Stage 3.1 Verifier-RAFT (Best-of-N SFT) data pipeline matching
`k2-fsa/OmniVoice@e3c7218c3b` (`extract_audio_tokens.py`, `dataset.py`, `processor.py`)
while reusing `scripts/wave2_toned_tts.py` and `scripts/wave2_tone_extractor.py`.

Five public functions & matching CLI subcommands:
  1. `build-prompt-pool` (`build_raft_prompt_pool`):
     4-layer anti-leakage + dialect/tone hygiene + 20/50/30 length-stratified prompt pool
     (75% WAXAL train + 25% extra Asante, gracefully 100% WAXAL if omitted/sparse) with
     strictly dot-free `prompt_id` (`raft_p0001`).
  2. `build-rollout-manifest` (`build_raft_rollout_manifest`):
     Emits `wave3_bo8_worker.py`-ready JSON (`refs` + `jobs`) and optional per-chunk L4
     resume manifests over `RAFT_K6_SLOT_GRID` (5x `waxal_s4_twi_968` + 1x `waxal_s4_twi_925`)
     or `RAFT_K8_SLOT_GRID` with `save_tokens=True`, `denoise=False`, short-prompt floors.
  3. `pack-raft-shards` (`pack_raft_shards`):
     Enforces strict raw-token hygiene gates (dot-free unique IDs, `(8, T)` `int16` in
     `[0, 1023]`, `token_chunks == 1`, `stripped_prompt_frames == 0`, raw-vs-trimmed
     duration/silence/tail-cliff checks, pure 2-class Unicode Twi) and packs raw `.npy`
     bytes directly into WebDataset `train/audios/shard-%06d.tar` + `train/txts/shard-%06d.jsonl`
     + 4-column `train/data.lst` + `raft_dataset_manifest.json` with zero codec round-trip.
  4. `build-mix-data-config` (`build_raft_mix_data_config`):
     Asserts zero `.tar` path intersection between RAFT and Real-V3 shards, solves the
     smallest integer `(repeat_raft, repeat_real)` matching target duration ratio, and
     writes OmniVoice `data_config.json` with `dev` = 100% Real-V3.
  5. `verify-shards` (`verify_raft_shards`):
     Independently audits `data.lst`, every `.tar` member, and every `.jsonl` line for
     exact counts, durations, 1-to-1 keys, dot-free unique IDs, `(8, T)` `int16` `[0, 1023]`,
     `num_tokens == T`, `language_id == "twi-asante"`, pure 2-class Unicode + zero downstep,
     and absence of forbidden OmniVoice processor keys.

Pure stdlib + NumPy (zero heavy ML imports) so CPU tests run deterministically everywhere.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_tone_extractor as EX  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402


# ---------------------------------------------------------------------------
# Constants: OmniVoice / Higgs Invariants, Slot Grids, Anti-Leakage Defaults
# ---------------------------------------------------------------------------
HIGGS_NUM_CODEBOOKS: int = 8
HIGGS_VOCAB_SIZE: int = 1025
HIGGS_AUDIO_MASK_ID: int = 1024
HIGGS_VOCAB_MAX_VALID: int = 1023
HIGGS_FRAME_RATE: float = 25.0

MIN_SHARDS_DEFAULT: int = 16
DEFAULT_TARGET_COUNT: int = 500
DEFAULT_PROMPT_SEED: int = 20261229
DEFAULT_ROLLOUT_BASE_SEED: int = 31000
DEFAULT_CHUNK_SIZE: int = 50
DEFAULT_WAXAL_RATIO: float = 0.75
DEFAULT_RAFT_MIX_RATIO: float = 0.50
DEFAULT_MAX_REPEAT: int = 50

DEFAULT_MAX_TRIM_REMOVED_S: float = 0.60
DEFAULT_MIN_TRIM_KEPT_RATIO: float = 0.85
DEFAULT_MAX_RAW_TAIL_DROP_DB: float = 25.0
DEFAULT_MIN_TOKENS: int = 50
DEFAULT_MAX_TOKENS: int = 625
DEFAULT_MAX_DURATION_MISMATCH_S: float = 0.16

SHORT_PROMPT_MAX_WORDS: int = 10
SHORT_PROMPT_MIN_DURATION_S: float = 2.8
DEFAULT_MIN_DURATION_S: float = 2.2
SHORT_PROMPT_MIN_VOICED_FRAC: float = 0.35

DOT_FREE_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]+$")
FORBIDDEN_JSONL_KEYS: frozenset[str] = frozenset(
    {
        "clean_start_token_idx",
        "instruct",
        "text_pinyin",
    }
)

DEFAULT_EXTRA_EXCLUDE_IDS: tuple[str, ...] = (
    "twi_898",
    "twi_50",
    "twi_968",
    "twi_925",
    "twi_1028",
    "twi_728",
    "twi_128",
    "native_asante",
)

LENGTH_BUCKETS: dict[str, tuple[int, int, float]] = {
    "short": (4, 9, 0.20),
    "medium": (10, 22, 0.50),
    "long": (23, 40, 0.30),
}
LENGTH_BUCKET_ORDER: tuple[str, str, str] = ("short", "medium", "long")

RAFT_PRIMARY_REF_ID: str = "waxal_s4_twi_968"
RAFT_SECONDARY_REF_ID: str = "waxal_s4_twi_925"

RAFT_K6_SLOT_GRID: tuple[dict[str, Any], ...] = (
    {
        "slot": 0,
        "ref_id": RAFT_PRIMARY_REF_ID,
        "class_temperature": 0.00,
        "guidance_scale": 2.00,
        "speed": 0.96,
        "preset": "anchor_s096_cfg200_ct000",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
    {
        "slot": 1,
        "ref_id": RAFT_PRIMARY_REF_ID,
        "class_temperature": 0.35,
        "guidance_scale": 1.75,
        "speed": 0.96,
        "preset": "div_s096_cfg175_ct035",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
    {
        "slot": 2,
        "ref_id": RAFT_PRIMARY_REF_ID,
        "class_temperature": 0.35,
        "guidance_scale": 2.25,
        "speed": 0.96,
        "preset": "div_s096_cfg225_ct035",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
    {
        "slot": 3,
        "ref_id": RAFT_PRIMARY_REF_ID,
        "class_temperature": 0.50,
        "guidance_scale": 2.00,
        "speed": 0.96,
        "preset": "div_s096_cfg200_ct050",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
    {
        "slot": 4,
        "ref_id": RAFT_PRIMARY_REF_ID,
        "class_temperature": 0.35,
        "guidance_scale": 2.00,
        "speed": 0.92,
        "preset": "calm_s092_cfg200_ct035",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
    {
        "slot": 5,
        "ref_id": RAFT_SECONDARY_REF_ID,
        "class_temperature": 0.35,
        "guidance_scale": 2.00,
        "speed": 0.96,
        "preset": "ref925_s096_cfg200_ct035",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
)

RAFT_K8_EXTRA_SLOTS: tuple[dict[str, Any], ...] = (
    {
        "slot": 6,
        "ref_id": RAFT_PRIMARY_REF_ID,
        "class_temperature": 0.00,
        "guidance_scale": 2.00,
        "speed": 0.96,
        "preset": "anchor2_s096_cfg200_ct000",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
    {
        "slot": 7,
        "ref_id": RAFT_SECONDARY_REF_ID,
        "class_temperature": 0.00,
        "guidance_scale": 2.00,
        "speed": 0.96,
        "preset": "ref925_s096_cfg200_ct000",
        "num_step": 32,
        "t_shift": 0.1,
        "position_temperature": 5.0,
        "layer_penalty_factor": 5.0,
    },
)

RAFT_K8_SLOT_GRID: tuple[dict[str, Any], ...] = RAFT_K6_SLOT_GRID + RAFT_K8_EXTRA_SLOTS

_NON_TRAIN_SPLITS: frozenset[str] = frozenset({"dev", "val", "valid", "validation", "test", "eval"})
_SLOT_SUFFIX_RE: re.Pattern[str] = re.compile(r"_s(\d+)$")


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if not s:
        return None
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    return None


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return int(round(f))


def _coerce_path_list(paths: Path | str | Sequence[Path | str] | None) -> list[Path]:
    if paths is None:
        return []
    raw_items: list[str] = []
    if isinstance(paths, (str, Path)):
        raw_items = [str(paths)]
    else:
        raw_items = [str(p) for p in paths if p is not None and str(p).strip()]
    out: list[Path] = []
    for item in raw_items:
        s = item.strip()
        if not s:
            continue
        p = Path(s)
        if not p.exists() and "," in s:
            for part in s.split(","):
                part_s = part.strip()
                if part_s:
                    out.append(Path(part_s))
        else:
            out.append(p)
    return out


def _coerce_id_set(ids: Sequence[str] | str | None) -> set[str]:
    if ids is None:
        return set()
    if isinstance(ids, str):
        return {x.strip() for x in ids.split(",") if x.strip()}
    out: set[str] = set()
    for item in ids:
        if item is None:
            continue
        for part in str(item).split(","):
            part_s = part.strip()
            if part_s:
                out.add(part_s)
    return out


def _id_matches_excluded(cand_id: str, excluded_ids: set[str]) -> str | None:
    """Return matching excluded ID using exact or token-boundary match (never `twi_50` -> `twi_500`)."""
    cid = str(cand_id or "").strip()
    if not cid or not excluded_ids:
        return None
    cid_low = cid.lower()
    for ex in excluded_ids:
        ex_low = ex.lower()
        if cid_low == ex_low:
            return ex
        if re.search(rf"(?:^|[_\-/.]){re.escape(ex_low)}(?:$|[_\-/.])", cid_low):
            return ex
    return None


def _is_dot_free_id(sample_id: str) -> bool:
    return bool(sample_id and DOT_FREE_ID_RE.fullmatch(sample_id))


def _count_words(untoned_text: str) -> int:
    norm = EX.normalize_for_match(untoned_text)
    return len([w for w in norm.split() if w])


def _assign_length_bucket(word_count: int) -> str | None:
    for name in LENGTH_BUCKET_ORDER:
        lo, hi, _ = LENGTH_BUCKETS[name]
        if lo <= word_count <= hi:
            return name
    return None


def _has_control_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\t", "\n", "\r"):
            return True
    return False


def _parse_data_lst(lst_path: Path | str) -> list[dict[str, Any]]:
    """Parse a 4-column OmniVoice `data.lst` file: `<tar> <jsonl> <count> <secs>`."""
    p = Path(lst_path)
    if not p.is_file():
        raise FileNotFoundError(f"data.lst not found: {p}")
    entries: list[dict[str, Any]] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(
                f"{p} line {lineno}: expected exactly 4 columns (<tar> <jsonl> <count> <secs>), got {len(parts)}: {line!r}"
            )
        tar_raw, jsonl_raw, cnt_raw, secs_raw = parts
        try:
            cnt = int(cnt_raw)
            secs = float(secs_raw)
        except ValueError as exc:
            raise ValueError(f"{p} line {lineno}: invalid count/seconds in {line!r}") from exc
        if cnt < 0 or not math.isfinite(secs) or secs < 0.0:
            raise ValueError(f"{p} line {lineno}: negative or non-finite count/seconds in {line!r}")

        def _resolve_col_path(raw_str: str, fallback_subdir: str) -> Path:
            cand = Path(raw_str)
            if cand.is_file():
                return cand.resolve()
            rel = p.parent / raw_str
            if rel.is_file():
                return rel.resolve()
            alt = p.parent / fallback_subdir / Path(raw_str).name
            if alt.is_file():
                return alt.resolve()
            return cand

        entries.append(
            {
                "line_no": lineno,
                "tar_path_raw": tar_raw,
                "jsonl_path_raw": jsonl_raw,
                "tar_path": _resolve_col_path(tar_raw, "audios"),
                "jsonl_path": _resolve_col_path(jsonl_raw, "txts"),
                "count": cnt,
                "seconds": secs,
            }
        )
    if not entries:
        raise ValueError(f"Empty data.lst: {p}")
    return entries


def _collect_jsonl_files_from_dir_or_lst(
    txts_dir: Path | str | None,
    data_lst: Path | str | None,
    *,
    label: str,
) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    if txts_dir is not None:
        d = Path(txts_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"{label} txts_dir not found: {d}")
        shard_files = sorted(d.glob("shard-*.jsonl"), key=lambda x: x.name)
        if not shard_files:
            shard_files = sorted(d.glob("*.jsonl"), key=lambda x: x.name)
        if not shard_files:
            raise FileNotFoundError(f"No .jsonl files found in {label} txts_dir: {d}")
        for sf in shard_files:
            res = sf.resolve()
            if res not in seen:
                seen.add(res)
                files.append(res)
    if data_lst is not None:
        for entry in _parse_data_lst(data_lst):
            jp = Path(entry["jsonl_path"])
            if not jp.is_file():
                raise FileNotFoundError(f"{label} jsonl listed in {data_lst} not found: {jp}")
            res = jp.resolve()
            if res not in seen:
                seen.add(res)
                files.append(res)
    return files


def _load_staged_refs(staged_refs_manifest: Path | str) -> dict[str, dict[str, Any]]:
    p = Path(staged_refs_manifest)
    if not p.is_file():
        raise FileNotFoundError(f"staged_refs_manifest not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    refs: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        if isinstance(raw.get("refs"), Mapping):
            for rid, spec in raw["refs"].items():
                if isinstance(spec, Mapping):
                    refs[str(rid)] = dict(spec)
        else:
            for rid, spec in raw.items():
                if isinstance(spec, Mapping):
                    refs[str(rid)] = dict(spec)
    elif isinstance(raw, list):
        for spec in raw:
            if isinstance(spec, Mapping):
                rid = str(spec.get("ref_id") or spec.get("id") or "").strip()
                if rid:
                    refs[rid] = dict(spec)
    else:
        raise ValueError(f"Unsupported staged_refs_manifest format in {p}")
    return refs


def _load_all_exclusion_texts(path: Path | str, *, include_cf_sides: bool = False) -> list[str]:
    """Load untoned exclusion texts from JSON, JSONL, TSV, CSV, Parquet, or TXT.

    When `include_cf_sides=True`, extracts BOTH `original_text` and `counterfactual_text`
    (plus `base_text`, `twi_text`, `untoned_text`, `toned_unicode`, `toned_text`, `text`)
    from each item so neither side of a counterfactual pair can leak.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Exclusion file not found: {p}")
    suf = p.suffix.lower()
    if suf not in (".json", ".jsonl"):
        return [W2.strip_surface_tones(t) for t in EX.load_exclusion_texts(p) if str(t or "").strip()]

    items: list[Any]
    if suf == ".jsonl":
        items = W2.load_jsonl(p)
    else:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict):
            found: Any = None
            for k in ("pairs", "records", "sentences", "items", "prompts"):
                if isinstance(obj.get(k), list):
                    found = obj[k]
                    break
            items = list(found) if found is not None else [obj]
        else:
            raise ValueError(f"Unsupported JSON exclusion structure in {p}")

    cf_keys = (
        "original_text",
        "counterfactual_text",
        "base_text",
        "twi_text",
        "untoned_text",
        "toned_unicode",
        "toned_text",
        "text",
        "transcription",
        "sentence",
    )
    std_keys = (
        "untoned_text",
        "twi_text",
        "text",
        "toned_unicode",
        "toned_text",
        "transcription",
        "sentence",
    )

    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            u = W2.strip_surface_tones(item).strip()
            if u:
                out.append(u)
            continue
        if not isinstance(item, Mapping):
            continue
        if include_cf_sides:
            for key in cf_keys:
                val = item.get(key)
                if val is not None and str(val).strip():
                    u = W2.strip_surface_tones(str(val)).strip()
                    if u:
                        out.append(u)
        else:
            for key in std_keys:
                val = item.get(key)
                if val is not None and str(val).strip():
                    u = W2.strip_surface_tones(str(val)).strip()
                    if u:
                        out.append(u)
                    break
    return out


def _extract_toned_text_from_row(row: Mapping[str, Any]) -> str:
    for key in ("toned_unicode", "toned_text", "text"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _validate_pure_2cl_unicode(text: str, *, label: str) -> tuple[dict[str, Any] | None, str | None]:
    """Validate pure 2-class Unicode Twi (no downstep). Returns `(parsed, error_reason)`."""
    try:
        parsed = W2.validate_toned_text(text, expected_style="unicode", label=label)
    except (W2.ToneConsistencyError, ValueError):
        return None, "invalid_toned_text"
    try:
        W2._assert_zero_downstep(text, parsed, label=label)
    except (W2.ToneConsistencyError, ValueError):
        return None, "downstep_present"
    return parsed, None


def _get_slot_grid(k: int) -> tuple[dict[str, Any], ...]:
    if int(k) == 6:
        return RAFT_K6_SLOT_GRID
    if int(k) == 8:
        return RAFT_K8_SLOT_GRID
    raise ValueError(f"Unsupported rollout k={k!r}; expected 6 or 8")


# ---------------------------------------------------------------------------
# 1. Build Stage 3.1 RAFT Prompt Pool (4-Layer Anti-Leakage + Length Strat)
# ---------------------------------------------------------------------------
def build_raft_prompt_pool(
    *,
    waxal_train_txts_dir: Path | str | None = None,
    waxal_train_data_lst: Path | str | None = None,
    extra_asante_jsonl: Path | str | None = None,
    dev_txts_dir: Path | str | None = None,
    dev_data_lst: Path | str | None = None,
    eval30_json: Path | str | Sequence[Path | str] | None = None,
    eval220_tsv: Path | str | None = None,
    cf40_json: Path | str | Sequence[Path | str] | None = None,
    waxal_test_parquet: Path | str | None = None,
    staged_refs_manifest: Path | str | None = None,
    extra_exclude_ids: Sequence[str] | str = DEFAULT_EXTRA_EXCLUDE_IDS,
    target_count: int = DEFAULT_TARGET_COUNT,
    waxal_ratio: float = DEFAULT_WAXAL_RATIO,
    seed: int = DEFAULT_PROMPT_SEED,
    out_jsonl: Path | str | None = None,
    stats_json: Path | str | None = None,
) -> dict[str, Any]:
    """Build a leakage-free, length-stratified Asante Twi prompt pool for Stage 3.1 RAFT.

    Enforces 4-layer anti-leakage:
      1. Eval-30 + Eval-220 + optional WAXAL test parquet (exact normalized + 25-char substring
         via `wave2_tone_extractor.ExclusionIndex`).
      2. CF-40 (`minimal_pairs_40_toned.json` and/or `counterfactual_pairs_40.json`), excluding
         BOTH `original_text` and `counterfactual_text` untoned (exact + 15-char substring).
      3. Held-out `dev` split (all IDs & texts) + all staged ref IDs/texts + `extra_exclude_ids`.
      4. Reject Fante (`EX.is_fante_utterance`), non-Latin, control-char/malformed, zero-TBU,
         duplicate normalized text, and any text failing `W2.validate_toned_text(..., "unicode")`
         or `W2._assert_zero_downstep(...)`.

    Stratifies into `short` (`4-9` words, `20%`), `medium` (`10-22` words, `50%`), and `long`
    (`23-40` words, `30%`), targeting `75%` WAXAL train + `25%` extra Asante (gracefully `100%`
    WAXAL when `extra_asante_jsonl` is omitted or sparse) with deterministic seeded backfill.
    """
    if waxal_train_txts_dir is None and waxal_train_data_lst is None:
        raise ValueError("Provide at least one of waxal_train_txts_dir or waxal_train_data_lst")
    if int(target_count) <= 0:
        raise ValueError(f"target_count must be > 0, got {target_count}")
    if not (0.0 < float(waxal_ratio) <= 1.0):
        raise ValueError(f"waxal_ratio must be in (0.0, 1.0], got {waxal_ratio}")

    # Build 4-layer ExclusionIndex + ID blocklists
    excl_idx = EX.ExclusionIndex(min_sentence_chars=25)

    for idx_e, ep in enumerate(_coerce_path_list(eval30_json)):
        src_name = "eval30" if idx_e == 0 else f"eval30_{idx_e}"
        excl_idx.add_source(src_name, _load_all_exclusion_texts(ep, include_cf_sides=False), min_sentence_chars=25)

    if eval220_tsv is not None:
        excl_idx.add_source(
            "eval220",
            _load_all_exclusion_texts(eval220_tsv, include_cf_sides=False),
            min_sentence_chars=25,
        )

    if waxal_test_parquet is not None:
        excl_idx.add_source(
            "waxal_test",
            _load_all_exclusion_texts(waxal_test_parquet, include_cf_sides=False),
            min_sentence_chars=25,
        )

    cf40_all_texts: list[str] = []
    for cp in _coerce_path_list(cf40_json):
        cf40_all_texts.extend(_load_all_exclusion_texts(cp, include_cf_sides=True))
    if cf40_all_texts:
        excl_idx.add_source("cf40", cf40_all_texts, min_sentence_chars=15)

    # Layer 3: held-out dev split IDs & texts + ref IDs & texts + extra_exclude_ids
    dev_ids: set[str] = set()
    dev_texts: list[str] = []
    dev_files = _collect_jsonl_files_from_dir_or_lst(dev_txts_dir, dev_data_lst, label="dev")
    for df in dev_files:
        for row in W2.load_jsonl(df):
            rid = str(row.get("id") or "").strip()
            if rid:
                dev_ids.add(rid)
            orig_id = str(row.get("orig_id") or "").strip()
            if orig_id:
                dev_ids.add(orig_id)
            txt = _extract_toned_text_from_row(row) or str(row.get("untoned_text") or "").strip()
            if txt:
                dev_texts.append(W2.strip_surface_tones(txt))
    if dev_texts:
        excl_idx.add_source("dev_split", dev_texts, min_sentence_chars=25)

    ref_ids: set[str] = set()
    ref_texts: list[str] = []
    if staged_refs_manifest is not None:
        staged_refs = _load_staged_refs(staged_refs_manifest)
        for rid, spec in staged_refs.items():
            ref_ids.add(rid)
            utt_id = str(spec.get("utt_id") or "").strip()
            if utt_id:
                ref_ids.add(utt_id)
            rtxt = str(spec.get("ref_text") or spec.get("text") or "").strip()
            if not rtxt and spec.get("ref_txt") and Path(str(spec["ref_txt"])).is_file():
                rtxt = Path(str(spec["ref_txt"])).read_text(encoding="utf-8").strip()
            if rtxt:
                ref_texts.append(W2.strip_surface_tones(rtxt))
    if ref_texts:
        excl_idx.add_source("staged_refs", ref_texts, min_sentence_chars=15)

    extra_excl_id_set = _coerce_id_set(extra_exclude_ids)

    # Load candidate rows from WAXAL train and optional extra Asante JSONL
    waxal_files = _collect_jsonl_files_from_dir_or_lst(
        waxal_train_txts_dir,
        waxal_train_data_lst,
        label="waxal_train",
    )
    raw_sources: list[tuple[str, list[dict[str, Any]]]] = []
    waxal_rows: list[dict[str, Any]] = []
    for wf in waxal_files:
        waxal_rows.extend(W2.load_jsonl(wf))
    raw_sources.append(("waxal_train", waxal_rows))

    extra_rows: list[dict[str, Any]] = []
    if extra_asante_jsonl is not None:
        ep = Path(extra_asante_jsonl)
        if not ep.is_file():
            raise FileNotFoundError(f"extra_asante_jsonl not found: {ep}")
        extra_rows = W2.load_jsonl(ep)
        raw_sources.append(("extra_asante", extra_rows))

    # Filter candidates through all 4 anti-leakage + hygiene + length layers
    rejections: Counter[str] = Counter()
    seen_norm_texts: set[str] = set()
    seen_orig_ids: set[str] = set()
    eligible_by_source_bucket: dict[str, dict[str, list[dict[str, Any]]]] = {
        "waxal_train": {b: [] for b in LENGTH_BUCKET_ORDER},
        "extra_asante": {b: [] for b in LENGTH_BUCKET_ORDER},
    }

    for src_name, rows in raw_sources:
        for row_idx, row in enumerate(rows):
            orig_id = str(row.get("id") or row.get("orig_id") or f"{src_name}_{row_idx:06d}").strip()
            split_val = str(row.get("split") or "").strip().lower()
            if split_val and split_val in _NON_TRAIN_SPLITS:
                rejections["non_train_split"] += 1
                continue

            # Layer 3: ID blocklists (dev, staged refs, extra_exclude_ids)
            if orig_id in dev_ids:
                rejections["leak_dev_id"] += 1
                continue
            if _id_matches_excluded(orig_id, ref_ids):
                rejections["leak_ref_id"] += 1
                continue
            if _id_matches_excluded(orig_id, extra_excl_id_set):
                rejections["extra_exclude_id"] += 1
                continue

            toned_text = _extract_toned_text_from_row(row)
            if not toned_text or _has_control_chars(toned_text):
                rejections["malformed_text"] += 1
                continue

            untoned_text = W2.strip_surface_tones(toned_text).strip()
            if not untoned_text:
                rejections["malformed_text"] += 1
                continue

            # Layer 4: Latin script, TBU presence, Fante/non-Asante dialect
            if not EX.is_latin_text(untoned_text):
                rejections["non_latin"] += 1
                continue
            if len(W2.find_akan_tbu_positions(untoned_text)) == 0:
                rejections["zero_tbu"] += 1
                continue

            dialect_val = str(row.get("dialect") or "").strip()
            if dialect_val and any(d in dialect_val.lower() for d in ("akuapem", "akuapim", "fante", "fanti")):
                rejections["non_asante_dialect"] += 1
                continue
            if EX.is_fante_utterance(
                untoned_text,
                dialect=dialect_val or None,
                source=str(row.get("source") or "") or None,
                speaker_id=str(row.get("speaker_id") or row.get("speaker") or "") or None,
            ):
                rejections["fante"] += 1
                continue

            # Layers 1, 2, 3 text-based anti-leakage via ExclusionIndex
            leak_hit = excl_idx.check(untoned_text)
            if leak_hit is not None:
                primary_src = str(leak_hit["sources"][0]) if leak_hit.get("sources") else "unknown"
                rejections[f"leak_{primary_src}"] += 1
                continue

            # Layer 4: Pure 2-class Unicode tone validity + zero downstep
            parsed, tone_err = _validate_pure_2cl_unicode(toned_text, label=f"{src_name}[{orig_id}]")
            if tone_err is not None or parsed is None:
                rejections[tone_err or "invalid_toned_text"] += 1
                continue

            # Layer 4: Normalized text + ID deduplication
            norm_key = EX.normalize_for_match(untoned_text)
            if not norm_key:
                rejections["malformed_text"] += 1
                continue
            if norm_key in seen_norm_texts:
                rejections["duplicate_text"] += 1
                continue
            if orig_id in seen_orig_ids:
                rejections["duplicate_id"] += 1
                continue

            # Length stratification range check (4..40 words)
            wc = _count_words(untoned_text)
            bucket = _assign_length_bucket(wc)
            if bucket is None:
                rejections["too_short" if wc < LENGTH_BUCKETS["short"][0] else "too_long"] += 1
                continue

            seen_norm_texts.add(norm_key)
            seen_orig_ids.add(orig_id)
            eligible_by_source_bucket[src_name][bucket].append(
                {
                    "orig_id": orig_id,
                    "source": src_name,
                    "orig_source": str(row.get("source") or src_name),
                    "length_bucket": bucket,
                    "word_count": int(wc),
                    "char_count": int(len(untoned_text)),
                    "tbu_count": int(parsed["total_tbu_count"]),
                    "text": toned_text,
                    "toned_text": toned_text,
                    "untoned_text": untoned_text,
                    "tone_style": "unicode",
                    "language_id": W2.OMNIVOICE_LANG_ID,
                }
            )

    # Deterministic sort + seeded shuffle per (source, bucket)
    rng = random.Random(int(seed))
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        "waxal_train": {},
        "extra_asante": {},
    }
    for src_name in ("waxal_train", "extra_asante"):
        for b in LENGTH_BUCKET_ORDER:
            cands = sorted(
                eligible_by_source_bucket[src_name][b],
                key=lambda r: (r["orig_id"], r["untoned_text"]),
            )
            rng.shuffle(cands)
            pools[src_name][b] = cands

    total_extra_eligible = sum(len(pools["extra_asante"][b]) for b in LENGTH_BUCKET_ORDER)
    total_waxal_eligible = sum(len(pools["waxal_train"][b]) for b in LENGTH_BUCKET_ORDER)
    total_eligible = total_waxal_eligible + total_extra_eligible

    # Target per-bucket counts summing to target_count
    n_target = int(target_count)
    n_short = int(round(n_target * LENGTH_BUCKETS["short"][2]))
    n_long = int(round(n_target * LENGTH_BUCKETS["long"][2]))
    n_medium = max(0, n_target - n_short - n_long)
    bucket_targets = {"short": n_short, "medium": n_medium, "long": n_long}

    eff_extra_ratio = (1.0 - float(waxal_ratio)) if total_extra_eligible > 0 else 0.0

    selected: list[dict[str, Any]] = []
    used_counts_by_bucket: dict[str, int] = {b: 0 for b in LENGTH_BUCKET_ORDER}
    backfill_within_bucket = 0
    backfill_cross_bucket = 0

    # Primary stratified sampling per bucket (honoring 75% WAXAL / 25% extra within each bucket)
    for b in LENGTH_BUCKET_ORDER:
        q_b = bucket_targets[b]
        q_extra = int(round(q_b * eff_extra_ratio))
        q_waxal = q_b - q_extra

        w_pool = pools["waxal_train"][b]
        e_pool = pools["extra_asante"][b]

        take_e = min(q_extra, len(e_pool))
        take_w = min(q_waxal, len(w_pool))

        chosen_b = e_pool[:take_e] + w_pool[:take_w]
        del e_pool[:take_e]
        del w_pool[:take_w]

        # Within-bucket backfill from whichever source still has rows
        shortfall = q_b - len(chosen_b)
        if shortfall > 0:
            add_w = min(shortfall, len(w_pool))
            if add_w > 0:
                chosen_b.extend(w_pool[:add_w])
                del w_pool[:add_w]
                backfill_within_bucket += add_w
                shortfall -= add_w
        if shortfall > 0:
            add_e = min(shortfall, len(e_pool))
            if add_e > 0:
                chosen_b.extend(e_pool[:add_e])
                del e_pool[:add_e]
                backfill_within_bucket += add_e

        selected.extend(chosen_b)
        used_counts_by_bucket[b] = len(chosen_b)

    # Cross-bucket backfill if any bucket was short of its target quota
    global_shortfall = n_target - len(selected)
    if global_shortfall > 0:
        # Prefer medium -> long -> short; honor remaining WAXAL/extra source preference
        rem_waxal: list[dict[str, Any]] = []
        rem_extra: list[dict[str, Any]] = []
        for b in ("medium", "long", "short"):
            rem_waxal.extend(pools["waxal_train"][b])
            rem_extra.extend(pools["extra_asante"][b])

        cur_extra = sum(1 for r in selected if r["source"] == "extra_asante")
        target_extra_total = int(round(min(n_target, total_eligible) * eff_extra_ratio))
        need_extra = max(0, min(global_shortfall, target_extra_total - cur_extra, len(rem_extra)))
        if need_extra > 0:
            selected.extend(rem_extra[:need_extra])
            del rem_extra[:need_extra]
            backfill_cross_bucket += need_extra
            global_shortfall -= need_extra

        if global_shortfall > 0 and rem_waxal:
            add_w = min(global_shortfall, len(rem_waxal))
            selected.extend(rem_waxal[:add_w])
            del rem_waxal[:add_w]
            backfill_cross_bucket += add_w
            global_shortfall -= add_w

        if global_shortfall > 0 and rem_extra:
            add_e = min(global_shortfall, len(rem_extra))
            selected.extend(rem_extra[:add_e])
            del rem_extra[:add_e]
            backfill_cross_bucket += add_e

    # Final deterministic shuffle so chunks get mixed lengths & sources, then assign dot-free prompt_ids
    rng.shuffle(selected)
    final_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, 1):
        pid = f"raft_p{idx:04d}"
        if not _is_dot_free_id(pid):
            raise ValueError(f"Generated prompt_id is not dot-free: {pid!r}")
        rec = {
            "prompt_id": pid,
            "id": pid,
            **item,
        }
        final_rows.append(rec)

    if out_jsonl is not None:
        W2.write_jsonl_atomic(out_jsonl, final_rows)

    selected_by_source = Counter(r["source"] for r in final_rows)
    selected_by_bucket = Counter(r["length_bucket"] for r in final_rows)
    stats: dict[str, Any] = {
        "target_count": int(n_target),
        "actual_count": int(len(final_rows)),
        "seed": int(seed),
        "waxal_ratio_target": float(waxal_ratio),
        "effective_extra_ratio_target": float(eff_extra_ratio),
        "input_counts": {
            "waxal_train": int(len(waxal_rows)),
            "extra_asante": int(len(extra_rows)),
        },
        "eligible_counts": {
            "total": int(total_eligible),
            "waxal_train": int(total_waxal_eligible),
            "extra_asante": int(total_extra_eligible),
            "by_source_bucket": {
                src: {b: int(len(eligible_by_source_bucket[src][b])) for b in LENGTH_BUCKET_ORDER}
                for src in ("waxal_train", "extra_asante")
            },
        },
        "selected_counts": {
            "total": int(len(final_rows)),
            "by_source": {k: int(v) for k, v in sorted(selected_by_source.items())},
            "by_bucket": {b: int(selected_by_bucket.get(b, 0)) for b in LENGTH_BUCKET_ORDER},
            "bucket_targets": bucket_targets,
            "backfill_within_bucket": int(backfill_within_bucket),
            "backfill_cross_bucket": int(backfill_cross_bucket),
        },
        "rejection_counts": {k: int(v) for k, v in sorted(rejections.items())},
        "exclusion_summary": {
            "text_sources": excl_idx.source_counts,
            "n_dev_ids": int(len(dev_ids)),
            "n_ref_ids": int(len(ref_ids)),
            "n_extra_exclude_ids": int(len(extra_excl_id_set)),
        },
        "out_jsonl": str(Path(out_jsonl).resolve()) if out_jsonl is not None else None,
        "created_utc": W2._utc_now(),
    }

    if stats_json is not None:
        W2.write_json_atomic(stats_json, stats)

    return {
        "prompts": final_rows,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# 2. Build Stage 3.1 RAFT Rollout Manifest (K=6 or K=8, Chunked L4 Resume)
# ---------------------------------------------------------------------------
def build_raft_rollout_manifest(
    *,
    prompts_jsonl: Path | str,
    staged_refs_manifest: Path | str,
    out_manifest: Path | str,
    wav_dir: Path | str,
    token_dir: Path | str,
    k: int = 6,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_dir: Path | str | None = None,
    base_seed: int = DEFAULT_ROLLOUT_BASE_SEED,
) -> dict[str, Any]:
    """Emit a `wave3_bo8_worker.py`-ready rollout manifest (and optional per-chunk manifests)."""
    slot_grid = _get_slot_grid(int(k))
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

    prompts = W2.load_jsonl(prompts_jsonl)
    if not prompts:
        raise ValueError(f"prompts_jsonl is empty: {prompts_jsonl}")

    staged_refs = _load_staged_refs(staged_refs_manifest)
    required_ref_ids = sorted({str(s["ref_id"]) for s in slot_grid})
    missing_refs = [rid for rid in required_ref_ids if rid not in staged_refs]
    if missing_refs:
        raise KeyError(
            f"staged_refs_manifest ({staged_refs_manifest}) is missing required refs: {missing_refs} "
            f"(available: {sorted(staged_refs.keys())})"
        )
    active_refs = {rid: dict(staged_refs[rid]) for rid in required_ref_ids}

    wav_root = Path(wav_dir).resolve()
    tok_root = Path(token_dir).resolve()

    jobs: list[dict[str, Any]] = []
    seen_job_ids: set[str] = set()
    chunks_map: dict[int, list[dict[str, Any]]] = {}

    for p_idx, prow in enumerate(prompts):
        prompt_id = str(prow.get("prompt_id") or prow.get("id") or f"raft_p{p_idx + 1:04d}").strip()
        if not _is_dot_free_id(prompt_id):
            raise ValueError(f"Prompt at index {p_idx} has non-dot-free prompt_id: {prompt_id!r}")

        toned_text = _extract_toned_text_from_row(prow)
        parsed, tone_err = _validate_pure_2cl_unicode(toned_text, label=f"prompt:{prompt_id}")
        if tone_err is not None or parsed is None:
            raise W2.ToneConsistencyError(f"Prompt {prompt_id!r} failed pure 2-class validation: {tone_err}")

        untoned_text = str(prow.get("untoned_text") or W2.strip_surface_tones(toned_text)).strip()
        wc = _parse_int(prow.get("word_count"))
        if wc is None or wc <= 0:
            wc = _count_words(untoned_text)

        is_short = wc <= SHORT_PROMPT_MAX_WORDS
        min_duration_s = SHORT_PROMPT_MIN_DURATION_S if is_short else DEFAULT_MIN_DURATION_S
        min_voiced_frac = SHORT_PROMPT_MIN_VOICED_FRAC if is_short else None
        max_retries = 2 if is_short else 0
        chunk_idx = int(p_idx // int(chunk_size))

        for spec in slot_grid:
            slot = int(spec["slot"])
            job_id = f"{prompt_id}_s{slot}"
            if not _is_dot_free_id(job_id):
                raise ValueError(f"Generated job_id is not dot-free: {job_id!r}")
            if job_id in seen_job_ids:
                raise ValueError(f"Duplicate job_id generated: {job_id!r}")
            seen_job_ids.add(job_id)

            job = {
                "job_id": job_id,
                "phase": "stage31_raft_rollout",
                "prompt_id": prompt_id,
                "orig_id": prow.get("orig_id"),
                "source": prow.get("source"),
                "length_bucket": prow.get("length_bucket") or _assign_length_bucket(wc),
                "word_count": int(wc),
                "slot": slot,
                "preset": str(spec["preset"]),
                "ref_id": str(spec["ref_id"]),
                "text": toned_text,
                "untoned_text": untoned_text,
                "seed": int(base_seed) + p_idx * 100 + slot * 17,
                "num_step": int(spec["num_step"]),
                "guidance_scale": float(spec["guidance_scale"]),
                "t_shift": float(spec["t_shift"]),
                "speed": float(spec["speed"]),
                "class_temperature": float(spec["class_temperature"]),
                "position_temperature": float(spec["position_temperature"]),
                "layer_penalty_factor": float(spec["layer_penalty_factor"]),
                "denoise": False,
                "min_duration_s": float(min_duration_s),
                "duration_override": None,
                "min_voiced_frac": min_voiced_frac,
                "max_retries": int(max_retries),
                "save_tokens": True,
                "wav_path": str(wav_root / f"{job_id}.wav"),
                "token_path": str(tok_root / f"{job_id}.npy"),
                "chunk_idx": chunk_idx,
            }
            jobs.append(job)
            chunks_map.setdefault(chunk_idx, []).append(job)

    full_manifest = {
        "k": int(k),
        "n_prompts": int(len(prompts)),
        "n_jobs": int(len(jobs)),
        "chunk_size": int(chunk_size),
        "n_chunks": int(len(chunks_map)),
        "base_seed": int(base_seed),
        "refs": active_refs,
        "jobs": jobs,
    }
    out_manifest_p = W2.write_json_atomic(out_manifest, full_manifest)

    chunk_paths: list[str] = []
    if chunk_dir is not None:
        cdir = Path(chunk_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        for c_idx in sorted(chunks_map.keys()):
            c_jobs = chunks_map[c_idx]
            c_prompts = len({j["prompt_id"] for j in c_jobs})
            c_payload = {
                "k": int(k),
                "chunk_idx": int(c_idx),
                "n_prompts": int(c_prompts),
                "n_jobs": int(len(c_jobs)),
                "refs": active_refs,
                "jobs": c_jobs,
            }
            cp = W2.write_json_atomic(cdir / f"chunk_{c_idx:03d}.json", c_payload)
            chunk_paths.append(str(cp.resolve()))

    return {
        "out_manifest": str(out_manifest_p.resolve()),
        "k": int(k),
        "n_prompts": int(len(prompts)),
        "n_jobs": int(len(jobs)),
        "chunk_size": int(chunk_size),
        "n_chunks": int(len(chunks_map)),
        "chunk_manifests": chunk_paths,
        "refs": sorted(active_refs.keys()),
        "created_utc": W2._utc_now(),
    }


# ---------------------------------------------------------------------------
# 3. Pack Zero-Roundtrip RAFT WebDataset Shards (.tar + .jsonl + data.lst)
# ---------------------------------------------------------------------------
def _load_telemetry_map(telemetry_jsonl: Path | str | Sequence[Path | str]) -> dict[str, dict[str, Any]]:
    """Load worker telemetry JSONL(s) keyed by `job_id` (preferring latest ok record on resume)."""
    paths = _coerce_path_list(telemetry_jsonl)
    if not paths:
        raise ValueError("At least one telemetry_jsonl path is required")
    by_id: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"telemetry_jsonl not found: {p}")
        for row in W2.load_jsonl(p):
            jid = str(row.get("job_id") or "").strip()
            if not jid:
                continue
            prev = by_id.get(jid)
            if prev is None or row.get("status") == "ok" or prev.get("status") != "ok":
                by_id[jid] = row
    return by_id


def _is_winner_admitted(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Determine admission status from selector v2 (`raft_admitted`/`admitted`) or v1 (`hard_gate_pass`)."""
    sel = _parse_bool(row.get("bo8_selected"))
    if sel is False:
        return False, "not_selected"
    if str(row.get("error") or "").strip():
        return False, "row_error"
    for col in ("raft_admitted", "admitted", "hard_gate_pass"):
        if col in row and str(row.get(col) or "").strip() != "":
            flag = _parse_bool(row.get(col))
            if flag is True:
                return True, col
            return False, "not_admitted"
    return False, "missing_admission_flag"


def pack_raft_shards(
    *,
    winners_csv: Path | str,
    telemetry_jsonl: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    num_shards: int = MIN_SHARDS_DEFAULT,
    allow_few_shards: bool = False,
    only_admitted: bool = True,
    max_trim_removed_s: float = DEFAULT_MAX_TRIM_REMOVED_S,
    min_trim_kept_ratio: float = DEFAULT_MIN_TRIM_KEPT_RATIO,
    max_raw_tail_drop_db: float = DEFAULT_MAX_RAW_TAIL_DROP_DB,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_duration_mismatch_s: float = DEFAULT_MAX_DURATION_MISMATCH_S,
    frame_rate: float = HIGGS_FRAME_RATE,
) -> dict[str, Any]:
    """Validate winners + telemetry + raw `(8, T)` Higgs `.npy` files and pack OmniVoice shards."""
    if int(num_shards) <= 0:
        raise ValueError(f"num_shards must be > 0, got {num_shards}")
    if int(num_shards) < MIN_SHARDS_DEFAULT and not allow_few_shards:
        raise ValueError(
            f"num_shards ({num_shards}) < {MIN_SHARDS_DEFAULT}; OmniVoice WebDataset training "
            f"requires >= {MIN_SHARDS_DEFAULT} shards (pass allow_few_shards=True only for tiny tests)"
        )
    if float(frame_rate) <= 0.0:
        raise ValueError(f"frame_rate must be > 0, got {frame_rate}")

    w_path = Path(winners_csv)
    if not w_path.is_file():
        raise FileNotFoundError(f"winners_csv not found: {w_path}")
    with open(w_path, encoding="utf-8", newline="") as fh:
        winner_rows = list(csv.DictReader(fh))

    tel_map = _load_telemetry_map(telemetry_jsonl)

    rejection_counts: Counter[str] = Counter()
    rejection_examples: dict[str, list[str]] = {}

    def _reject(reason: str, sample_id: str) -> None:
        rejection_counts[reason] += 1
        ex_list = rejection_examples.setdefault(reason, [])
        if len(ex_list) < 5:
            ex_list.append(sample_id)

    kept_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(winner_rows):
        sample_id = str(row.get("job_id") or row.get("id") or "").strip()
        label_id = sample_id or f"row_{idx}"

        # 1. Selector admission gate
        if only_admitted:
            admitted, adm_reason = _is_winner_admitted(row)
            if not admitted:
                _reject(adm_reason, label_id)
                continue
        else:
            if str(row.get("error") or "").strip():
                _reject("row_error", label_id)
                continue

        # 2. Dot-free unique sample ID (WebDataset key invariant)
        if not _is_dot_free_id(sample_id):
            _reject("invalid_sample_id", label_id)
            continue
        if sample_id in seen_ids:
            _reject("duplicate_sample_id", sample_id)
            continue

        # 3. Telemetry hygiene gates
        tel = tel_map.get(sample_id)
        if tel is None:
            _reject("missing_telemetry", sample_id)
            continue
        if str(tel.get("status") or "").strip().lower() != "ok":
            _reject("telemetry_not_ok", sample_id)
            continue

        tok_meta = tel.get("token_meta") if isinstance(tel.get("token_meta"), Mapping) else {}
        token_chunks = _parse_int(
            tel.get("token_chunks") if tel.get("token_chunks") is not None else tok_meta.get("token_chunks")
        )
        if token_chunks != 1:
            _reject("token_chunks_ne_1", sample_id)
            continue

        stripped_frames = _parse_int(
            tel.get("stripped_prompt_frames")
            if tel.get("stripped_prompt_frames") is not None
            else tok_meta.get("stripped_prompt_frames")
        )
        if stripped_frames is None or stripped_frames != 0:
            _reject("stripped_prompt_frames_nonzero", sample_id)
            continue

        raw_dur = _parse_float(tel.get("raw_duration_s"))
        trim_dur = _parse_float(tel.get("trimmed_duration_s"))
        if raw_dur is None or raw_dur <= 0.0 or trim_dur is None or trim_dur <= 0.0:
            _reject("missing_duration_telemetry", sample_id)
            continue

        trim_removed = _parse_float(tel.get("trim_removed_s"))
        if trim_removed is None:
            trim_removed = raw_dur - trim_dur
        if trim_removed > float(max_trim_removed_s):
            _reject("excess_trim_removed", sample_id)
            continue

        raw_cliff_flag = _parse_bool(tel.get("raw_is_hard_tail_cliff"))
        if raw_cliff_flag is None:
            _reject("missing_raw_tail_cliff_telemetry", sample_id)
            continue
        if raw_cliff_flag is True:
            _reject("raw_hard_tail_cliff", sample_id)
            continue

        raw_drop_db = _parse_float(tel.get("raw_tail_max_20ms_drop_db"))
        if raw_drop_db is None:
            _reject("missing_raw_tail_drop_telemetry", sample_id)
            continue
        if raw_drop_db > float(max_raw_tail_drop_db):
            _reject("excess_raw_tail_drop_db", sample_id)
            continue

        # 4. Raw (8, T) int16 Higgs .npy file hygiene gates
        tok_path_raw = str(row.get("token_path") or tel.get("token_path") or "").strip()
        if not tok_path_raw:
            _reject("missing_token_npy", sample_id)
            continue
        tok_path = Path(tok_path_raw)
        if not tok_path.is_file():
            _reject("missing_token_npy", sample_id)
            continue

        try:
            arr = np.load(str(tok_path), allow_pickle=False)
        except Exception:
            _reject("corrupt_token_npy", sample_id)
            continue

        if (
            not isinstance(arr, np.ndarray)
            or arr.ndim != 2
            or int(arr.shape[0]) != HIGGS_NUM_CODEBOOKS
            or arr.dtype != np.int16
        ):
            _reject("invalid_token_shape_or_dtype", sample_id)
            continue

        n_frames = int(arr.shape[1])
        if n_frames < int(min_tokens) or n_frames > int(max_tokens):
            _reject("token_length_out_of_range", sample_id)
            continue

        if int(arr.min()) < 0 or int(arr.max()) > HIGGS_VOCAB_MAX_VALID:
            _reject("token_value_out_of_range", sample_id)
            continue

        tok_dur_s = float(n_frames) / float(frame_rate)
        if abs(tok_dur_s - raw_dur) > float(max_duration_mismatch_s):
            _reject("token_raw_duration_mismatch", sample_id)
            continue

        if (trim_dur / tok_dur_s) < float(min_trim_kept_ratio):
            _reject("low_trim_kept_ratio", sample_id)
            continue

        # 5. Pure 2-class Unicode Twi text validation
        text = _extract_toned_text_from_row(row)
        if not text:
            _reject("missing_text", sample_id)
            continue
        parsed, tone_err = _validate_pure_2cl_unicode(text, label=f"pack:{sample_id}")
        if tone_err is not None or parsed is None:
            _reject(tone_err or "invalid_toned_text", sample_id)
            continue

        # Slot & ref_id metadata
        slot_val = _parse_int(row.get("slot"))
        if slot_val is None:
            m_slot = _SLOT_SUFFIX_RE.search(sample_id)
            slot_val = int(m_slot.group(1)) if m_slot else 0
        ref_id = str(row.get("ref_id") or tel.get("ref_id") or "").strip()

        seen_ids.add(sample_id)
        kept_items.append(
            {
                "id": sample_id,
                "text": text,
                "arr": np.ascontiguousarray(arr, dtype=np.int16),
                "num_tokens": n_frames,
                "audio_duration": round(tok_dur_s, 4),
                "ref_id": ref_id,
                "slot": int(slot_val),
            }
        )

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "raft_dataset_manifest.json"

    base_manifest: dict[str, Any] = {
        "out_dir": out_root.as_posix(),
        "winners_csv": str(w_path.resolve()),
        "only_admitted": bool(only_admitted),
        "frame_rate": float(frame_rate),
        "gate_thresholds": {
            "max_trim_removed_s": float(max_trim_removed_s),
            "min_trim_kept_ratio": float(min_trim_kept_ratio),
            "max_raw_tail_drop_db": float(max_raw_tail_drop_db),
            "min_tokens": int(min_tokens),
            "max_tokens": int(max_tokens),
            "max_duration_mismatch_s": float(max_duration_mismatch_s),
        },
        "total_candidates": int(len(winner_rows)),
        "total_kept": int(len(kept_items)),
        "total_rejected": int(len(winner_rows) - len(kept_items)),
        "rejection_breakdown": {k: int(v) for k, v in sorted(rejection_counts.items())},
        "rejection_examples": {k: v for k, v in sorted(rejection_examples.items())},
        "created_utc": W2._utc_now(),
    }

    if not kept_items:
        W2.write_json_atomic(manifest_path, {**base_manifest, "num_shards": 0, "shards": []})
        raise ValueError(
            f"0/{len(winner_rows)} RAFT candidates passed token-hygiene gates. "
            f"Rejection breakdown: {dict(sorted(rejection_counts.items()))}"
        )

    if len(kept_items) < int(num_shards):
        if not allow_few_shards:
            W2.write_json_atomic(manifest_path, {**base_manifest, "num_shards": 0, "shards": []})
            raise ValueError(
                f"Only {len(kept_items)} kept samples cannot populate {num_shards} non-empty shards "
                f"(pass allow_few_shards=True for small test runs)"
            )
        eff_num_shards = len(kept_items)
    else:
        eff_num_shards = int(num_shards)

    audios_dir = out_root / "train" / "audios"
    txts_dir = out_root / "train" / "txts"
    audios_dir.mkdir(parents=True, exist_ok=True)
    txts_dir.mkdir(parents=True, exist_ok=True)

    # Round-robin shard distribution so every shard is populated and evenly balanced
    shard_buckets: list[list[dict[str, Any]]] = [[] for _ in range(eff_num_shards)]
    for i, item in enumerate(kept_items):
        shard_buckets[i % eff_num_shards].append(item)

    data_lst_lines: list[str] = []
    shard_records: list[dict[str, Any]] = []
    total_tokens = 0
    total_seconds = 0.0

    for shard_idx, bucket in enumerate(shard_buckets):
        tar_path = (audios_dir / f"shard-{shard_idx:06d}.tar").resolve()
        jsonl_path = (txts_dir / f"shard-{shard_idx:06d}.jsonl").resolve()
        tmp_tar = tar_path.with_name(f"{tar_path.name}.tmp.{os.getpid()}")

        jsonl_rows: list[dict[str, Any]] = []
        shard_secs = 0.0
        shard_tokens = 0

        with tarfile.open(tmp_tar, mode="w") as tf:
            for item in bucket:
                sid = item["id"]
                arr_c = np.ascontiguousarray(item["arr"], dtype=np.int16)
                buf = io.BytesIO()
                np.save(buf, arr_c, allow_pickle=False)
                npy_bytes = buf.getvalue()

                ti = tarfile.TarInfo(name=f"{sid}.npy")
                ti.size = len(npy_bytes)
                ti.mtime = 0
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(npy_bytes))

                dur_val = float(item["audio_duration"])
                row_out: dict[str, Any] = {
                    "id": sid,
                    "text": item["text"],
                    "language_id": W2.OMNIVOICE_LANG_ID,
                    "num_tokens": int(item["num_tokens"]),
                    "audio_duration": dur_val,
                    "duration": dur_val,
                    "tone_style": "unicode",
                    "source": "raft_bon",
                    "ref_id": item["ref_id"],
                    "slot": int(item["slot"]),
                }
                forbidden_hit = FORBIDDEN_JSONL_KEYS & set(row_out.keys())
                if forbidden_hit:
                    raise AssertionError(f"Forbidden OmniVoice keys present in JSONL row: {sorted(forbidden_hit)}")

                jsonl_rows.append(row_out)
                shard_secs += dur_val
                shard_tokens += int(item["num_tokens"])

        os.replace(tmp_tar, tar_path)
        W2.write_jsonl_atomic(jsonl_path, jsonl_rows)

        data_lst_lines.append(
            f"{tar_path.as_posix()} {jsonl_path.as_posix()} {len(jsonl_rows)} {shard_secs:.3f}"
        )
        shard_records.append(
            {
                "shard_idx": int(shard_idx),
                "tar_path": tar_path.as_posix(),
                "tar_sha256": _sha256_file(tar_path),
                "jsonl_path": jsonl_path.as_posix(),
                "jsonl_sha256": _sha256_file(jsonl_path),
                "count": int(len(jsonl_rows)),
                "tokens": int(shard_tokens),
                "seconds": round(shard_secs, 3),
            }
        )
        total_tokens += shard_tokens
        total_seconds += shard_secs

    data_lst_path = (out_root / "train" / "data.lst").resolve()
    W2.write_text_atomic(data_lst_path, "\n".join(data_lst_lines) + "\n")

    by_ref = Counter(item["ref_id"] for item in kept_items)
    by_slot = Counter(int(item["slot"]) for item in kept_items)

    manifest = {
        **base_manifest,
        "train_data_lst": data_lst_path.as_posix(),
        "data_lst_sha256": _sha256_file(data_lst_path),
        "num_shards": int(eff_num_shards),
        "total_tokens": int(total_tokens),
        "total_seconds": round(total_seconds, 3),
        "by_ref_id": {k: int(v) for k, v in sorted(by_ref.items())},
        "by_slot": {str(k): int(v) for k, v in sorted(by_slot.items())},
        "shards": shard_records,
    }
    W2.write_json_atomic(manifest_path, manifest)
    return manifest


# ---------------------------------------------------------------------------
# 4. Build OmniVoice RAFT + Real-V3 Mix data_config.json
# ---------------------------------------------------------------------------
def _solve_mix_repeats(
    raft_seconds: float,
    real_seconds: float,
    target_raft_ratio: float,
    max_repeat: int,
) -> tuple[int, int, float]:
    """Find smallest integer `(repeat_raft, repeat_real)` in `1..max_repeat` matching `target_raft_ratio`."""
    best_pair: tuple[int, int] = (1, 1)
    best_ratio = raft_seconds / (raft_seconds + real_seconds)
    best_key: tuple[float, int, int] | None = None

    for r_raft in range(1, int(max_repeat) + 1):
        for r_real in range(1, int(max_repeat) + 1):
            if math.gcd(r_raft, r_real) != 1:
                continue
            num = float(r_raft) * raft_seconds
            den = num + float(r_real) * real_seconds
            ratio = num / den
            err = abs(ratio - target_raft_ratio)
            key = (round(err, 6), r_raft + r_real, max(r_raft, r_real))
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (r_raft, r_real)
                best_ratio = ratio

    return best_pair[0], best_pair[1], best_ratio


def build_raft_mix_data_config(
    *,
    raft_train_lst: Path | str,
    real_train_lst: Path | str,
    real_dev_lst: Path | str,
    out_json: Path | str,
    raft_mix_ratio: float = DEFAULT_RAFT_MIX_RATIO,
    max_repeat: int = DEFAULT_MAX_REPEAT,
) -> dict[str, Any]:
    """Build OmniVoice `data_config.json` mixing RAFT + Real-V3 train shards and 100% Real-V3 dev."""
    ratio_f = float(raft_mix_ratio)
    if not (0.0 < ratio_f < 1.0):
        raise ValueError(f"raft_mix_ratio must be strictly in (0.0, 1.0), got {raft_mix_ratio}")
    if int(max_repeat) < 1:
        raise ValueError(f"max_repeat must be >= 1, got {max_repeat}")

    raft_p = Path(raft_train_lst).resolve()
    real_tr_p = Path(real_train_lst).resolve()
    real_dv_p = Path(real_dev_lst).resolve()

    raft_entries = _parse_data_lst(raft_p)
    real_tr_entries = _parse_data_lst(real_tr_p)
    real_dv_entries = _parse_data_lst(real_dv_p)

    # Assert strict disjointness of .tar paths (WebDatasetReader.tar_to_label invariant)
    raft_tars = {Path(e["tar_path"]).resolve().as_posix() for e in raft_entries}
    real_tr_tars = {Path(e["tar_path"]).resolve().as_posix() for e in real_tr_entries}
    real_dv_tars = {Path(e["tar_path"]).resolve().as_posix() for e in real_dv_entries}

    overlap_train = sorted(raft_tars & real_tr_tars)
    if overlap_train:
        raise ValueError(
            f"RAFT and Real-V3 train .tar paths MUST be strictly disjoint; found {len(overlap_train)} "
            f"collisions (first: {overlap_train[0]!r})"
        )
    overlap_dev = sorted(raft_tars & real_dv_tars)
    if overlap_dev:
        raise ValueError(
            f"RAFT train and Real-V3 dev .tar paths MUST be strictly disjoint; found {len(overlap_dev)} "
            f"collisions (first: {overlap_dev[0]!r})"
        )

    raft_secs = sum(float(e["seconds"]) for e in raft_entries)
    real_tr_secs = sum(float(e["seconds"]) for e in real_tr_entries)
    real_dv_secs = sum(float(e["seconds"]) for e in real_dv_entries)
    if raft_secs <= 0.0:
        raise ValueError(f"raft_train_lst has zero total duration: {raft_p}")
    if real_tr_secs <= 0.0:
        raise ValueError(f"real_train_lst has zero total duration: {real_tr_p}")
    if real_dv_secs <= 0.0:
        raise ValueError(f"real_dev_lst has zero total duration: {real_dv_p}")

    repeat_raft, repeat_real, achieved_ratio = _solve_mix_repeats(
        raft_seconds=raft_secs,
        real_seconds=real_tr_secs,
        target_raft_ratio=ratio_f,
        max_repeat=int(max_repeat),
    )

    data_config = {
        "train": [
            {
                "manifest_path": [raft_p.as_posix()],
                "repeat": int(repeat_raft),
            },
            {
                "manifest_path": [real_tr_p.as_posix()],
                "repeat": int(repeat_real),
            },
        ],
        "dev": [
            {
                "manifest_path": [real_dv_p.as_posix()],
                "repeat": 1,
            }
        ],
    }
    out_p = W2.write_json_atomic(out_json, data_config)

    return {
        "out_json": out_p.resolve().as_posix(),
        "raft_train_lst": raft_p.as_posix(),
        "real_train_lst": real_tr_p.as_posix(),
        "real_dev_lst": real_dv_p.as_posix(),
        "raft_shards": int(len(raft_entries)),
        "real_train_shards": int(len(real_tr_entries)),
        "real_dev_shards": int(len(real_dv_entries)),
        "raft_samples": int(sum(int(e["count"]) for e in raft_entries)),
        "real_train_samples": int(sum(int(e["count"]) for e in real_tr_entries)),
        "real_dev_samples": int(sum(int(e["count"]) for e in real_dv_entries)),
        "raft_seconds": round(raft_secs, 3),
        "real_train_seconds": round(real_tr_secs, 3),
        "real_dev_seconds": round(real_dv_secs, 3),
        "target_raft_mix_ratio": round(ratio_f, 6),
        "achieved_raft_mix_ratio": round(achieved_ratio, 6),
        "ratio_abs_error": round(abs(achieved_ratio - ratio_f), 6),
        "repeat_raft": int(repeat_raft),
        "repeat_real": int(repeat_real),
        "data_config": data_config,
        "created_utc": W2._utc_now(),
    }


# ---------------------------------------------------------------------------
# 5. Independent Shard Verifier
# ---------------------------------------------------------------------------
def verify_raft_shards(
    *,
    data_lst: Path | str,
    min_num_shards: int = MIN_SHARDS_DEFAULT,
    expected_language_id: str = W2.OMNIVOICE_LANG_ID,
    frame_rate: float = HIGGS_FRAME_RATE,
    min_tokens: int = 1,
    max_tokens: int = 2000,
    out_json: Path | str | None = None,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Independently read `data.lst`, every `.tar`, and every `.jsonl` to verify all OmniVoice invariants."""
    errors: list[str] = []
    max_errors_stored = 200
    total_error_count = 0

    def _err(msg: str) -> None:
        nonlocal total_error_count
        total_error_count += 1
        if len(errors) < max_errors_stored:
            errors.append(msg)

    lst_p = Path(data_lst).resolve()
    entries: list[dict[str, Any]] = []
    try:
        entries = _parse_data_lst(lst_p)
    except Exception as exc:
        _err(f"data.lst parse error: {exc}")

    if entries and len(entries) < int(min_num_shards):
        _err(f"shard count {len(entries)} < min_num_shards {min_num_shards}")

    seen_tars: set[str] = set()
    seen_jsonls: set[str] = set()
    global_ids: set[str] = set()

    total_samples = 0
    total_tokens = 0
    total_seconds = 0.0
    per_shard: list[dict[str, Any]] = []

    for shard_idx, entry in enumerate(entries):
        tar_p = Path(entry["tar_path"])
        jsonl_p = Path(entry["jsonl_path"])
        lst_cnt = int(entry["count"])
        lst_secs = float(entry["seconds"])
        shard_tag = f"shard[{shard_idx}:{tar_p.name}]"

        tar_key_str = tar_p.resolve().as_posix() if tar_p.exists() else str(tar_p)
        jsonl_key_str = jsonl_p.resolve().as_posix() if jsonl_p.exists() else str(jsonl_p)
        if tar_key_str in seen_tars:
            _err(f"{shard_tag}: duplicate tar_path in data.lst: {tar_key_str}")
        seen_tars.add(tar_key_str)
        if jsonl_key_str in seen_jsonls:
            _err(f"{shard_tag}: duplicate jsonl_path in data.lst: {jsonl_key_str}")
        seen_jsonls.add(jsonl_key_str)

        if not tar_p.is_file():
            _err(f"{shard_tag}: missing tar file {tar_p}")
            continue
        if not jsonl_p.is_file():
            _err(f"{shard_tag}: missing jsonl file {jsonl_p}")
            continue

        # 1. Inspect companion JSONL
        jsonl_by_id: dict[str, dict[str, Any]] = {}
        jsonl_rows: list[dict[str, Any]] = []
        try:
            jsonl_rows = W2.load_jsonl(jsonl_p)
        except Exception as exc:
            _err(f"{shard_tag}: failed reading jsonl {jsonl_p}: {exc}")
            continue

        if len(jsonl_rows) != lst_cnt:
            _err(f"{shard_tag}: jsonl row count {len(jsonl_rows)} != data.lst count {lst_cnt}")

        shard_jsonl_secs = 0.0
        for row_i, row in enumerate(jsonl_rows):
            sid = str(row.get("id") or "").strip()
            if not _is_dot_free_id(sid):
                _err(f"{shard_tag} jsonl[{row_i}]: invalid/dot-containing id {sid!r}")
                continue
            if sid in jsonl_by_id:
                _err(f"{shard_tag} jsonl[{row_i}]: duplicate id within shard {sid!r}")
                continue
            if sid in global_ids:
                _err(f"{shard_tag} jsonl[{row_i}]: duplicate id across shards {sid!r}")
                continue
            global_ids.add(sid)
            jsonl_by_id[sid] = row

            # Forbidden keys check
            forb = sorted(FORBIDDEN_JSONL_KEYS & set(row.keys()))
            if forb:
                _err(f"{shard_tag}[{sid}]: forbidden keys present: {forb}")

            # language_id check
            lang = str(row.get("language_id") or "")
            if lang != str(expected_language_id):
                _err(f"{shard_tag}[{sid}]: language_id {lang!r} != {expected_language_id!r}")

            # Pure 2-class Unicode + zero downstep check
            txt = str(row.get("text") or "")
            _, tone_err = _validate_pure_2cl_unicode(txt, label=f"{shard_tag}[{sid}]")
            if tone_err is not None:
                _err(f"{shard_tag}[{sid}]: text failed pure 2-class Unicode check ({tone_err})")

            aud_dur = _parse_float(row.get("audio_duration"))
            if aud_dur is None or aud_dur <= 0.0:
                _err(f"{shard_tag}[{sid}]: missing/invalid audio_duration {row.get('audio_duration')!r}")
            else:
                shard_jsonl_secs += aud_dur

            nt = _parse_int(row.get("num_tokens"))
            if nt is None or nt <= 0:
                _err(f"{shard_tag}[{sid}]: missing/invalid num_tokens {row.get('num_tokens')!r}")

        dur_tol = 0.05 + 0.001 * max(1, len(jsonl_rows))
        if abs(shard_jsonl_secs - lst_secs) > dur_tol:
            _err(
                f"{shard_tag}: jsonl audio_duration sum {shard_jsonl_secs:.3f}s != data.lst {lst_secs:.3f}s "
                f"(tol {dur_tol:.3f}s)"
            )

        # 2. Inspect WebDataset .tar members
        tar_t_by_id: dict[str, int] = {}
        shard_tar_tokens = 0
        try:
            with tarfile.open(tar_p, mode="r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    mname = member.name
                    if not mname.endswith(".npy"):
                        _err(f"{shard_tag}: non-.npy tar member {mname!r}")
                        continue
                    key = mname[:-4]
                    if not _is_dot_free_id(key):
                        _err(f"{shard_tag}: tar member key not dot-free: {mname!r}")
                        continue
                    if key in tar_t_by_id:
                        _err(f"{shard_tag}: duplicate tar member key {key!r}")
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        _err(f"{shard_tag}[{key}]: unreadable tar member")
                        continue
                    raw_bytes = fh.read()
                    try:
                        arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
                    except Exception as exc:
                        _err(f"{shard_tag}[{key}]: corrupt .npy payload: {exc}")
                        continue
                    if (
                        not isinstance(arr, np.ndarray)
                        or arr.ndim != 2
                        or int(arr.shape[0]) != HIGGS_NUM_CODEBOOKS
                        or arr.dtype != np.int16
                    ):
                        _err(
                            f"{shard_tag}[{key}]: expected (8, T) int16, got shape={getattr(arr, 'shape', None)} "
                            f"dtype={getattr(arr, 'dtype', None)}"
                        )
                        continue
                    t_len = int(arr.shape[1])
                    if t_len < int(min_tokens) or t_len > int(max_tokens):
                        _err(f"{shard_tag}[{key}]: T={t_len} outside [{min_tokens}, {max_tokens}]")
                    if t_len > 0:
                        mn, mx = int(arr.min()), int(arr.max())
                        if mn < 0 or mx > HIGGS_VOCAB_MAX_VALID:
                            _err(f"{shard_tag}[{key}]: token values [{mn}, {mx}] outside [0, {HIGGS_VOCAB_MAX_VALID}]")
                    tar_t_by_id[key] = t_len
                    shard_tar_tokens += t_len
        except Exception as exc:
            _err(f"{shard_tag}: failed reading tar {tar_p}: {exc}")
            continue

        # 3. 1-to-1 tar_keys == jsonl_ids & per-sample token/duration match
        tar_keys = set(tar_t_by_id.keys())
        jsonl_ids = set(jsonl_by_id.keys())
        if tar_keys != jsonl_ids:
            only_tar = sorted(tar_keys - jsonl_ids)[:5]
            only_jsonl = sorted(jsonl_ids - tar_keys)[:5]
            _err(
                f"{shard_tag}: tar_keys != jsonl_ids (tar={len(tar_keys)}, jsonl={len(jsonl_ids)}, "
                f"only_tar={only_tar}, only_jsonl={only_jsonl})"
            )

        for sid in sorted(tar_keys & jsonl_ids):
            t_len = tar_t_by_id[sid]
            row = jsonl_by_id[sid]
            nt = _parse_int(row.get("num_tokens"))
            if nt != t_len:
                _err(f"{shard_tag}[{sid}]: jsonl num_tokens={nt} != tar T={t_len}")
            aud_dur = _parse_float(row.get("audio_duration"))
            if aud_dur is not None and float(frame_rate) > 0:
                exp_dur = float(t_len) / float(frame_rate)
                if abs(aud_dur - exp_dur) > 0.01:
                    _err(f"{shard_tag}[{sid}]: audio_duration={aud_dur:.4f}s != T/fr={exp_dur:.4f}s")

        total_samples += len(tar_keys & jsonl_ids)
        total_tokens += shard_tar_tokens
        total_seconds += shard_jsonl_secs
        per_shard.append(
            {
                "shard_idx": int(shard_idx),
                "tar_path": tar_p.as_posix(),
                "jsonl_path": jsonl_p.as_posix(),
                "tar_count": int(len(tar_keys)),
                "jsonl_count": int(len(jsonl_ids)),
                "lst_count": int(lst_cnt),
                "tokens": int(shard_tar_tokens),
                "jsonl_seconds": round(shard_jsonl_secs, 3),
                "lst_seconds": round(lst_secs, 3),
            }
        )

    report = {
        "ok": bool(total_error_count == 0 and len(entries) >= int(min_num_shards)),
        "data_lst": lst_p.as_posix(),
        "n_shards": int(len(entries)),
        "min_num_shards": int(min_num_shards),
        "n_samples": int(total_samples),
        "n_unique_ids": int(len(global_ids)),
        "total_tokens": int(total_tokens),
        "total_seconds": round(total_seconds, 3),
        "error_count": int(total_error_count),
        "errors": errors,
        "per_shard": per_shard,
        "verified_utc": W2._utc_now(),
    }

    if out_json is not None:
        W2.write_json_atomic(out_json, report)
    if raise_on_error and not report["ok"]:
        raise AssertionError(
            f"RAFT shard verification FAILED with {total_error_count} errors: {errors[:5]}"
        )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 3 Wave 3 Step 3.1 zero-codec-roundtrip Verifier-RAFT dataset & manifest pipeline"
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. build-prompt-pool
    p1 = sub.add_parser("build-prompt-pool", help="Build leakage-free length-stratified Asante RAFT prompt pool")
    p1.add_argument("--waxal-train-txts-dir", default=None, help="Directory of WAXAL train txts_v3_2cl shard-*.jsonl")
    p1.add_argument("--waxal-train-data-lst", default=None, help="Path to WAXAL train data_v3_2cl.lst")
    p1.add_argument("--extra-asante-jsonl", default=None, help="Optional extra V3-tagged Asante JSONL (25% mix)")
    p1.add_argument("--dev-txts-dir", default=None, help="Held-out dev shard txts directory to exclude")
    p1.add_argument("--dev-data-lst", default=None, help="Held-out dev data.lst to exclude")
    p1.add_argument("--eval30-json", action="append", default=None, help="Eval-30 JSON file(s) to exclude")
    p1.add_argument("--eval220-tsv", default=None, help="Eval-220 TSV file to exclude")
    p1.add_argument(
        "--cf40-json",
        action="append",
        default=None,
        help="CF-40 JSON file(s) (minimal_pairs_40_toned.json / counterfactual_pairs_40.json)",
    )
    p1.add_argument("--waxal-test-parquet", default=None, help="Optional WAXAL test parquet to exclude")
    p1.add_argument("--staged-refs-manifest", default=None, help="Optional staged_refs_manifest.json to exclude")
    p1.add_argument(
        "--extra-exclude-ids",
        default=",".join(DEFAULT_EXTRA_EXCLUDE_IDS),
        help="Comma-separated utterance/ref IDs to exclude",
    )
    p1.add_argument("--target-count", type=int, default=DEFAULT_TARGET_COUNT)
    p1.add_argument("--waxal-ratio", type=float, default=DEFAULT_WAXAL_RATIO)
    p1.add_argument("--seed", type=int, default=DEFAULT_PROMPT_SEED)
    p1.add_argument("--out-jsonl", required=True, help="Output prompt pool JSONL")
    p1.add_argument("--stats-json", default=None, help="Optional output stats JSON")

    # 2. build-rollout-manifest
    p2 = sub.add_parser("build-rollout-manifest", help="Build wave3_bo8_worker.py-ready K=6/K=8 rollout manifest")
    p2.add_argument("--prompts-jsonl", required=True)
    p2.add_argument("--staged-refs-manifest", required=True)
    p2.add_argument("--out-manifest", required=True)
    p2.add_argument("--wav-dir", required=True)
    p2.add_argument("--token-dir", required=True)
    p2.add_argument("--k", type=int, default=6, choices=(6, 8))
    p2.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p2.add_argument("--chunk-dir", default=None, help="Optional dir to emit per-chunk L4 resume manifests")
    p2.add_argument("--base-seed", type=int, default=DEFAULT_ROLLOUT_BASE_SEED)

    # 3. pack-raft-shards
    p3 = sub.add_parser("pack-raft-shards", help="Pack validated RAFT winners into OmniVoice WebDataset shards")
    p3.add_argument("--winners-csv", required=True)
    p3.add_argument("--telemetry-jsonl", action="append", required=True, help="worker_telemetry.jsonl path(s)")
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--num-shards", type=int, default=MIN_SHARDS_DEFAULT)
    p3.add_argument("--allow-few-shards", action="store_true", help="Allow <16 shards (small unit/smoke tests only)")
    p3.add_argument(
        "--only-admitted",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack only admitted winners (default: True; pass --no-only-admitted to override)",
    )
    p3.add_argument("--max-trim-removed-s", type=float, default=DEFAULT_MAX_TRIM_REMOVED_S)
    p3.add_argument("--min-trim-kept-ratio", type=float, default=DEFAULT_MIN_TRIM_KEPT_RATIO)
    p3.add_argument("--max-raw-tail-drop-db", type=float, default=DEFAULT_MAX_RAW_TAIL_DROP_DB)
    p3.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    p3.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p3.add_argument("--max-duration-mismatch-s", type=float, default=DEFAULT_MAX_DURATION_MISMATCH_S)
    p3.add_argument("--frame-rate", type=float, default=HIGGS_FRAME_RATE)

    # 4. build-mix-data-config
    p4 = sub.add_parser("build-mix-data-config", help="Build OmniVoice RAFT + Real-V3 mix data_config.json")
    p4.add_argument("--raft-train-lst", required=True)
    p4.add_argument("--real-train-lst", required=True)
    p4.add_argument("--real-dev-lst", required=True)
    p4.add_argument("--out-json", required=True)
    p4.add_argument("--raft-mix-ratio", type=float, default=DEFAULT_RAFT_MIX_RATIO)
    p4.add_argument("--max-repeat", type=int, default=DEFAULT_MAX_REPEAT)

    # 5. verify-shards
    p5 = sub.add_parser("verify-shards", help="Independently verify OmniVoice WebDataset shards & data.lst")
    p5.add_argument("--data-lst", required=True)
    p5.add_argument("--min-num-shards", type=int, default=MIN_SHARDS_DEFAULT)
    p5.add_argument("--expected-language-id", default=W2.OMNIVOICE_LANG_ID)
    p5.add_argument("--frame-rate", type=float, default=HIGGS_FRAME_RATE)
    p5.add_argument("--min-tokens", type=int, default=1)
    p5.add_argument("--max-tokens", type=int, default=2000)
    p5.add_argument("--out-json", default=None)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.command == "build-prompt-pool":
        res = build_raft_prompt_pool(
            waxal_train_txts_dir=args.waxal_train_txts_dir,
            waxal_train_data_lst=args.waxal_train_data_lst,
            extra_asante_jsonl=args.extra_asante_jsonl,
            dev_txts_dir=args.dev_txts_dir,
            dev_data_lst=args.dev_data_lst,
            eval30_json=args.eval30_json,
            eval220_tsv=args.eval220_tsv,
            cf40_json=args.cf40_json,
            waxal_test_parquet=args.waxal_test_parquet,
            staged_refs_manifest=args.staged_refs_manifest,
            extra_exclude_ids=args.extra_exclude_ids,
            target_count=args.target_count,
            waxal_ratio=args.waxal_ratio,
            seed=args.seed,
            out_jsonl=args.out_jsonl,
            stats_json=args.stats_json,
        )
        print(json.dumps(W2._json_safe(res["stats"]), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "build-rollout-manifest":
        res = build_raft_rollout_manifest(
            prompts_jsonl=args.prompts_jsonl,
            staged_refs_manifest=args.staged_refs_manifest,
            out_manifest=args.out_manifest,
            wav_dir=args.wav_dir,
            token_dir=args.token_dir,
            k=args.k,
            chunk_size=args.chunk_size,
            chunk_dir=args.chunk_dir,
            base_seed=args.base_seed,
        )
        print(json.dumps(W2._json_safe(res), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "pack-raft-shards":
        res = pack_raft_shards(
            winners_csv=args.winners_csv,
            telemetry_jsonl=args.telemetry_jsonl,
            out_dir=args.out_dir,
            num_shards=args.num_shards,
            allow_few_shards=bool(args.allow_few_shards),
            only_admitted=bool(args.only_admitted),
            max_trim_removed_s=args.max_trim_removed_s,
            min_trim_kept_ratio=args.min_trim_kept_ratio,
            max_raw_tail_drop_db=args.max_raw_tail_drop_db,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            max_duration_mismatch_s=args.max_duration_mismatch_s,
            frame_rate=args.frame_rate,
        )
        summary = {k: v for k, v in res.items() if k != "shards"}
        summary["n_shard_records"] = len(res.get("shards") or [])
        print(json.dumps(W2._json_safe(summary), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "build-mix-data-config":
        res = build_raft_mix_data_config(
            raft_train_lst=args.raft_train_lst,
            real_train_lst=args.real_train_lst,
            real_dev_lst=args.real_dev_lst,
            out_json=args.out_json,
            raft_mix_ratio=args.raft_mix_ratio,
            max_repeat=args.max_repeat,
        )
        print(json.dumps(W2._json_safe(res), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "verify-shards":
        rep = verify_raft_shards(
            data_lst=args.data_lst,
            min_num_shards=args.min_num_shards,
            expected_language_id=args.expected_language_id,
            frame_rate=args.frame_rate,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            out_json=args.out_json,
        )
        compact = {k: v for k, v in rep.items() if k != "per_shard"}
        compact["n_shards_checked"] = len(rep.get("per_shard") or [])
        print(json.dumps(W2._json_safe(compact), ensure_ascii=False, indent=2), flush=True)
        return 0 if rep["ok"] else 1

    raise ValueError(f"Unknown subcommand: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
