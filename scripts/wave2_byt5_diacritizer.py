#!/usr/bin/env python3
"""Stage 3 Wave 2 Step 2.2: Contextual Surface-Tone Diacritizer (`google/byt5-small`).

Implements the Yo-ByT5 fine-tuning and evaluation pipeline for Asante Twi surface-tone
diacritization (`H`, `L`, `!H`), consuming the standardized Wave 2 Step 2.1 JSONL schema:
  {id, speaker_id, source, untoned_text, toned_unicode, toned_ascii,
   tbu_tones, mean_confidence, split}

Core components:
1. Speaker-Disjoint Dataset Splitting (`assign_speaker_disjoint_splits`,
   `verify_speaker_disjoint_splits`): guarantees zero speaker leakage across train/val/test
   splits, with confidence threshold filtering (`--min-confidence`) and per-example
   confidence-weighted cross-entropy loss (`--confidence-weighting`).
2. Zero-Hallucination Base-Text Alignment & Verifier (`verify_base_text_preserved`,
   `extract_tones_per_base_char`, `project_tones_onto_base_text`): verifies
   `strip_surface_tones(pred) == untoned_text` and applies a deterministic Twi-aware
   Needleman-Wunsch TBU-projection guard so inference NEVER alters base Twi orthography
   (especially `ɛ`/`Ɛ`/`ɔ`/`Ɔ`, capitalization, spacing, and punctuation).
3. Yo-ByT5 Fine-Tuning Engine (`train_byt5_diacritizer`): bf16/fp32-safe (explicitly
   disallowing fp16 to avoid ByT5 activation overflow), full checkpoint save & resume
   (model, optimizer, scheduler, RNG states, step/best tracking), optional 30-min atomic
   Drive backups, and optional cumulative Colab CU cap enforcement.
4. Kill-Gate 2.2 Evaluator (`evaluate_kill_gate_22`, `compute_syllable_der_tone`,
   `evaluate_minimal_pairs`): measures (a) unseen-speaker syllable DER-tone (target <= 12-15%),
   (b) raw & guarded base-text preservation rate (target 100%), and (c) contextual
   disambiguation accuracy on `results/stage3_eval_v2/minimal_pairs_40.json`.
5. CLI Modes:
   - `train`: fine-tune `google/byt5-small` on Step 2.1 JSONL
   - `eval`: run Kill-Gate 2.2 evaluation on a trained checkpoint
   - `infer`: batch JSONL diacritization for Wave 2 Step 2.3 (resumable, guarded)
   - `--smoke-test` (or `smoke-test`): offline tiny synthetic CPU end-to-end test

All heavy ML imports (`torch`, `transformers`) are lazy so lightweight utilities and unit
tests run without unnecessary startup overhead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

DEFAULT_MODEL_NAME = "google/byt5-small"
DEFAULT_MINIMAL_PAIRS_JSON = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"
DEFAULT_EVAL_30_JSON = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_DRIVE_OUT_DIR = "/content/drive/MyDrive/ghana_sts/tts_stage3/wave2_tone/byt5_v2"
STEP21_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "speaker_id",
    "source",
    "untoned_text",
    "toned_unicode",
    "toned_ascii",
    "tbu_tones",
    "mean_confidence",
    "split",
)

# ---------------------------------------------------------------------------
# Import Akan tone notation primitives from scripts/twi_tone_bootstrap.py
# (with exact built-in fallback for standalone unmerged branch execution)
# ---------------------------------------------------------------------------
try:
    from twi_tone_bootstrap import (  # type: ignore[import-not-found]
        AKAN_NASALS,
        AKAN_TBU_CHARS,
        AKAN_VOWELS,
        COMBINING_ACUTE,
        COMBINING_CARON,
        COMBINING_CIRCUMFLEX,
        COMBINING_DOUBLE_ACUTE,
        COMBINING_DOUBLE_GRAVE,
        COMBINING_GRAVE,
        COMBINING_MACRON,
        DOWNSTEP_SIGN,
        TONE_COMBINING_MARKS,
        TONE_STATES,
        VALID_TONE_LABELS,
        apply_surface_tones,
        find_akan_tbu_positions,
        strip_surface_tones,
    )

    USING_BOOTSTRAP_MODULE = True
except ImportError:
    USING_BOOTSTRAP_MODULE = False

    TONE_STATES: tuple[str, str, str] = ("H", "L", "!H")
    VALID_TONE_LABELS: frozenset[str] = frozenset(TONE_STATES)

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

    AKAN_VOWELS: frozenset[str] = frozenset("aAeEɛƐiIoOɔƆuU")
    AKAN_NASALS: frozenset[str] = frozenset("mMnN")
    AKAN_TBU_CHARS: frozenset[str] = AKAN_VOWELS | AKAN_NASALS

    def find_akan_tbu_positions(text: str) -> list[int]:
        """Return character indices of Akan tone-bearing units (TBUs) in untoned `text`."""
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

    def apply_surface_tones(
        text: str,
        tones: Sequence[str | None],
        *,
        style: str = "unicode",
        strict: bool = False,
    ) -> str:
        """Deterministically apply surface tones `{"H", "L", "!H"}` to Akan orthography."""
        if style not in ("unicode", "ascii"):
            raise ValueError(f"Unsupported tone style: {style!r} (expected 'unicode' or 'ascii')")
        tbu_positions = find_akan_tbu_positions(text)
        if strict and len(tones) != len(tbu_positions):
            raise ValueError(
                f"Tone count ({len(tones)}) does not match Akan TBU count ({len(tbu_positions)}) in {text!r}"
            )
        pos_to_tone: dict[int, str] = {}
        for pos, tone in zip(tbu_positions, tones):
            if tone is None:
                continue
            if tone not in VALID_TONE_LABELS:
                raise ValueError(
                    f"Invalid Akan tone label {tone!r}; expected one of {sorted(VALID_TONE_LABELS)}"
                )
            pos_to_tone[pos] = tone

        out: list[str] = []
        for idx, ch in enumerate(text):
            tone = pos_to_tone.get(idx)
            if tone is None:
                out.append(ch)
                continue
            if style == "ascii":
                out.append(f"{ch}:{tone}")
            else:
                if tone == "H":
                    out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE))
                elif tone == "L":
                    out.append(unicodedata.normalize("NFC", ch + COMBINING_GRAVE))
                else:  # "!H"
                    out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE) + DOWNSTEP_SIGN)
        return "".join(out)

    _ASCII_TONE_TAG_RE = re.compile(r"(?<=[AaEeƐɛIiOoƆɔUuMmNn]):(?:!H|H|L)")

    def strip_surface_tones(toned_text: str, *, style: str = "auto") -> str:
        """Invert `apply_surface_tones`, removing Unicode and/or ASCII surface tone marks."""
        if style not in ("auto", "unicode", "ascii"):
            raise ValueError(f"Unsupported strip style: {style!r} (expected 'auto', 'unicode', or 'ascii')")
        text = toned_text
        if style in ("auto", "ascii"):
            text = _ASCII_TONE_TAG_RE.sub("", text)
        if style in ("auto", "unicode"):
            text = text.replace(DOWNSTEP_SIGN, "")
            nfd = unicodedata.normalize("NFD", text)
            stripped = "".join(ch for ch in nfd if ch not in TONE_COMBINING_MARKS)
            text = unicodedata.normalize("NFC", stripped)
        return text


SPECIAL_TWI_VOWELS: frozenset[str] = frozenset("ɛƐɔƆ")
_ASCII_CHAR_TONE_RE = re.compile(r"([AaEeƐɛIiOoƆɔUuMmNn]):(!H|H|L)")
_TWI_VOWEL_CONFUSIONS: frozenset[frozenset[str]] = frozenset(
    {frozenset({"ɛ", "e"}), frozenset({"ɔ", "o"})}
)


# ---------------------------------------------------------------------------
# Atomic File I/O & CU Budget Helpers
# ---------------------------------------------------------------------------
def write_json_atomic(path: Path | str, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def write_jsonl_atomic(path: Path | str, rows: Iterable[dict[str, Any]]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, dest)
    return dest


def copy_file_atomic(src: Path | str, dst: Path | str) -> Path:
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f"{dst_p.name}.tmp.{os.getpid()}.{time.time_ns()}")
    shutil.copy2(src_p, tmp)
    os.replace(tmp, dst_p)
    return dst_p


def sync_dir_atomic(src_dir: Path | str, dst_dir: Path | str) -> int:
    src_p = Path(src_dir)
    dst_p = Path(dst_dir)
    dst_p.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in sorted(src_p.rglob("*")):
        if item.is_file():
            rel = item.relative_to(src_p)
            copy_file_atomic(item, dst_p / rel)
            count += 1
    return count


def backup_dir_rotating_tar(
    src_dir: Path | str,
    backup_dir: Path | str,
    *,
    slot: str = "a",
    prefix: str = "ckpt_backup",
) -> Path:
    """Create a crash-safe rotating tar archive (`ckpt_backup_{a,b}.tar`) in `backup_dir`."""
    src_p = Path(src_dir)
    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    target = bdir / f"{prefix}_{slot}.tar"
    tmp = bdir / f"{prefix}_{slot}.tar.tmp.{os.getpid()}"
    with tarfile.open(tmp, "w") as tf:
        tf.add(src_p, arcname=src_p.name)
    os.replace(tmp, target)
    return target


def restore_latest_backup_tar(
    backup_dir: Path | str,
    output_dir: Path | str,
    *,
    prefix: str = "ckpt_backup",
) -> Path | None:
    """Restore the newest valid rotating tar archive from `backup_dir` into `output_dir`."""
    bdir = Path(backup_dir)
    out_p = Path(output_dir)
    if not bdir.is_dir():
        return None
    candidates = sorted(
        bdir.glob(f"{prefix}_*.tar"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    out_p.mkdir(parents=True, exist_ok=True)
    out_resolved = out_p.resolve()
    for tar_path in candidates:
        try:
            with tarfile.open(tar_path, "r") as tf:
                members = tf.getmembers()
                for m in members:
                    dest = (out_p / m.name).resolve()
                    if not (dest == out_resolved or str(dest).startswith(str(out_resolved) + os.sep)):
                        raise ValueError(f"Unsafe tar member path: {m.name!r}")
                try:
                    tf.extractall(path=out_p, members=members, filter="data")
                except TypeError:
                    tf.extractall(path=out_p, members=members)
            return tar_path
        except Exception as exc:
            print(f"[restore] Skipping corrupt/unreadable backup {tar_path}: {exc}", flush=True)
    return None


def read_cu_ledger_total(
    ledger_path: Path | str | None,
    *,
    session_id: str | None = None,
    session_start_ts: float | None = None,
    cu_rate: float = 9.6,
) -> float:
    """Compute cumulative CU from a persistent `cu_ledger.json` + active session elapsed time."""
    prior = 0.0
    if ledger_path is not None and Path(ledger_path).is_file():
        try:
            data = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
            for s in data.get("sessions", []):
                if session_id and str(s.get("id")) == str(session_id):
                    continue
                prior += float(s.get("cu", 0.0))
        except Exception:
            pass
    active = 0.0
    if session_start_ts is not None:
        active = max(0.0, (time.time() - float(session_start_ts)) / 3600.0 * float(cu_rate))
    return prior + active


# ---------------------------------------------------------------------------
# 1. Tone Extraction, Zero-Hallucination Base-Text Verifier & TBU-Projection Guard
# ---------------------------------------------------------------------------
def _resolve_combining_tone(marks: Sequence[str], has_downstep: bool) -> str | None:
    """Map Unicode combining tone marks (+ optional downstep `ꜜ`) to `H`, `L`, `!H`, or `None`."""
    tone: str | None = None
    for m in marks:
        if m in (COMBINING_ACUTE, COMBINING_DOUBLE_ACUTE):
            tone = "H"
        elif m in (COMBINING_GRAVE, COMBINING_DOUBLE_GRAVE):
            tone = "L"
        elif m == COMBINING_MACRON:
            tone = "!H"
        elif m == COMBINING_CIRCUMFLEX:
            tone = "H"
        elif m == COMBINING_CARON:
            tone = "L"
    if has_downstep:
        if tone in (None, "H", "!H"):
            return "!H"
    return tone


def extract_tones_per_base_char(
    toned_text: str,
    *,
    style: str = "auto",
) -> tuple[list[str], list[str | None]]:
    """Parse a toned Akan string into parallel `(base_chars, char_tones)`.

    Mathematical invariant:
        `"".join(base_chars) == strip_surface_tones(toned_text, style=style)`
    for all valid Unicode, ASCII, or mixed Akan strings.
    """
    if style not in ("auto", "unicode", "ascii"):
        raise ValueError(f"Unsupported style: {style!r}")

    # Step 1: Parse ASCII tags (`a:H`, `ɛ:L`, `a:!H`, `m:L`) if enabled.
    intermediate_chars: list[str] = []
    ascii_tones: list[str | None] = []
    if style in ("auto", "ascii"):
        idx = 0
        n = len(toned_text)
        while idx < n:
            m = _ASCII_CHAR_TONE_RE.match(toned_text, idx)
            if m:
                intermediate_chars.append(m.group(1))
                ascii_tones.append(m.group(2))
                idx = m.end()
            else:
                intermediate_chars.append(toned_text[idx])
                ascii_tones.append(None)
                idx += 1
    else:
        intermediate_chars = list(toned_text)
        ascii_tones = [None] * len(intermediate_chars)

    if style == "ascii":
        return intermediate_chars, ascii_tones

    # Step 2: Parse Unicode combining tone marks & downstep signs (`ꜜ`).
    units: list[dict[str, Any]] = []
    for ch, asc_tone in zip(intermediate_chars, ascii_tones):
        if ch == DOWNSTEP_SIGN:
            if units:
                units[-1]["downstep"] = True
            continue
        nfd = unicodedata.normalize("NFD", ch)
        for sub in nfd:
            if sub == DOWNSTEP_SIGN:
                if units:
                    units[-1]["downstep"] = True
            elif sub in TONE_COMBINING_MARKS:
                if units:
                    units[-1]["marks"].append(sub)
            elif unicodedata.combining(sub) > 0:
                if units:
                    units[-1]["other_comb"].append(sub)
                else:
                    units.append(
                        {"base": sub, "other_comb": [], "marks": [], "downstep": False, "ascii": asc_tone}
                    )
            else:
                units.append(
                    {"base": sub, "other_comb": [], "marks": [], "downstep": False, "ascii": asc_tone}
                )

    base_chars: list[str] = []
    char_tones: list[str | None] = []
    for u in units:
        base = unicodedata.normalize("NFC", u["base"] + "".join(u["other_comb"]))
        uni_tone = _resolve_combining_tone(u["marks"], u["downstep"])
        tone = uni_tone if uni_tone is not None else u["ascii"]
        base_chars.append(base)
        char_tones.append(tone)
    return base_chars, char_tones


def extract_tbu_tones(
    toned_text: str,
    untoned_text: str | None = None,
    *,
    style: str = "auto",
) -> list[str | None]:
    """Extract tones aligned 1-to-1 with `find_akan_tbu_positions(base_text)`."""
    base_chars, char_tones = extract_tones_per_base_char(toned_text, style=style)
    base_str = "".join(base_chars)
    if untoned_text is not None:
        ref = unicodedata.normalize("NFC", untoned_text)
        if base_str != ref:
            raise ValueError(
                f"Base text mismatch while extracting TBU tones: expected {ref!r}, got {base_str!r}"
            )
    tbu_positions = find_akan_tbu_positions(base_str)
    return [char_tones[pos] for pos in tbu_positions]


def verify_base_text_preserved(
    untoned_text: str,
    pred_text: str,
    *,
    style: str = "auto",
) -> tuple[bool, str]:
    """Verify `strip_surface_tones(pred_text) == untoned_text` (exact orthography check)."""
    stripped = strip_surface_tones(pred_text, style=style)
    target_nfc = unicodedata.normalize("NFC", untoned_text)
    return (stripped == target_nfc), stripped


def _extract_special_vowel_signature(text: str) -> list[tuple[int, str]]:
    return [(i, ch) for i, ch in enumerate(text) if ch in SPECIAL_TWI_VOWELS]


def _alignment_score(a: str, b: str) -> float:
    if a == b:
        return 4.0
    al, bl = a.lower(), b.lower()
    if al == bl:
        return 3.0
    if frozenset((al, bl)) in _TWI_VOWEL_CONFUSIONS:
        return 2.5
    if a in AKAN_VOWELS and b in AKAN_VOWELS:
        return 1.0
    if a in AKAN_NASALS and b in AKAN_NASALS:
        return 1.0
    if a.isspace() and b.isspace():
        return 2.0
    return -2.0


def _align_chars_nw(ref: Sequence[str], hyp: Sequence[str], gap_penalty: float = -2.0) -> list[int | None]:
    """Twi-aware Needleman-Wunsch alignment mapping each `ref[i]` to matched `hyp[j]` or `None`."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return []
    if m == 0:
        return [None] * n

    # Bound pathological repetition in raw seq2seq hallucinations to keep alignment fast.
    max_hyp = max(4 * n, n + 128)
    if m > max_hyp:
        hyp = hyp[:max_hyp]
        m = len(hyp)

    # DP table: score and backpointer (0=diag, 1=up/del-from-ref, 2=left/ins-in-hyp)
    prev_row = [j * gap_penalty for j in range(m + 1)]
    back: list[bytearray] = [bytearray(m + 1)]
    for j in range(1, m + 1):
        back[0][j] = 2

    for i in range(1, n + 1):
        ri = ref[i - 1]
        curr_row = [0.0] * (m + 1)
        curr_row[0] = i * gap_penalty
        row_back = bytearray(m + 1)
        row_back[0] = 1
        for j in range(1, m + 1):
            diag = prev_row[j - 1] + _alignment_score(ri, hyp[j - 1])
            up = prev_row[j] + gap_penalty
            left = curr_row[j - 1] + gap_penalty
            if diag >= up and diag >= left:
                curr_row[j] = diag
                row_back[j] = 0
            elif up >= left:
                curr_row[j] = up
                row_back[j] = 1
            else:
                curr_row[j] = left
                row_back[j] = 2
        prev_row = curr_row
        back.append(row_back)

    mapping: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and back[i][j] == 0:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or back[i][j] == 1):
            mapping[i - 1] = None
            i -= 1
        else:
            j -= 1
    return mapping


def enforce_akan_tone_phonology(tones: Sequence[str]) -> tuple[list[str], int]:
    """Repair illegal Akan `!H` placements (`!H` cannot be initial or immediately after `L`)."""
    repaired: list[str] = []
    fixes = 0
    for idx, t in enumerate(tones):
        if t not in VALID_TONE_LABELS:
            repaired.append("L")
            fixes += 1
            continue
        if t == "!H" and (idx == 0 or repaired[-1] == "L"):
            repaired.append("H")
            fixes += 1
        else:
            repaired.append(t)
    return repaired, fixes


@dataclass
class ProjectionResult:
    """Result of verifying and projecting a raw model prediction onto `untoned_text`."""

    untoned_text: str
    raw_pred: str
    raw_base_preserved: bool
    raw_eps_openo_preserved: bool
    guarded_unicode: str
    guarded_ascii: str
    tbu_tones: list[str]
    guarded_base_preserved: bool
    n_tbus: int
    n_projected_direct: int
    n_filled_fallback: int
    n_phonology_repaired: int
    guard_modified: bool


def project_tones_onto_base_text(
    untoned_text: str,
    raw_pred: str,
    *,
    style: str = "auto",
    enforce_phonology: bool = True,
    default_tone: str = "L",
) -> ProjectionResult:
    """Deterministic zero-hallucination TBU-projection guard for Twi diacritization.

    Guarantees:
      1. `strip_surface_tones(result.guarded_unicode, style="unicode") == untoned_text`
      2. `strip_surface_tones(result.guarded_ascii, style="ascii") == untoned_text`
      3. `ɛ`/`Ɛ`/`ɔ`/`Ɔ`, whitespace, casing, and punctuation in `untoned_text` are
         NEVER altered even when `raw_pred` hallucinates, drops characters, or substitutes
         `e` for `ɛ` / `o` for `ɔ`.
    """
    if default_tone not in VALID_TONE_LABELS:
        raise ValueError(f"Invalid default_tone {default_tone!r}")

    base_text = unicodedata.normalize("NFC", untoned_text)
    pred_base_chars, pred_char_tones = extract_tones_per_base_char(raw_pred, style=style)
    pred_base_str = "".join(pred_base_chars)

    raw_base_preserved = pred_base_str == base_text
    raw_eps_openo_preserved = _extract_special_vowel_signature(
        pred_base_str
    ) == _extract_special_vowel_signature(base_text)

    tbu_positions = find_akan_tbu_positions(base_text)
    n_tbus = len(tbu_positions)
    raw_tbu_tones: list[str | None] = [None] * n_tbus
    n_projected_direct = 0

    if n_tbus > 0:
        if raw_base_preserved:
            for k, pos in enumerate(tbu_positions):
                t = pred_char_tones[pos]
                if t in VALID_TONE_LABELS:
                    raw_tbu_tones[k] = t
                    n_projected_direct += 1
        else:
            ref_chars = list(base_text)
            mapping = _align_chars_nw(ref_chars, pred_base_chars)
            for k, pos in enumerate(tbu_positions):
                j = mapping[pos]
                tone: str | None = None
                if j is not None and pred_char_tones[j] in VALID_TONE_LABELS:
                    tone = pred_char_tones[j]
                elif j is not None:
                    # Check immediate neighbors in case a diacritic shifted onto an adjacent char
                    for dj in (-1, 1):
                        nj = j + dj
                        if 0 <= nj < len(pred_char_tones) and pred_char_tones[nj] in VALID_TONE_LABELS:
                            if pred_base_chars[nj] in AKAN_TBU_CHARS:
                                tone = pred_char_tones[nj]
                                break
                if tone is not None:
                    raw_tbu_tones[k] = tone
                    n_projected_direct += 1

    # Fill any unmarked TBUs deterministically (prev TBU tone -> next TBU tone -> default_tone)
    filled_tones: list[str] = []
    n_filled_fallback = 0
    for k, tone in enumerate(raw_tbu_tones):
        if tone is not None:
            filled_tones.append(tone)
            continue
        n_filled_fallback += 1
        fallback: str | None = None
        if filled_tones:
            # Never propagate !H blindly as fallback
            fallback = "H" if filled_tones[-1] == "!H" else filled_tones[-1]
        else:
            for nxt in raw_tbu_tones[k + 1 :]:
                if nxt is not None:
                    fallback = "H" if nxt == "!H" else nxt
                    break
        filled_tones.append(fallback or default_tone)

    if enforce_phonology:
        final_tones, n_phonology_repaired = enforce_akan_tone_phonology(filled_tones)
    else:
        final_tones, n_phonology_repaired = filled_tones, 0

    guarded_unicode = apply_surface_tones(base_text, final_tones, style="unicode", strict=True)
    guarded_ascii = apply_surface_tones(base_text, final_tones, style="ascii", strict=True)
    preserved_uni, _ = verify_base_text_preserved(base_text, guarded_unicode, style="unicode")
    preserved_asc, _ = verify_base_text_preserved(base_text, guarded_ascii, style="ascii")
    guarded_base_preserved = bool(preserved_uni and preserved_asc)
    if not guarded_base_preserved:
        raise RuntimeError(f"Internal guard invariant failed on {base_text!r}")

    expected_raw = guarded_ascii if style == "ascii" else guarded_unicode
    guard_modified = unicodedata.normalize("NFC", raw_pred) != expected_raw

    return ProjectionResult(
        untoned_text=base_text,
        raw_pred=raw_pred,
        raw_base_preserved=raw_base_preserved,
        raw_eps_openo_preserved=raw_eps_openo_preserved,
        guarded_unicode=guarded_unicode,
        guarded_ascii=guarded_ascii,
        tbu_tones=final_tones,
        guarded_base_preserved=guarded_base_preserved,
        n_tbus=n_tbus,
        n_projected_direct=n_projected_direct,
        n_filled_fallback=n_filled_fallback,
        n_phonology_repaired=n_phonology_repaired,
        guard_modified=guard_modified,
    )


# ---------------------------------------------------------------------------
# 2. Step 2.1 JSONL Loading, Confidence Filtering & Speaker-Disjoint Splitting
# ---------------------------------------------------------------------------
def _normalize_split_name(raw_split: Any) -> str:
    if raw_split is None:
        return ""
    s = str(raw_split).strip().lower()
    if s in ("val", "valid", "validation", "dev"):
        return "val"
    if s in ("train", "tr"):
        return "train"
    if s in ("test", "eval", "te"):
        return "test"
    return s


def normalize_step21_record(raw: dict[str, Any], *, index: int = 0) -> dict[str, Any]:
    """Validate and normalize a single Step 2.1 JSONL record."""
    rec_id = str(raw.get("id") or f"rec_{index:06d}")
    source = str(raw.get("source") or "unknown")
    speaker_raw = raw.get("speaker_id")
    speaker_id = str(speaker_raw).strip() if speaker_raw not in (None, "") else f"{source}::spk_{rec_id}"

    untoned_raw = raw.get("untoned_text")
    if untoned_raw is None:
        for alt in ("text", "twi_text", "transcription"):
            if raw.get(alt) is not None:
                untoned_raw = raw[alt]
                break
    if untoned_raw is None:
        raise ValueError(f"Record {rec_id!r} missing 'untoned_text'")
    untoned_text = unicodedata.normalize("NFC", str(untoned_raw).strip())

    tbu_positions = find_akan_tbu_positions(untoned_text)
    tbu_tones_raw = raw.get("tbu_tones")
    toned_unicode = raw.get("toned_unicode")
    toned_ascii = raw.get("toned_ascii")

    tbu_tones: list[str | None] | None = None
    if isinstance(tbu_tones_raw, list):
        tbu_tones = [None if t is None else str(t) for t in tbu_tones_raw]
    elif toned_unicode:
        proj = project_tones_onto_base_text(untoned_text, str(toned_unicode), style="unicode")
        tbu_tones = list(proj.tbu_tones)
    elif toned_ascii:
        proj = project_tones_onto_base_text(untoned_text, str(toned_ascii), style="ascii")
        tbu_tones = list(proj.tbu_tones)

    if tbu_tones is not None:
        if len(tbu_tones) != len(tbu_positions):
            # Re-project cleanly if toned_unicode or toned_ascii is present, else raise
            if toned_unicode:
                proj = project_tones_onto_base_text(untoned_text, str(toned_unicode), style="unicode")
                tbu_tones = list(proj.tbu_tones)
            elif toned_ascii:
                proj = project_tones_onto_base_text(untoned_text, str(toned_ascii), style="ascii")
                tbu_tones = list(proj.tbu_tones)
            else:
                raise ValueError(
                    f"Record {rec_id!r}: len(tbu_tones)={len(tbu_tones)} != "
                    f"len(TBU positions)={len(tbu_positions)} for {untoned_text!r}"
                )
        if not toned_unicode:
            toned_unicode = apply_surface_tones(untoned_text, tbu_tones, style="unicode", strict=True)
        if not toned_ascii:
            toned_ascii = apply_surface_tones(untoned_text, tbu_tones, style="ascii", strict=True)
    else:
        tbu_tones = []
        toned_unicode = str(toned_unicode or "")
        toned_ascii = str(toned_ascii or "")

    conf_raw = raw.get("mean_confidence", 1.0)
    try:
        mean_confidence = float(1.0 if conf_raw is None else conf_raw)
    except (TypeError, ValueError):
        mean_confidence = 1.0
    if not math.isfinite(mean_confidence):
        mean_confidence = 1.0
    mean_confidence = max(0.0, min(1.0, mean_confidence))

    # Per-TBU confidences (aligned 1:1 with tbu_tones); optional field from Step 2.1 v2
    tbu_conf_raw = raw.get("tbu_confidences")
    tbu_confidences: list[float] | None = None
    if isinstance(tbu_conf_raw, list):
        tbu_confidences = []
        for c in tbu_conf_raw:
            try:
                cv = float(1.0 if c is None else c)
            except (TypeError, ValueError):
                cv = 1.0
            if not math.isfinite(cv):
                cv = 1.0
            tbu_confidences.append(max(0.0, min(1.0, cv)))
        # Align with tbu_tones length if possible
        if tbu_tones is not None and len(tbu_confidences) != len(tbu_tones):
            if len(tbu_confidences) < len(tbu_tones):
                tbu_confidences = tbu_confidences + [1.0] * (len(tbu_tones) - len(tbu_confidences))
            else:
                tbu_confidences = tbu_confidences[: len(tbu_tones)]

    return {
        "id": rec_id,
        "speaker_id": speaker_id,
        "source": source,
        "untoned_text": untoned_text,
        "toned_unicode": unicodedata.normalize("NFC", str(toned_unicode)),
        "toned_ascii": unicodedata.normalize("NFC", str(toned_ascii)),
        "tbu_tones": tbu_tones,
        "mean_confidence": mean_confidence,
        "tbu_confidences": tbu_confidences,
        "split": _normalize_split_name(raw.get("split")),
    }


def load_step21_jsonl(
    paths: Path | str | Sequence[Path | str],
    *,
    min_confidence: float = 0.0,
    require_targets: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one or more Step 2.1 JSONL files with optional confidence threshold filtering."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    records: list[dict[str, Any]] = []
    total_read = 0
    filtered_low_conf = 0
    filtered_empty = 0

    for p in path_list:
        with p.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                total_read += 1
                obj = json.loads(line)
                rec = normalize_step21_record(obj, index=total_read - 1)
                if not rec["untoned_text"]:
                    filtered_empty += 1
                    continue
                if require_targets and not rec["toned_unicode"] and not rec["toned_ascii"]:
                    filtered_empty += 1
                    continue
                if rec["mean_confidence"] < min_confidence:
                    filtered_low_conf += 1
                    continue
                records.append(rec)

    stats = {
        "paths": [str(p) for p in path_list],
        "total_read": total_read,
        "kept": len(records),
        "filtered_low_confidence": filtered_low_conf,
        "filtered_empty": filtered_empty,
        "min_confidence": float(min_confidence),
    }
    return records, stats


def verify_speaker_disjoint_splits(
    splits: dict[str, Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    """Verify strict speaker disjointness across `train`, `val`, and `test` splits."""
    spk_sets = {
        name: {str(r["speaker_id"]) for r in rows}
        for name, rows in splits.items()
    }
    overlaps: dict[str, list[str]] = {}
    names = sorted(spk_sets.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = sorted(spk_sets[a] & spk_sets[b])
            if inter:
                overlaps[f"{a}&{b}"] = inter

    text_sets = {
        name: {str(r["untoned_text"]).strip().lower() for r in rows}
        for name, rows in splits.items()
    }
    text_overlaps: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            text_overlaps[f"{a}&{b}"] = len(text_sets[a] & text_sets[b])

    return {
        "is_speaker_disjoint": len(overlaps) == 0,
        "speaker_overlaps": overlaps,
        "speaker_counts": {k: len(v) for k, v in spk_sets.items()},
        "speakers": {k: sorted(v) for k, v in spk_sets.items()},
        "record_counts": {k: len(v) for k, v in splits.items()},
        "text_overlap_counts": text_overlaps,
    }


def assign_speaker_disjoint_splits(
    records: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    respect_existing_split: bool = True,
    force_resplit: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Partition Step 2.1 records into speaker-disjoint `train` / `val` / `test` splits.

    If `respect_existing_split=True` and `force_resplit=False`, honors pre-assigned
    `split` labels ONLY when they cover all records (at least `train` + `val`/`test`)
    AND pass strict speaker-disjoint verification. Otherwise performs deterministic
    speaker-grouped allocation targeting `(1 - val_ratio - test_ratio, val_ratio, test_ratio)`.
    """
    if not records:
        raise ValueError("Cannot split empty record list")
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")

    # Check if existing split annotations are complete and strictly speaker-disjoint
    if respect_existing_split and not force_resplit:
        existing: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        all_valid = True
        for r in records:
            sp = _normalize_split_name(r.get("split"))
            if sp in existing:
                rec_copy = dict(r)
                rec_copy["split"] = sp
                existing[sp].append(rec_copy)
            else:
                all_valid = False
                break
        if all_valid and len(existing["train"]) > 0 and (len(existing["val"]) > 0 or len(existing["test"]) > 0):
            check = verify_speaker_disjoint_splits(existing)
            if check["is_speaker_disjoint"]:
                check["split_mode"] = "existing_verified_disjoint"
                return existing, check

    # Group strictly by speaker_id
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_speaker[str(r["speaker_id"])].append(dict(r))

    speakers = sorted(by_speaker.keys())
    n_spk = len(speakers)
    if n_spk < 2:
        raise ValueError(
            f"Speaker-disjoint splitting requires at least 2 distinct speakers, found {n_spk}: {speakers}"
        )

    rng = random.Random(seed)
    # Deterministic seeded shuffle, then sort primarily by descending count with tie-break by seeded order
    shuffled_order = {spk: idx for idx, spk in enumerate(rng.sample(speakers, n_spk))}

    total_recs = len(records)
    target_test = int(round(total_recs * test_ratio)) if test_ratio > 0 else 0
    target_val = int(round(total_recs * val_ratio)) if val_ratio > 0 else 0

    assigned: dict[str, str] = {}
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    # Reserve at least 1 speaker for test (if test_ratio > 0 and n_spk >= 3) and 1 for val (if val_ratio > 0)
    # Prefer smaller/medium speakers first for val/test so huge single speakers stay in train.
    spk_by_size = sorted(speakers, key=lambda s: (len(by_speaker[s]), shuffled_order[s]))
    remaining = list(spk_by_size)

    if test_ratio > 0 and n_spk >= 3:
        # Pick smallest-eligible speakers from seeded shuffle among bottom 75% to avoid starving train
        pool_n = max(1, int(math.ceil(0.75 * len(remaining))))
        cand = sorted(remaining[:pool_n], key=lambda s: shuffled_order[s])
        pick = cand[0]
        assigned[pick] = "test"
        counts["test"] += len(by_speaker[pick])
        remaining.remove(pick)

    if val_ratio > 0 and len(remaining) >= 2:
        pool_n = max(1, int(math.ceil(0.75 * len(remaining))))
        cand = sorted(remaining[:pool_n], key=lambda s: shuffled_order[s])
        pick = cand[0]
        assigned[pick] = "val"
        counts["val"] += len(by_speaker[pick])
        remaining.remove(pick)

    # Greedily allocate remaining speakers in seeded order toward target counts,
    # always keeping at least 1 speaker available for train.
    remaining.sort(key=lambda s: shuffled_order[s])
    for idx, spk in enumerate(remaining):
        sz = len(by_speaker[spk])
        left_after = len(remaining) - idx - 1
        if counts["train"] == 0 and left_after == 0:
            assigned[spk] = "train"
            counts["train"] += sz
            continue
        need_test = target_test - counts["test"]
        need_val = target_val - counts["val"]
        # Assign to test or val if deficit exists AND we won't starve train
        if test_ratio > 0 and need_test > 0 and (counts["train"] > 0 or left_after > 0):
            if abs((counts["test"] + sz) - target_test) <= abs(counts["test"] - target_test) or counts["test"] == 0:
                assigned[spk] = "test"
                counts["test"] += sz
                continue
        if val_ratio > 0 and need_val > 0 and (counts["train"] > 0 or left_after > 0):
            if abs((counts["val"] + sz) - target_val) <= abs(counts["val"] - target_val) or counts["val"] == 0:
                assigned[spk] = "val"
                counts["val"] += sz
                continue
        assigned[spk] = "train"
        counts["train"] += sz

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for spk in speakers:
        sp_name = assigned[spk]
        for rec in by_speaker[spk]:
            rec["split"] = sp_name
            splits[sp_name].append(rec)

    meta = verify_speaker_disjoint_splits(splits)
    if not meta["is_speaker_disjoint"]:
        raise RuntimeError(f"Internal error: speaker overlap detected: {meta['speaker_overlaps']}")
    meta["split_mode"] = "assigned_speaker_disjoint"
    meta["seed"] = seed
    meta["val_ratio"] = val_ratio
    meta["test_ratio"] = test_ratio
    return splits, meta


def compute_sample_weight(
    confidence: float,
    *,
    mode: str = "clipped",
    min_weight: float = 0.25,
    max_weight: float = 1.0,
    power: float = 1.0,
) -> float:
    """Compute per-example training loss weight from Step 2.1 `mean_confidence`."""
    c = max(0.0, min(1.0, float(confidence)))
    if mode == "none":
        return 1.0
    if mode == "linear":
        return max(1e-4, c)
    if mode == "clipped":
        return max(float(min_weight), min(float(max_weight), c))
    if mode == "power":
        w = c ** float(power)
        return max(float(min_weight), min(float(max_weight), w))
    raise ValueError(f"Unsupported confidence weighting mode: {mode!r}")


# ---------------------------------------------------------------------------
# 2b. Per-TBU Confidence Masking, WAXAL Upsampling, Lexicon & Grammatical-Tone Mix
# ---------------------------------------------------------------------------
def _get_tone_diacritic_bytes(style: str) -> dict[str, bytes]:
    """Return the UTF-8 byte sequences of the tone diacritic marks for each tone label.

    For Unicode style: combining acute (H), combining grave (L), and the !H diacritic
    (combining acute + downstep sign, or combining macron).
    For ASCII style: the ``:H``, ``:L``, ``:!H`` tag suffixes.
    """
    if style == "ascii":
        return {
            "H": b":H",
            "L": b":L",
            "!H": b":!H",
        }
    # Unicode style
    return {
        "H": COMBINING_ACUTE.encode("utf-8"),
        "L": COMBINING_GRAVE.encode("utf-8"),
        # !H in Unicode is combining acute + downstep sign (ꜜ), or combining macron
        "!H": (COMBINING_ACUTE + DOWNSTEP_SIGN).encode("utf-8"),
        # Also handle macron as an alternative !H representation
        "!H_macron": COMBINING_MACRON.encode("utf-8"),
    }


def _find_tbu_diacritic_byte_spans(
    target_text: str,
    *,
    style: str = "unicode",
) -> list[list[tuple[int, int]]]:
    """Return per-TBU UTF-8 byte spans `(start, end)` of tone diacritics in `target_text`.

    The returned list is aligned 1-to-1 with `find_akan_tbu_positions(untoned)`.
    - For ASCII style: spans cover only the `:H`, `:L`, `:!H` tag bytes (base char untouched).
    - For Unicode style:
      - Decomposed TBUs (`ɛ́`, `ɛ̀`, `ɛ́ꜜ`, `ɔ́`, `ɔ̀`, `m̀`, or NFD `a\\u0301`): spans cover
        ONLY the combining mark + downstep (`ꜜ`) bytes; base character bytes are untouched.
      - Precomposed NFC TBUs (`á`, `à`, `é`, `è`, `í`, `ì`, `ó`, `ò`, `ú`, `ù`, `ń`, `ǹ`,
        `ḿ`, plus optional `ꜜ`): spans cover the precomposed toned character bytes (+ any
        trailing `ꜜ` bytes), since NFC merges base and tone into a single UTF-8 sequence.
    - Non-TBU characters (consonants, onset nasals, spaces, punctuation) are never included.
    """
    untoned = strip_surface_tones(target_text, style=style)
    untoned_tbu_positions = find_akan_tbu_positions(untoned)
    tbu_pos_to_idx = {pos: i for i, pos in enumerate(untoned_tbu_positions)}
    spans: list[list[tuple[int, int]]] = [[] for _ in untoned_tbu_positions]

    if not untoned_tbu_positions:
        return spans

    if style == "ascii":
        idx = 0
        n = len(target_text)
        byte_offset = 0
        char_pos = 0
        while idx < n:
            m = _ASCII_CHAR_TONE_RE.match(target_text, idx)
            if m:
                base_char = m.group(1)
                full_seg = target_text[idx : m.end()]
                base_len = len(base_char.encode("utf-8"))
                full_len = len(full_seg.encode("utf-8"))
                tbu_i = tbu_pos_to_idx.get(char_pos)
                if tbu_i is not None and full_len > base_len:
                    spans[tbu_i].append((byte_offset + base_len, byte_offset + full_len))
                byte_offset += full_len
                char_pos += 1
                idx = m.end()
            else:
                byte_offset += len(target_text[idx].encode("utf-8"))
                char_pos += 1
                idx += 1
        return spans

    # Unicode style: mirror extract_tones_per_base_char base-char indexing
    byte_offset = 0
    char_pos = 0
    last_tbu_idx: int | None = None
    has_base_unit = False

    for ch in target_text:
        ch_len = len(ch.encode("utf-8"))
        ch_start = byte_offset
        ch_end = byte_offset + ch_len

        if ch == DOWNSTEP_SIGN:
            if last_tbu_idx is not None:
                spans[last_tbu_idx].append((ch_start, ch_end))
            byte_offset = ch_end
            continue

        if ch in TONE_COMBINING_MARKS:
            if last_tbu_idx is not None:
                spans[last_tbu_idx].append((ch_start, ch_end))
            byte_offset = ch_end
            continue

        if unicodedata.combining(ch) > 0 and has_base_unit:
            # Non-tone combining mark attached to previous base char; does not advance char_pos
            byte_offset = ch_end
            continue

        # New base character at char_pos
        has_base_unit = True
        tbu_i = tbu_pos_to_idx.get(char_pos)
        last_tbu_idx = tbu_i
        if tbu_i is not None:
            nfd = unicodedata.normalize("NFD", ch)
            has_precomposed_tone = any(
                sub in TONE_COMBINING_MARKS or sub == DOWNSTEP_SIGN for sub in nfd
            )
            if has_precomposed_tone:
                spans[tbu_i].append((ch_start, ch_end))

        char_pos += 1
        byte_offset = ch_end

    return spans


def _mask_tbu_diacritic_bytes(
    labels: Any,
    target_text: str,
    tbu_tones: Sequence[str | None],
    tbu_confidences: Sequence[float] | None,
    tokenizer: Any,
    *,
    mask_threshold: float = 0.90,
    downstep_mask_threshold: float | None = None,
    weight_mode: str = "mask",
    style: str = "unicode",
) -> tuple[Any, int, int]:
    """Mask (set to -100) the tone-diacritic byte tokens of low-confidence TBUs.

    ByT5 tokenizes UTF-8 bytes with a +3 special-token offset (0=pad, 1=eos, 2=unk;
    byte `b` -> token ID `b + 3`) and appends EOS at the end.  This function locates
    the exact UTF-8 byte spans of tone diacritics for each TBU, maps them 1-to-1 to
    ByT5 label token positions (never masking EOS, padding, or separate base-character
    bytes), and sets tokens to `-100` when the TBU confidence is below `mask_threshold`
    (or `downstep_mask_threshold` for `!H` TBUs when provided).

    Returns `(masked_labels, n_diacritic_bytes_masked, n_diacritic_bytes_total)`.
    """
    effective_downstep_threshold = (
        downstep_mask_threshold if downstep_mask_threshold is not None else mask_threshold
    )
    if weight_mode != "mask" or (mask_threshold <= 0.0 and effective_downstep_threshold <= 0.0):
        return labels, 0, 0
    if tbu_confidences is None or len(tbu_confidences) == 0:
        return labels, 0, 0
    if len(tbu_confidences) != len(tbu_tones):
        return labels, 0, 0

    tbu_byte_spans = _find_tbu_diacritic_byte_spans(target_text, style=style)
    if len(tbu_byte_spans) != len(tbu_tones):
        return labels, 0, 0

    target_bytes = target_text.encode("utf-8")
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        target_token_ids = list(tokenizer.encode(target_text, add_special_tokens=False))
    else:
        # Standard ByT5 byte-to-token mapping: token_id = byte + 3
        target_token_ids = [b + 3 for b in target_bytes]

    # Verify 1:1 UTF-8 byte-to-token correspondence (guaranteed for ByT5)
    if len(target_token_ids) != len(target_bytes):
        return labels, 0, 0

    labels_list = labels.tolist() if hasattr(labels, "tolist") else list(labels)
    seq_len = len(labels_list)
    if seq_len == 0:
        return labels, 0, 0

    eos_token_id = getattr(tokenizer, "eos_token_id", 1) if tokenizer is not None else 1

    # Locate active target content span strictly before EOS and -100 padding
    content_end = seq_len
    for pos, tid in enumerate(labels_list):
        if tid == -100 or (eos_token_id is not None and tid == eos_token_id):
            content_end = pos
            break

    if content_end == 0:
        return labels, 0, 0

    match_len = min(len(target_token_ids), content_end)
    if labels_list[:match_len] == target_token_ids[:match_len]:
        target_start = 0
    else:
        target_start = None
        for start in range(content_end):
            rem = min(len(target_token_ids), content_end - start)
            if rem > 0 and labels_list[start : start + rem] == target_token_ids[:rem]:
                target_start = start
                break
        if target_start is None:
            return labels, 0, 0

    n_masked = 0
    n_total_diacritics = 0
    new_labels = labels.clone() if hasattr(labels, "clone") else list(labels_list)

    for tbu_i, (conf, spans) in enumerate(zip(tbu_confidences, tbu_byte_spans)):
        tone = tbu_tones[tbu_i]
        if tone is None or tone not in VALID_TONE_LABELS:
            continue
        if not spans:
            continue
        thresh = (
            downstep_mask_threshold
            if (tone == "!H" and downstep_mask_threshold is not None)
            else mask_threshold
        )
        for start_byte, end_byte in spans:
            for byte_pos in range(start_byte, end_byte):
                token_pos = target_start + byte_pos
                if 0 <= token_pos < content_end:
                    n_total_diacritics += 1
                    if float(conf) < thresh:
                        new_labels[token_pos] = -100
                        n_masked += 1

    return new_labels, n_masked, n_total_diacritics


def _load_wiktionary_lexicon(
    lexicon_path: Path | str,
) -> list[dict[str, Any]]:
    """Load clean Wiktionary Akan tone-marked entries from the JSON file.

    Returns a list of ``{orthography, tone_sequence, dialect}`` dicts for entries
    that have a valid tone sequence and a non-empty orthography.
    """
    p = Path(lexicon_path)
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    entries = data.get("entries", []) if isinstance(data, dict) else []
    result: list[dict[str, Any]] = []
    for e in entries:
        orth = str(e.get("orthography") or "").strip()
        tones = e.get("tone_sequence")
        if not orth or not isinstance(tones, list) or not tones:
            continue
        # Only keep entries with valid tone labels
        valid = all(t in VALID_TONE_LABELS for t in tones)
        if not valid:
            continue
        # Skip entries with hyphens or non-word characters at start/end
        if orth.startswith("-") or orth.endswith("-"):
            continue
        result.append({
            "orthography": orth,
            "tone_sequence": [str(t) for t in tones],
            "dialect": str(e.get("dialect") or "Akan"),
        })
    return result


def _build_lexicon_training_examples(
    lexicon_entries: Sequence[dict[str, Any]],
    *,
    upsample: int = 1,
) -> list[dict[str, Any]]:
    """Convert Wiktionary lexicon entries into clean training records.

    Each entry becomes a train-only record with ``tbu_confidences = [1.0, ...]``.
    """
    records: list[dict[str, Any]] = []
    for entry in lexicon_entries:
        orth = entry["orthography"]
        tones = entry["tone_sequence"]
        tbu_positions = find_akan_tbu_positions(orth)
        if len(tbu_positions) != len(tones):
            # Try to align: only use if lengths match
            continue
        if not tbu_positions:
            continue
        toned_uni = apply_surface_tones(orth, tones, style="unicode", strict=True)
        toned_asc = apply_surface_tones(orth, tones, style="ascii", strict=True)
        rec = {
            "id": f"lex_{hashlib.md5(orth.encode()).hexdigest()[:8]}",
            "speaker_id": "lexicon_wiktionary",
            "source": "wiktionary_akan",
            "untoned_text": orth,
            "toned_unicode": toned_uni,
            "toned_ascii": toned_asc,
            "tbu_tones": list(tones),
            "mean_confidence": 1.0,
            "tbu_confidences": [1.0] * len(tones),
            "split": "train",
        }
        for _ in range(max(1, upsample)):
            records.append(dict(rec))
    return records


def _generate_grammatical_tone_examples() -> list[dict[str, Any]]:
    """Generate a compact, linguistically accurate set of Akan grammatical-tone templates.

    Covers:
    - Negation tone polarity (n-/m-/an- negative prefix + verb tone patterns)
    - Habitual vs stative/progressive aspect contrasts
    - Associative H.!H downstep terracing phrases
    """
    templates: list[tuple[str, list[str], str]] = [
        # Negation tone polarity
        ("Mennim no.", ["L", "H", "H", "L", "H"], "grammatical_negation"),
        ("Ennim no.", ["L", "H", "H", "L", "H"], "grammatical_negation"),
        ("Mennkɔ fie.", ["L", "H", "L", "H", "L", "H"], "grammatical_negation"),
        ("Ankɔ fie.", ["L", "H", "L", "H", "L"], "grammatical_negation"),
        ("Mmfa no mma.", ["L", "L", "H", "L", "L", "H"], "grammatical_negation"),
        # Habitual vs stative/progressive
        ("Ɔda ha anɔpa biara.", ["L", "H", "H", "L", "L", "H", "L", "H", "H"], "grammatical_aspect"),
        ("Ɔreda ha seesei.", ["L", "L", "H", "H", "L", "L", "H", "H"], "grammatical_aspect"),
        ("Wɔnnom nsuo anɔpa biara.", ["L", "H", "H", "H", "L", "H", "L", "L", "H", "L", "H", "L", "H"], "grammatical_aspect"),
        ("Wɔrennom nsuo seesei.", ["L", "L", "H", "H", "H", "L", "H", "L", "L", "H", "L", "H"], "grammatical_aspect"),
        # Associative H.!H downstep terracing
        ("Kofi dan no yɛ kɛse.", ["H", "H", "!H", "H", "L", "H", "L", "H"], "grammatical_downstep"),
        ("Ama kɔla no yɛ fɛ.", ["L", "H", "!H", "H", "H", "L", "H"], "grammatical_downstep"),
        ("Ɔhene man no yɛ kɛse.", ["L", "H", "H", "!H", "H", "L", "H", "L", "H"], "grammatical_downstep"),
        ("Sika dua no yɛ den.", ["H", "L", "H", "!H", "H", "L", "H", "L"], "grammatical_downstep"),
    ]

    records: list[dict[str, Any]] = []
    for text, tones, cat in templates:
        tbu_positions = find_akan_tbu_positions(text)
        if len(tbu_positions) != len(tones):
            # Try to adjust: pad or trim
            if len(tones) < len(tbu_positions):
                tones = tones + ["L"] * (len(tbu_positions) - len(tones))
            else:
                tones = tones[: len(tbu_positions)]
        tones, _ = enforce_akan_tone_phonology(tones)
        toned_uni = apply_surface_tones(text, tones, style="unicode", strict=True)
        toned_asc = apply_surface_tones(text, tones, style="ascii", strict=True)
        rec = {
            "id": f"gram_{cat}_{hashlib.md5(text.encode()).hexdigest()[:8]}",
            "speaker_id": "grammatical_tone_mix",
            "source": cat,
            "untoned_text": text,
            "toned_unicode": toned_uni,
            "toned_ascii": toned_asc,
            "tbu_tones": list(tones),
            "mean_confidence": 1.0,
            "tbu_confidences": [1.0] * len(tones),
            "split": "train",
        }
        records.append(rec)
    return records


def _normalize_exclude_text(text: str) -> str:
    """Normalize text for zero-leakage comparison (strip tones, NFC, collapse whitespace, lowercase)."""
    clean = strip_surface_tones(str(text), style="auto")
    clean = unicodedata.normalize("NFC", clean)
    return " ".join(clean.strip().split()).lower()


def _extract_exclude_texts_from_items(
    items: Sequence[Any],
    *,
    include_target_words: bool = True,
) -> set[str]:
    """Extract normalized exclusion texts (and optional `target_word` entries) from JSON items."""
    excluded: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            for key in ("twi_text", "untoned_text", "text", "orthography"):
                val = item.get(key)
                if val:
                    norm = _normalize_exclude_text(str(val))
                    if norm:
                        excluded.add(norm)
            if include_target_words and item.get("target_word"):
                tw_norm = _normalize_exclude_text(str(item["target_word"]))
                if tw_norm:
                    excluded.add(tw_norm)
        elif isinstance(item, str):
            norm = _normalize_exclude_text(item)
            if norm:
                excluded.add(norm)
    return excluded


def _load_exclude_texts(
    exclude_json_path: Path | str | Sequence[Path | str] | None,
    *,
    include_target_words: bool = True,
) -> set[str]:
    """Load normalized texts to exclude from training (zero-leakage guard).

    Accepts a single JSON path or a sequence of JSON paths (e.g. `minimal_pairs_40.json`,
    `eval_sentences_30.json`).
    """
    excluded: set[str] = set()
    if exclude_json_path is None:
        return excluded
    if isinstance(exclude_json_path, (str, Path)):
        paths: list[Path | str] = [exclude_json_path]
    else:
        paths = list(exclude_json_path)

    for raw_p in paths:
        if raw_p is None:
            continue
        p = Path(raw_p)
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            excluded |= _extract_exclude_texts_from_items(
                data, include_target_words=include_target_words
            )
        elif isinstance(data, dict):
            for key in ("entries", "items", "texts", "sentences"):
                if isinstance(data.get(key), list):
                    excluded |= _extract_exclude_texts_from_items(
                        data[key], include_target_words=include_target_words
                    )
    return excluded


def _filter_zero_leakage(
    records: list[dict[str, Any]],
    exclude_texts: Iterable[str] | None = None,
    *,
    exclude_json_paths: Sequence[Path | str] | None = None,
    include_target_words: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Filter out any training records whose normalized text matches excluded eval texts.

    Normalizes both record text and exclusion texts (tone-stripped, NFC, collapsed
    whitespace, lowercase, plus punctuation-trimmed comparison) so `minimal_pairs_40.json`,
    `eval_sentences_30.json`, and any extra JSON files are strictly excluded.

    Returns `(filtered_records, n_excluded)`.
    """
    norm_excluded: set[str] = set()
    if exclude_texts is not None:
        for t in exclude_texts:
            if t:
                nt = _normalize_exclude_text(str(t))
                if nt:
                    norm_excluded.add(nt)
                    trimmed = nt.rstrip(".!?,;:")
                    if trimmed:
                        norm_excluded.add(trimmed)
    if exclude_json_paths:
        for nt in _load_exclude_texts(
            exclude_json_paths, include_target_words=include_target_words
        ):
            norm_excluded.add(nt)
            trimmed = nt.rstrip(".!?,;:")
            if trimmed:
                norm_excluded.add(trimmed)

    if not norm_excluded:
        return records, 0

    kept: list[dict[str, Any]] = []
    n_excluded = 0
    for r in records:
        raw_txt = r.get("untoned_text") or r.get("text") or r.get("orthography") or ""
        nt = _normalize_exclude_text(str(raw_txt))
        nt_trimmed = nt.rstrip(".!?,;:")
        if nt and (nt in norm_excluded or (nt_trimmed and nt_trimmed in norm_excluded)):
            n_excluded += 1
            continue
        kept.append(r)
    return kept, n_excluded


def _upsample_waxal(
    records: list[dict[str, Any]],
    upsample: int,
) -> tuple[list[dict[str, Any]], int]:
    """Upsample ``waxal_twi`` source records in the train split by ``upsample``x.

    Returns (upsampled_records, n_waxal_original).
    """
    if upsample <= 1:
        return records, 0
    waxal_recs = [r for r in records if str(r.get("source", "")).lower() == "waxal_twi"]
    if not waxal_recs:
        return records, 0
    # Add (upsample - 1) copies of each waxal record
    result = list(records)
    for _ in range(upsample - 1):
        for r in waxal_recs:
            result.append(dict(r))
    return result, len(waxal_recs)


# ---------------------------------------------------------------------------
# 3. Kill-Gate 2.2 Metrics: Syllable DER-Tone & Minimal-Pair Disambiguation
# ---------------------------------------------------------------------------
def compute_syllable_der_tone(
    gold_records: Sequence[dict[str, Any]],
    predictions: Sequence[ProjectionResult],
) -> dict[str, Any]:
    """Compute unseen-speaker syllable DER-tone, base-text preservation, and confusion stats."""
    if len(gold_records) != len(predictions):
        raise ValueError(f"Length mismatch: {len(gold_records)} gold vs {len(predictions)} predictions")

    total_tbus = 0
    total_errors = 0
    binary_hl_errors = 0
    exact_utterances = 0

    raw_base_preserved_n = 0
    raw_eps_openo_preserved_n = 0
    guarded_base_preserved_n = 0
    guard_modified_n = 0
    total_fallback_tbus = 0
    total_phonology_repairs = 0

    # High-confidence TBU stats (tbu_confidence >= 0.95)
    hc_total_tbus = 0
    hc_total_errors = 0

    # !H specific stats for precision/recall/F1
    ds_tp = 0  # gold !H, pred !H
    ds_fp = 0  # gold not !H, pred !H
    ds_fn = 0  # gold !H, pred not !H
    ds_gold_count = 0
    ds_pred_count = 0

    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in TONE_STATES} for g in TONE_STATES}
    per_speaker: dict[str, dict[str, int]] = defaultdict(lambda: {"tbus": 0, "errors": 0, "utterances": 0})

    for rec, pred in zip(gold_records, predictions):
        spk = str(rec.get("speaker_id") or "unknown")
        gold_tones = rec.get("tbu_tones") or []
        pred_tones = pred.tbu_tones
        tbu_confs = rec.get("tbu_confidences")

        if pred.raw_base_preserved:
            raw_base_preserved_n += 1
        if pred.raw_eps_openo_preserved:
            raw_eps_openo_preserved_n += 1
        if pred.guarded_base_preserved:
            guarded_base_preserved_n += 1
        if pred.guard_modified:
            guard_modified_n += 1
        total_fallback_tbus += pred.n_filled_fallback
        total_phonology_repairs += pred.n_phonology_repaired

        if len(gold_tones) != len(pred_tones):
            raise ValueError(
                f"TBU count mismatch on record {rec.get('id')!r}: "
                f"gold={len(gold_tones)} vs pred={len(pred_tones)}"
            )

        utt_errors = 0
        utt_eval_tbus = 0
        for tbu_i, (g, p) in enumerate(zip(gold_tones, pred_tones)):
            if g is None or g not in VALID_TONE_LABELS:
                continue
            utt_eval_tbus += 1
            total_tbus += 1
            per_speaker[spk]["tbus"] += 1
            confusion[g][p] += 1

            # !H precision/recall tracking
            if g == "!H":
                ds_gold_count += 1
            if p == "!H":
                ds_pred_count += 1
            if g == "!H" and p == "!H":
                ds_tp += 1
            elif g != "!H" and p == "!H":
                ds_fp += 1
            elif g == "!H" and p != "!H":
                ds_fn += 1

            # High-confidence TBU tracking
            conf_val = 1.0
            if tbu_confs is not None and tbu_i < len(tbu_confs) and tbu_confs[tbu_i] is not None:
                conf_val = float(tbu_confs[tbu_i])
            if conf_val >= 0.95:
                hc_total_tbus += 1
                if p != g:
                    hc_total_errors += 1

            if p != g:
                total_errors += 1
                utt_errors += 1
                per_speaker[spk]["errors"] += 1
            g_bin = "H" if g == "!H" else g
            p_bin = "H" if p == "!H" else p
            if p_bin != g_bin:
                binary_hl_errors += 1

        per_speaker[spk]["utterances"] += 1
        if utt_eval_tbus > 0 and utt_errors == 0:
            exact_utterances += 1

    n_utts = len(gold_records)
    der_tone = (total_errors / total_tbus) if total_tbus > 0 else 0.0
    binary_hl_der = (binary_hl_errors / total_tbus) if total_tbus > 0 else 0.0
    der_tone_high_conf = (hc_total_errors / hc_total_tbus) if hc_total_tbus > 0 else 0.0

    # !H precision/recall/F1
    ds_precision = ds_tp / (ds_tp + ds_fp) if (ds_tp + ds_fp) > 0 else 0.0
    ds_recall = ds_tp / (ds_tp + ds_fn) if (ds_tp + ds_fn) > 0 else 0.0
    ds_f1 = (2 * ds_precision * ds_recall / (ds_precision + ds_recall)) if (ds_precision + ds_recall) > 0 else 0.0

    # Per-class P/R/F1
    per_tone_metrics: dict[str, dict[str, float | int]] = {}
    for t in TONE_STATES:
        tp = confusion[t][t]
        fn = sum(confusion[t][p] for p in TONE_STATES if p != t)
        fp = sum(confusion[g][t] for g in TONE_STATES if g != t)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_score = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec_score / (prec + rec_score)) if (prec + rec_score) > 0 else 0.0
        per_tone_metrics[t] = {
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec_score, 4),
            "f1": round(f1, 4),
        }

    speaker_breakdown: dict[str, dict[str, Any]] = {}
    speaker_ders: list[float] = []
    for spk, st in sorted(per_speaker.items()):
        s_der = (st["errors"] / st["tbus"]) if st["tbus"] > 0 else 0.0
        speaker_ders.append(s_der)
        speaker_breakdown[spk] = {
            "utterances": st["utterances"],
            "tbus": st["tbus"],
            "errors": st["errors"],
            "der_tone": round(s_der, 4),
        }

    macro_speaker_der = (sum(speaker_ders) / len(speaker_ders)) if speaker_ders else 0.0

    return {
        "n_utterances": n_utts,
        "n_speakers": len(speaker_breakdown),
        "total_tbus": total_tbus,
        "total_tone_errors": total_errors,
        "der_tone": round(der_tone, 6),
        "der_tone_pct": round(100.0 * der_tone, 2),
        "der_tone_high_conf": round(der_tone_high_conf, 6),
        "der_tone_high_conf_pct": round(100.0 * der_tone_high_conf, 2),
        "high_conf_tbus": hc_total_tbus,
        "high_conf_errors": hc_total_errors,
        "downstep_h": {
            "gold_count": ds_gold_count,
            "pred_count": ds_pred_count,
            "tp": ds_tp,
            "fp": ds_fp,
            "fn": ds_fn,
            "precision": round(ds_precision, 4),
            "recall": round(ds_recall, 4),
            "f1": round(ds_f1, 4),
        },
        "macro_speaker_der_tone": round(macro_speaker_der, 6),
        "binary_hl_der": round(binary_hl_der, 6),
        "utterance_exact_match_rate": round((exact_utterances / n_utts) if n_utts > 0 else 0.0, 6),
        "raw_base_preservation_rate": round((raw_base_preserved_n / n_utts) if n_utts > 0 else 1.0, 6),
        "raw_eps_openo_preservation_rate": round(
            (raw_eps_openo_preserved_n / n_utts) if n_utts > 0 else 1.0, 6
        ),
        "guarded_base_preservation_rate": round(
            (guarded_base_preserved_n / n_utts) if n_utts > 0 else 1.0, 6
        ),
        "guard_intervention_rate": round((guard_modified_n / n_utts) if n_utts > 0 else 0.0, 6),
        "total_fallback_tbus": total_fallback_tbus,
        "total_phonology_repairs": total_phonology_repairs,
        "per_tone": per_tone_metrics,
        "confusion_matrix": confusion,
        "per_speaker": speaker_breakdown,
    }


def _find_target_span(twi_text: str, target_word: str) -> tuple[int, int]:
    """Locate the target word/phrase inside `twi_text` with whole-word Unicode boundaries."""
    pattern = re.compile(rf"(?<!\w){re.escape(target_word)}(?!\w)", flags=re.IGNORECASE | re.UNICODE)
    m = pattern.search(twi_text)
    if m:
        return m.start(), m.end()
    idx = twi_text.lower().find(target_word.lower())
    if idx >= 0:
        return idx, idx + len(target_word)
    raise ValueError(f"Target word/phrase {target_word!r} not found in {twi_text!r}")


def _collapse_adjacent(seq: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in seq:
        if not out or out[-1] != item:
            out.append(item)
    return out


def _extract_span_tone_views(
    base_text: str,
    tbu_tones: Sequence[str],
    span_start: int,
    span_end: int,
) -> dict[str, list[str]]:
    """Return TBU-level, vowel-nucleus-level, and syllable-collapsed tone views on a target span."""
    tbu_positions = find_akan_tbu_positions(base_text)
    span_pos_tones: list[tuple[int, str, str]] = []
    for pos, tone in zip(tbu_positions, tbu_tones):
        if span_start <= pos < span_end:
            span_pos_tones.append((pos, base_text[pos], tone))

    tbu_view = [t for _, _, t in span_pos_tones]

    # Vowel-nucleus view: drop post-vocalic coda nasals (`pam`, `dan`, `ankɔ`, `antɔ`)
    vowel_view: list[str] = []
    vowel_pos_tones: list[tuple[int, str, str]] = []
    for pos, ch, tone in span_pos_tones:
        if ch in AKAN_NASALS and pos > span_start and base_text[pos - 1] in AKAN_VOWELS:
            continue
        vowel_view.append(tone)
        vowel_pos_tones.append((pos, ch, tone))

    # Syllable-collapsed view: merge adjacent vowel nuclei in the same word that share a tone
    # (e.g. geminate `ɔɔ`, `aa`, or final diphthong `eɛ`)
    syl_view: list[str] = []
    prev_pos = -10
    for pos, _ch, tone in vowel_pos_tones:
        if pos == prev_pos + 1 and syl_view and syl_view[-1] == tone:
            prev_pos = pos
            continue
        syl_view.append(tone)
        prev_pos = pos

    return {
        "tbu": tbu_view,
        "vowel_nucleus": vowel_view,
        "syllable_collapsed": syl_view,
    }


def _match_expected_tone_pattern(
    views: dict[str, list[str]],
    expected_tones: Sequence[str],
) -> tuple[bool, str, list[str]]:
    """Compare predicted target-span tone views against `expected_tone_pattern`."""
    exp = list(expected_tones)
    exp_norm, exp_repairs = enforce_akan_tone_phonology(exp)
    exp_candidates: list[tuple[list[str], str]] = [(exp, "")]
    if exp_repairs > 0 and exp_norm != exp:
        exp_candidates.append((exp_norm, "_phon_norm"))

    tbu_view = views["tbu"]
    vowel_view = views["vowel_nucleus"]
    syl_view = views["syllable_collapsed"]

    for cand, suffix in exp_candidates:
        if tbu_view == cand:
            return True, f"exact_tbu{suffix}", tbu_view
        if len(cand) < len(tbu_view) and vowel_view == cand:
            return True, f"vowel_nucleus{suffix}", vowel_view
        if len(cand) < len(tbu_view) and syl_view == cand:
            return True, f"syllable_collapsed{suffix}", syl_view
        # Multi-word phrase contour controls (e.g. H.L.H.L.H downdrift or H.H.H plateau)
        if len(cand) < len(vowel_view):
            exp_has_ds = "!H" in cand
            pred_has_ds = "!H" in tbu_view
            if exp_has_ds == pred_has_ds and _collapse_adjacent(vowel_view) == _collapse_adjacent(cand):
                return True, f"phrase_contour{suffix}", vowel_view

    # Report closest-length view for diagnostics
    chosen = vowel_view if abs(len(vowel_view) - len(exp)) < abs(len(tbu_view) - len(exp)) else tbu_view
    return False, "mismatch", chosen


def evaluate_minimal_pairs(
    minimal_pairs: Sequence[dict[str, Any]],
    predict_fn: Callable[[Sequence[str]], Sequence[ProjectionResult]],
) -> dict[str, Any]:
    """Evaluate contextual tone disambiguation on `minimal_pairs_40.json`."""
    if not minimal_pairs:
        return {
            "n_items": 0,
            "n_pairs": 0,
            "item_exact_accuracy": 0.0,
            "pair_disambiguation_accuracy": 0.0,
            "pair_distinct_rate": 0.0,
            "guarded_base_preservation_rate": 1.0,
            "raw_base_preservation_rate": 1.0,
            "by_category": {},
            "items": [],
            "pairs": [],
        }

    texts = [str(item["twi_text"]) for item in minimal_pairs]
    preds = list(predict_fn(texts))
    if len(preds) != len(minimal_pairs):
        raise ValueError(f"predict_fn returned {len(preds)} predictions for {len(minimal_pairs)} items")

    item_results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item, pred in zip(minimal_pairs, preds):
        text = str(item["twi_text"])
        target_word = str(item["target_word"])
        expected_pattern = str(item["expected_tone_pattern"]).strip()
        expected_tones = [tok.strip() for tok in expected_pattern.split(".") if tok.strip()]

        span_start, span_end = _find_target_span(pred.untoned_text, target_word)
        views = _extract_span_tone_views(pred.untoned_text, pred.tbu_tones, span_start, span_end)
        matched, match_mode, pred_view = _match_expected_tone_pattern(views, expected_tones)

        res = {
            "id": str(item["id"]),
            "pair_group": str(item["pair_group"]),
            "category": str(item.get("category") or "unknown"),
            "twi_text": text,
            "target_word": target_word,
            "expected_tone_pattern": expected_pattern,
            "expected_tones": expected_tones,
            "pred_target_tbu_tones": views["tbu"],
            "pred_target_vowel_tones": views["vowel_nucleus"],
            "pred_compared_tones": pred_view,
            "pred_toned_unicode": pred.guarded_unicode,
            "matched": matched,
            "match_mode": match_mode,
            "raw_base_preserved": pred.raw_base_preserved,
            "guarded_base_preserved": pred.guarded_base_preserved,
        }
        item_results.append(res)
        by_id[res["id"]] = res
        groups[res["pair_group"]].append(res)

    pair_results: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, int]] = defaultdict(
        lambda: {"items": 0, "items_matched": 0, "pairs": 0, "pairs_disambiguated": 0, "pairs_distinct": 0}
    )

    for res in item_results:
        c = by_cat[res["category"]]
        c["items"] += 1
        if res["matched"]:
            c["items_matched"] += 1

    for pg, members in sorted(groups.items()):
        cat = members[0]["category"]
        both_matched = all(m["matched"] for m in members)
        distinct_tbu = len({tuple(m["pred_target_tbu_tones"]) for m in members}) == len(members)
        distinct_compared = len({tuple(m["pred_compared_tones"]) for m in members}) == len(members)
        distinct = bool(distinct_tbu or distinct_compared)
        disambiguated = bool(both_matched and distinct)
        pair_results.append(
            {
                "pair_group": pg,
                "category": cat,
                "item_ids": [m["id"] for m in members],
                "target_words": [m["target_word"] for m in members],
                "expected_patterns": [m["expected_tone_pattern"] for m in members],
                "pred_tbu_patterns": [".".join(m["pred_target_tbu_tones"]) for m in members],
                "all_items_matched": both_matched,
                "distinct_predictions": distinct,
                "disambiguated": disambiguated,
            }
        )
        c = by_cat[cat]
        c["pairs"] += 1
        if disambiguated:
            c["pairs_disambiguated"] += 1
        if distinct:
            c["pairs_distinct"] += 1

    n_items = len(item_results)
    n_pairs = len(pair_results)
    item_acc = sum(1 for r in item_results if r["matched"]) / n_items
    pair_acc = (sum(1 for p in pair_results if p["disambiguated"]) / n_pairs) if n_pairs > 0 else 0.0
    pair_distinct = (sum(1 for p in pair_results if p["distinct_predictions"]) / n_pairs) if n_pairs > 0 else 0.0
    raw_pres = sum(1 for r in item_results if r["raw_base_preserved"]) / n_items
    guarded_pres = sum(1 for r in item_results if r["guarded_base_preserved"]) / n_items

    cat_summary: dict[str, dict[str, Any]] = {}
    for cat, st in sorted(by_cat.items()):
        cat_summary[cat] = {
            **st,
            "item_exact_accuracy": round(st["items_matched"] / st["items"], 4) if st["items"] else 0.0,
            "pair_disambiguation_accuracy": (
                round(st["pairs_disambiguated"] / st["pairs"], 4) if st["pairs"] else 0.0
            ),
            "pair_distinct_rate": round(st["pairs_distinct"] / st["pairs"], 4) if st["pairs"] else 0.0,
        }

    return {
        "n_items": n_items,
        "n_pairs": n_pairs,
        "item_exact_accuracy": round(item_acc, 6),
        "item_exact_accuracy_pct": round(100.0 * item_acc, 2),
        "pair_disambiguation_accuracy": round(pair_acc, 6),
        "pair_disambiguation_accuracy_pct": round(100.0 * pair_acc, 2),
        "pair_distinct_rate": round(pair_distinct, 6),
        "raw_base_preservation_rate": round(raw_pres, 6),
        "guarded_base_preservation_rate": round(guarded_pres, 6),
        "by_category": cat_summary,
        "items": item_results,
        "pairs": pair_results,
    }


def evaluate_kill_gate_22(
    eval_records: Sequence[dict[str, Any]],
    predict_fn: Callable[[Sequence[str]], Sequence[ProjectionResult]],
    *,
    minimal_pairs: Sequence[dict[str, Any]] | None = None,
    train_speakers: Iterable[str] | None = None,
    max_der_tone: float = 0.15,
    strict_der_tone: float = 0.12,
    min_pair_accuracy: float = 0.70,
) -> dict[str, Any]:
    """Run full Kill-Gate 2.2 evaluation: DER-tone, base-text preservation, and minimal pairs."""
    eval_texts = [str(r["untoned_text"]) for r in eval_records]
    eval_preds = list(predict_fn(eval_texts)) if eval_records else []
    der_report = compute_syllable_der_tone(eval_records, eval_preds)

    eval_speakers = {str(r["speaker_id"]) for r in eval_records}
    speaker_overlap: list[str] = []
    if train_speakers is not None:
        speaker_overlap = sorted(eval_speakers & {str(s) for s in train_speakers})

    mp_report = evaluate_minimal_pairs(minimal_pairs, predict_fn) if minimal_pairs is not None else None

    der_pass = der_report["der_tone"] <= max_der_tone
    der_strict_pass = der_report["der_tone"] <= strict_der_tone
    base_pres_pass = der_report["guarded_base_preservation_rate"] == 1.0
    if mp_report is not None:
        base_pres_pass = base_pres_pass and (mp_report["guarded_base_preservation_rate"] == 1.0)
    mp_pass = True if mp_report is None else (mp_report["pair_disambiguation_accuracy"] >= min_pair_accuracy)
    unseen_speakers_verified = (len(speaker_overlap) == 0) if train_speakers is not None else None

    overall_pass = bool(der_pass and base_pres_pass and (unseen_speakers_verified is not False))

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "max_der_tone": max_der_tone,
            "strict_der_tone": strict_der_tone,
            "required_guarded_base_preservation_rate": 1.0,
            "min_pair_disambiguation_accuracy": min_pair_accuracy,
        },
        "gates": {
            "der_tone_pass_15pct": der_pass,
            "der_tone_pass_12pct": der_strict_pass,
            "base_text_preservation_100pct": base_pres_pass,
            "minimal_pairs_pass": mp_pass,
            "unseen_speakers_verified": unseen_speakers_verified,
            "speaker_overlap_with_train": speaker_overlap,
            "overall_kill_gate_22_pass": overall_pass,
        },
        "der_metrics": der_report,
        "minimal_pairs": mp_report,
        "minimal_pairs_by_category": mp_report["by_category"] if mp_report is not None else None,
        "predictions": [asdict(p) for p in eval_preds],
    }


def format_kill_gate_summary_md(report: dict[str, Any]) -> str:
    """Format a Kill-Gate 2.2 report into a concise Markdown summary table."""
    gates = report.get("gates") or {}
    der = report.get("der_metrics") or {}
    mp = report.get("minimal_pairs")

    lines = [
        "# Stage 3 Wave 2 Step 2.2 — Kill-Gate 2.2 Summary (`google/byt5-small`)",
        "",
        "| Metric | Value | Target | Status |",
        "| --- | ---: | ---: | :---: |",
        (
            f"| Unseen-speaker syllable DER-tone | {der.get('der_tone_pct', 0.0):.2f}% "
            f"({der.get('total_tone_errors', 0)}/{der.get('total_tbus', 0)} TBUs) | <= 15.0% (stretch <= 12.0%) | "
            f"{'PASS' if gates.get('der_tone_pass_15pct') else 'FAIL'} |"
        ),
        (
            f"| Base-text preservation (guarded) | {100.0 * float(der.get('guarded_base_preservation_rate', 0.0)):.2f}% | "
            f"100.00% | {'PASS' if gates.get('base_text_preservation_100pct') else 'FAIL'} |"
        ),
        (
            f"| Base-text preservation (raw model) | {100.0 * float(der.get('raw_base_preservation_rate', 0.0)):.2f}% "
            f"(ɛ/ɔ raw: {100.0 * float(der.get('raw_eps_openo_preservation_rate', 0.0)):.2f}%) | diagnostic | — |"
        ),
    ]
    if mp is not None:
        lines.append(
            f"| Minimal pairs disambiguation (20 pairs / 40 items) | "
            f"{mp.get('pair_disambiguation_accuracy_pct', 0.0):.1f}% pairs "
            f"({mp.get('item_exact_accuracy_pct', 0.0):.1f}% items) | >= {100.0 * float((report.get('thresholds') or {}).get('min_pair_disambiguation_accuracy', 0.7)):.0f}% | "
            f"{'PASS' if gates.get('minimal_pairs_pass') else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"- **Overall Kill-Gate 2.2:** `{'PASS' if gates.get('overall_kill_gate_22_pass') else 'FAIL'}`",
            f"- **Evaluated speakers / utterances:** {der.get('n_speakers', 0)} speakers, {der.get('n_utterances', 0)} utterances (unseen verified: `{gates.get('unseen_speakers_verified')}`)",
            f"- **Binary H/L DER (collapsing `!H->H`):** {100.0 * float(der.get('binary_hl_der', 0.0)):.2f}%",
            f"- **DER-tone (high-conf TBUs, conf>=0.95):** {float(der.get('der_tone_high_conf_pct', 0.0)):.2f}% ({der.get('high_conf_errors', 0)}/{der.get('high_conf_tbus', 0)} TBUs)",
            f"- **Guard intervention rate:** {100.0 * float(der.get('guard_intervention_rate', 0.0)):.2f}%",
        ]
    )
    # !H precision/recall/F1
    ds = der.get("downstep_h") or {}
    lines.append(
        f"- **`!H` precision/recall/F1:** {float(ds.get('precision', 0.0)):.4f} / "
        f"{float(ds.get('recall', 0.0)):.4f} / {float(ds.get('f1', 0.0)):.4f} "
        f"(gold={ds.get('gold_count', 0)}, pred={ds.get('pred_count', 0)})"
    )
    # Minimal pairs by category
    if mp is not None and mp.get("by_category"):
        lines.append("")
        lines.append("### Minimal Pairs by Category")
        lines.append("")
        lines.append("| Category | Items | Item Acc | Pairs | Pairs Disambiguated |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for cat, st in sorted(mp["by_category"].items()):
            lines.append(
                f"| {cat} | {st.get('items', 0)} | "
                f"{100.0 * float(st.get('item_exact_accuracy', 0.0)):.1f}% | "
                f"{st.get('pairs', 0)} | {st.get('pairs_disambiguated', 0)} |"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. PyTorch / ByT5 Fine-Tuning & Inference Engine (Lazy ML Imports)
# ---------------------------------------------------------------------------
@dataclass
class ByT5TrainConfig:
    model_name_or_path: str = DEFAULT_MODEL_NAME
    target_style: str = "unicode"
    task_prefix: str = ""
    min_confidence: float = 0.0
    confidence_weighting: str = "clipped"
    confidence_min_weight: float = 0.25
    confidence_power: float = 1.0
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    force_resplit: bool = False
    batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum_steps: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    epochs: int = 5
    max_steps: int | None = None
    eval_steps: int = 250
    save_steps: int = 500
    logging_steps: int = 25
    keep_last_n: int = 2
    max_source_length: int = 512
    max_target_length: int = 640
    num_beams: int = 1
    precision: str = "auto"  # "auto", "bf16", "fp32" (fp16 intentionally forbidden for ByT5)
    device: str = "auto"
    seed: int = 42
    resume: bool = False
    tiny_model_for_smoke: bool = False
    backup_drive_dir: str | None = None
    backup_interval_minutes: float = 30.0
    cu_ledger: str | None = None
    cu_cap: float = 18.0
    cu_rate: float = 9.6
    session_id: str | None = None
    session_start_ts: float | None = None
    # Per-TBU confidence masking (Audit #4 & #2a)
    tbu_conf_mask_threshold: float = 0.90
    tbu_conf_mask_threshold_downstep: float | None = None
    tbu_conf_weight_mode: str = "mask"  # "mask" or "none"
    # WAXAL upsampling (Audit #5 & #3)
    waxal_upsample: int = 1
    # Lexicon supervision (Audit #5)
    lexicon_path: str | None = None
    lexicon_upsample: int = 1
    # Grammatical-tone mix (Audit #5)
    include_grammatical_tone_mix: bool = False
    # Zero-leakage guard (single JSON path or list of JSON paths)
    exclude_texts_json: str | list[str] | None = None
    eval_30_json: str | None = None


def resolve_device_and_precision(device_arg: str = "auto", precision_arg: str = "auto") -> tuple[Any, Any, bool]:
    """Return `(torch.device, autocast_dtype, use_autocast)` ensuring bf16/fp32 safety for ByT5."""
    import torch

    p = precision_arg.strip().lower()
    if p in ("fp16", "float16"):
        raise ValueError(
            "fp16 is intentionally disallowed for google/byt5-small (known T5/ByT5 activation overflow). "
            "Use 'bf16', 'fp32', or 'auto'."
        )
    if p not in ("auto", "bf16", "fp32"):
        raise ValueError(f"Unsupported precision {precision_arg!r}; expected 'auto', 'bf16', or 'fp32'")

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    cuda_bf16 = device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if p == "auto":
        if cuda_bf16:
            return device, torch.bfloat16, True
        return device, torch.float32, False
    if p == "bf16":
        if cuda_bf16:
            return device, torch.bfloat16, True
        print(
            f"[precision] WARNING: bf16 requested on {device}, but CUDA bf16 is unavailable; "
            "falling back safely to fp32.",
            flush=True,
        )
        return device, torch.float32, False
    return device, torch.float32, False


def _build_tiny_byt5_model_and_tokenizer():
    """Construct an offline tiny ByT5 model + byte tokenizer for fast CPU smoke/unit tests."""
    from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

    tokenizer = ByT5Tokenizer()
    cfg = T5Config(
        vocab_size=len(tokenizer),
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=2,
        relative_attention_num_buckets=16,
        dropout_rate=0.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
        is_encoder_decoder=True,
    )
    model = T5ForConditionalGeneration(cfg)
    return model, tokenizer


def load_byt5_model_and_tokenizer(
    model_name_or_path: str | Path,
    *,
    tiny_offline: bool = False,
):
    """Load `google/byt5-small` or a saved checkpoint (or offline tiny ByT5 for smoke tests)."""
    if tiny_offline:
        return _build_tiny_byt5_model_and_tokenizer()

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, ByT5Tokenizer

    path_str = str(model_name_or_path)
    try:
        tokenizer = AutoTokenizer.from_pretrained(path_str)
    except Exception:
        tokenizer = ByT5Tokenizer()
    model = AutoModelForSeq2SeqLM.from_pretrained(path_str)
    return model, tokenizer


def compute_confidence_weighted_seq2seq_loss(logits, labels, sample_weights):
    """Compute per-example confidence-weighted token cross-entropy loss (ignoring `-100`)."""
    import torch
    import torch.nn.functional as F

    batch_size, seq_len, vocab_size = logits.shape
    token_losses = F.cross_entropy(
        logits.float().reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(batch_size, seq_len)

    mask = (labels != -100).float()
    tok_counts = mask.sum(dim=1).clamp(min=1.0)
    per_example_loss = (token_losses * mask).sum(dim=1) / tok_counts

    weights = sample_weights.to(device=per_example_loss.device, dtype=torch.float32).clamp(min=0.0)
    denom = weights.sum().clamp(min=1e-8)
    return (per_example_loss * weights).sum() / denom


def _set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_latest_complete_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if not p.is_dir() or not p.name.startswith("checkpoint-step-"):
            continue
        meta_path = p / "checkpoint_meta.json"
        state_path = p / "trainer_state.pt"
        if not (meta_path.is_file() and state_path.is_file()):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not meta.get("complete"):
                continue
            step = int(meta.get("global_step", -1))
            if step >= 0:
                candidates.append((step, p))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def _prune_old_checkpoints(output_dir: Path, keep_last_n: int) -> None:
    if keep_last_n <= 0 or not output_dir.is_dir():
        return
    ckpts: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-step-"):
            m = re.search(r"(\d+)$", p.name)
            step = int(m.group(1)) if m else -1
            ckpts.append((step, p))
    ckpts.sort(key=lambda pair: pair[0])
    for _, old_dir in ckpts[:-keep_last_n]:
        shutil.rmtree(old_dir, ignore_errors=True)


def _save_training_checkpoint(
    ckpt_dir: Path,
    *,
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    scheduler: Any,
    global_step: int,
    epoch: int,
    batch_cursor: int,
    best_val_der: float,
    best_step: int,
    cfg: ByT5TrainConfig,
    val_metrics: dict[str, Any] | None = None,
) -> Path:
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))

    state = {
        "global_step": global_step,
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "best_val_der": best_val_der,
        "best_step": best_step,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_config": asdict(cfg),
    }
    tmp_state = ckpt_dir / f"trainer_state.pt.tmp.{os.getpid()}"
    torch.save(state, tmp_state)
    os.replace(tmp_state, ckpt_dir / "trainer_state.pt")

    meta = {
        "global_step": global_step,
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "best_val_der": best_val_der,
        "best_step": best_step,
        "val_der_tone": val_metrics["der_tone"] if val_metrics else None,
        "val_base_preservation_guarded": (
            val_metrics["guarded_base_preservation_rate"] if val_metrics else None
        ),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": True,
    }
    write_json_atomic(ckpt_dir / "checkpoint_meta.json", meta)
    return ckpt_dir


def predict_batch_guarded(
    model: Any,
    tokenizer: Any,
    untoned_texts: Sequence[str],
    *,
    device: Any,
    autocast_dtype: Any,
    use_autocast: bool,
    target_style: str = "unicode",
    task_prefix: str = "",
    batch_size: int = 32,
    max_source_length: int = 512,
    max_target_length: int = 640,
    num_beams: int = 1,
    enforce_phonology: bool = True,
) -> list[ProjectionResult]:
    """Run batched ByT5 inference with the zero-hallucination TBU-projection guard."""
    import torch

    if not untoned_texts:
        return []

    was_training = model.training
    model.eval()
    results: list[ProjectionResult] = []
    with torch.inference_mode():
        for start in range(0, len(untoned_texts), max(1, batch_size)):
            chunk = list(untoned_texts[start : start + max(1, batch_size)])
            inputs_text = [f"{task_prefix}{t}" for t in chunk]
            enc = tokenizer(
                inputs_text,
                padding=True,
                truncation=True,
                max_length=max_source_length,
                return_tensors="pt",
            ).to(device)

            # Cap generation bytes sensibly per batch to avoid runaway decoding on tiny/early checkpoints
            max_src_bytes = int(enc["input_ids"].shape[1])
            dyn_max_new = min(max_target_length, max(32, int(max_src_bytes * 2.2) + 16))
            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=use_autocast,
            ):
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=dyn_max_new,
                    num_beams=max(1, int(num_beams)),
                    do_sample=False,
                )
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for orig_text, raw_pred in zip(chunk, decoded):
                results.append(
                    project_tones_onto_base_text(
                        orig_text,
                        raw_pred,
                        style=target_style,
                        enforce_phonology=enforce_phonology,
                    )
                )

    if was_training:
        model.train()
    return results


def _collate_step21_batch(
    batch_records: Sequence[dict[str, Any]],
    tokenizer: Any,
    cfg: ByT5TrainConfig,
):
    import torch

    target_key = "toned_ascii" if cfg.target_style == "ascii" else "toned_unicode"
    src_texts = [f"{cfg.task_prefix}{r['untoned_text']}" for r in batch_records]
    tgt_texts = [str(r[target_key]) for r in batch_records]
    weights = [
        compute_sample_weight(
            r.get("mean_confidence", 1.0),
            mode=cfg.confidence_weighting,
            min_weight=cfg.confidence_min_weight,
            power=cfg.confidence_power,
        )
        for r in batch_records
    ]

    model_inputs = tokenizer(
        src_texts,
        padding=True,
        truncation=True,
        max_length=cfg.max_source_length,
        return_tensors="pt",
    )
    label_enc = tokenizer(
        text_target=tgt_texts,
        padding=True,
        truncation=True,
        max_length=cfg.max_target_length,
        return_tensors="pt",
    )
    labels = label_enc["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100

    # Per-TBU confidence masking: mask diacritic bytes of low-confidence TBUs
    total_masked = 0
    total_diacritics = 0
    if cfg.tbu_conf_weight_mode == "mask" and (
        cfg.tbu_conf_mask_threshold > 0.0
        or (cfg.tbu_conf_mask_threshold_downstep or 0.0) > 0.0
    ):
        for i, rec in enumerate(batch_records):
            tbu_confs = rec.get("tbu_confidences")
            tbu_tones = rec.get("tbu_tones")
            if tbu_confs is None or tbu_tones is None:
                continue
            labels[i], n_masked, n_diacs = _mask_tbu_diacritic_bytes(
                labels[i],
                str(rec[target_key]),
                tbu_tones,
                tbu_confs,
                tokenizer,
                mask_threshold=cfg.tbu_conf_mask_threshold,
                downstep_mask_threshold=cfg.tbu_conf_mask_threshold_downstep,
                weight_mode=cfg.tbu_conf_weight_mode,
                style=cfg.target_style,
            )
            total_masked += n_masked
            total_diacritics += n_diacs

    return {
        "input_ids": model_inputs["input_ids"],
        "attention_mask": model_inputs["attention_mask"],
        "labels": labels,
        "sample_weights": torch.tensor(weights, dtype=torch.float32),
        "n_diacritics_masked": total_masked,
        "n_diacritics_total": total_diacritics,
    }


def _cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train_byt5_diacritizer(
    records: Sequence[dict[str, Any]],
    output_dir: Path | str,
    cfg: ByT5TrainConfig,
    *,
    minimal_pairs: Sequence[dict[str, Any]] | None = None,
    eval_30_items: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fine-tune `google/byt5-small` (or tiny smoke model) with Yo-ByT5 recipe."""
    import torch

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _set_all_seeds(cfg.seed)

    splits, split_meta = assign_speaker_disjoint_splits(
        records,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
        respect_existing_split=True,
        force_resplit=cfg.force_resplit,
    )
    write_json_atomic(out_dir / "split_manifest.json", split_meta)

    train_recs = list(splits["train"])
    val_recs = splits["val"] or splits["test"]
    test_recs = splits["test"] or splits["val"]
    if not train_recs:
        raise ValueError("Train split is empty after speaker-disjoint partitioning")

    # --- Build unified zero-leakage exclusion sets ---
    # Sentence-level exclusion set for main train split (minimal_pairs + eval_30 + exclude_texts_json)
    eval_sentence_excludes: set[str] = set()
    # Full exclusion set for lexicon & grammatical-tone mix (+ target_words + val/test texts)
    aux_excludes: set[str] = set()

    if minimal_pairs:
        eval_sentence_excludes |= _extract_exclude_texts_from_items(
            minimal_pairs, include_target_words=False
        )
        aux_excludes |= _extract_exclude_texts_from_items(
            minimal_pairs, include_target_words=True
        )
    if eval_30_items:
        e30_set = _extract_exclude_texts_from_items(eval_30_items, include_target_words=False)
        eval_sentence_excludes |= e30_set
        aux_excludes |= e30_set
    else:
        eval_30_path = Path(cfg.eval_30_json) if cfg.eval_30_json else DEFAULT_EVAL_30_JSON
        if eval_30_path.is_file():
            e30_set = _load_exclude_texts(eval_30_path, include_target_words=False)
            eval_sentence_excludes |= e30_set
            aux_excludes |= e30_set

    if cfg.exclude_texts_json:
        eval_sentence_excludes |= _load_exclude_texts(
            cfg.exclude_texts_json, include_target_words=False
        )
        aux_excludes |= _load_exclude_texts(
            cfg.exclude_texts_json, include_target_words=True
        )

    for r in val_recs + test_recs:
        nt = _normalize_exclude_text(str(r.get("untoned_text") or ""))
        if nt:
            aux_excludes.add(nt)

    # Filter leaked eval sentences out of the Step 2.1 train split before upsampling
    n_train_excluded = 0
    if eval_sentence_excludes:
        filtered_train, n_train_excluded = _filter_zero_leakage(
            train_recs, eval_sentence_excludes, include_target_words=False
        )
        if filtered_train:
            train_recs = filtered_train
            if n_train_excluded > 0:
                print(
                    f"[train] Zero-leakage guard: excluded {n_train_excluded} train records "
                    f"matching eval/exclude texts",
                    flush=True,
                )
        else:
            n_train_excluded = 0

    # --- WAXAL upsampling (train split only) ---
    n_waxal_original = 0
    if cfg.waxal_upsample > 1:
        pre_upsample_n = len(train_recs)
        train_recs, n_waxal_original = _upsample_waxal(train_recs, cfg.waxal_upsample)
        print(
            f"[train] WAXAL upsampling: {n_waxal_original} waxal_twi records upsampled {cfg.waxal_upsample}x "
            f"-> train split grew from {pre_upsample_n} to {len(train_recs)}",
            flush=True,
        )

    # --- Lexicon supervision (train-only, zero-leakage) ---
    n_lexicon_added = 0
    n_lexicon_excluded = 0
    if cfg.lexicon_path:
        lexicon_entries = _load_wiktionary_lexicon(cfg.lexicon_path)
        lexicon_records = _build_lexicon_training_examples(lexicon_entries, upsample=cfg.lexicon_upsample)
        lexicon_records, n_lexicon_excluded = _filter_zero_leakage(lexicon_records, aux_excludes)
        train_recs = train_recs + lexicon_records
        n_lexicon_added = len(lexicon_records)
        print(
            f"[train] Lexicon supervision: {n_lexicon_added} lexicon examples added "
            f"({n_lexicon_excluded} excluded by zero-leakage guard) from {cfg.lexicon_path}",
            flush=True,
        )

    # --- Grammatical-tone mix (train-only, zero-leakage) ---
    n_gram_added = 0
    n_gram_excluded = 0
    if cfg.include_grammatical_tone_mix:
        gram_records = _generate_grammatical_tone_examples()
        gram_records, n_gram_excluded = _filter_zero_leakage(gram_records, aux_excludes)
        train_recs = train_recs + gram_records
        n_gram_added = len(gram_records)
        print(
            f"[train] Grammatical-tone mix: {n_gram_added} examples added "
            f"({n_gram_excluded} excluded by zero-leakage guard)",
            flush=True,
        )

    device, autocast_dtype, use_autocast = resolve_device_and_precision(cfg.device, cfg.precision)

    resume_ckpt = _find_latest_complete_checkpoint(out_dir) if cfg.resume else None
    if resume_ckpt is not None:
        print(f"[train] Resuming from checkpoint: {resume_ckpt}", flush=True)
        model, tokenizer = load_byt5_model_and_tokenizer(resume_ckpt, tiny_offline=False)
    else:
        model, tokenizer = load_byt5_model_and_tokenizer(
            cfg.model_name_or_path, tiny_offline=cfg.tiny_model_for_smoke
        )
    model.to(device)

    steps_per_epoch = max(1, math.ceil(len(train_recs) / max(1, cfg.batch_size * cfg.grad_accum_steps)))
    total_steps = int(cfg.max_steps) if cfg.max_steps is not None else int(cfg.epochs * steps_per_epoch)
    total_steps = max(1, total_steps)
    warmup_steps = int(round(cfg.warmup_ratio * total_steps))

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_multiplier(s, warmup_steps, total_steps),
    )

    global_step = 0
    start_epoch = 0
    resume_batch_cursor = 0
    best_val_der = float("inf")
    best_step = 0

    if resume_ckpt is not None:
        state = torch.load(resume_ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        global_step = int(state.get("global_step", 0))
        start_epoch = int(state.get("epoch", 0))
        resume_batch_cursor = int(state.get("batch_cursor", 0))
        best_val_der = float(state.get("best_val_der", float("inf")))
        best_step = int(state.get("best_step", 0))
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"])

    metrics_log_path = out_dir / "train_metrics.jsonl"
    best_dir = out_dir / "best_model"
    last_backup_ts = time.time()
    backup_slot = "a"
    stopped_by_cu_cap = False
    history: list[dict[str, Any]] = []

    def _run_val() -> dict[str, Any]:
        val_preds = predict_batch_guarded(
            model,
            tokenizer,
            [r["untoned_text"] for r in val_recs],
            device=device,
            autocast_dtype=autocast_dtype,
            use_autocast=use_autocast,
            target_style=cfg.target_style,
            task_prefix=cfg.task_prefix,
            batch_size=cfg.eval_batch_size,
            max_source_length=cfg.max_source_length,
            max_target_length=cfg.max_target_length,
            num_beams=cfg.num_beams,
        )
        return compute_syllable_der_tone(val_recs, val_preds)

    def _maybe_backup(latest_ckpt: Path | None, force: bool = False) -> None:
        nonlocal last_backup_ts, backup_slot
        if not cfg.backup_drive_dir:
            return
        elapsed_min = (time.time() - last_backup_ts) / 60.0
        if not force and elapsed_min < cfg.backup_interval_minutes:
            return
        drive_root = Path(cfg.backup_drive_dir)
        drive_root.mkdir(parents=True, exist_ok=True)
        if latest_ckpt is not None and latest_ckpt.is_dir():
            backup_dir_rotating_tar(latest_ckpt, drive_root / "backups", slot=backup_slot)
            backup_slot = "b" if backup_slot == "a" else "a"
        if best_dir.is_dir():
            sync_dir_atomic(best_dir, drive_root / "best_model")
        for fname in ("split_manifest.json", "train_metrics.jsonl", "latest_checkpoint.json"):
            fp = out_dir / fname
            if fp.is_file():
                copy_file_atomic(fp, drive_root / fname)
        last_backup_ts = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0
    running_loss = 0.0
    running_loss_steps = 0
    latest_saved_ckpt: Path | None = resume_ckpt
    total_diacritics_masked = 0
    total_diacritics_seen = 0

    max_epochs = max(cfg.epochs, math.ceil(total_steps / steps_per_epoch) + 1)
    for epoch in range(start_epoch, max_epochs):
        if global_step >= total_steps or stopped_by_cu_cap:
            break
        epoch_indices = list(range(len(train_recs)))
        rng_ep = random.Random(cfg.seed + epoch * 1009)
        rng_ep.shuffle(epoch_indices)

        start_cursor = resume_batch_cursor if epoch == start_epoch else 0
        if start_cursor >= len(epoch_indices):
            continue

        for b_start in range(start_cursor, len(epoch_indices), max(1, cfg.batch_size)):
            if global_step >= total_steps or stopped_by_cu_cap:
                break
            next_cursor = min(len(epoch_indices), b_start + max(1, cfg.batch_size))
            batch_idx = epoch_indices[b_start:next_cursor]
            batch_recs = [train_recs[i] for i in batch_idx]
            batch = _collate_step21_batch(batch_recs, tokenizer, cfg)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            sample_weights = batch["sample_weights"].to(device)
            total_diacritics_masked += batch.get("n_diacritics_masked", 0)
            total_diacritics_seen += batch.get("n_diacritics_total", 0)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=use_autocast,
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = compute_confidence_weighted_seq2seq_loss(
                    outputs.logits, labels, sample_weights
                )
                scaled_loss = loss / float(max(1, cfg.grad_accum_steps))

            scaled_loss.backward()
            running_loss += float(loss.detach().cpu().item())
            running_loss_steps += 1
            accum_counter += 1

            is_last_batch = (b_start + max(1, cfg.batch_size)) >= len(epoch_indices)
            if accum_counter >= cfg.grad_accum_steps or is_last_batch:
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                global_step += 1

                if global_step % max(1, cfg.logging_steps) == 0 or global_step == total_steps:
                    avg_loss = running_loss / max(1, running_loss_steps)
                    lr_now = float(scheduler.get_last_lr()[0])
                    entry = {
                        "event": "train_step",
                        "step": global_step,
                        "epoch": epoch,
                        "loss": round(avg_loss, 6),
                        "lr": lr_now,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    history.append(entry)
                    with metrics_log_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(entry) + "\n")
                    print(
                        f"[step {global_step}/{total_steps}] epoch={epoch} loss={avg_loss:.4f} lr={lr_now:.2e}",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_loss_steps = 0

                val_res: dict[str, Any] | None = None
                if cfg.eval_steps > 0 and (global_step % cfg.eval_steps == 0 or global_step == total_steps):
                    val_res = _run_val()
                    v_entry = {
                        "event": "val_eval",
                        "step": global_step,
                        "epoch": epoch,
                        "val_der_tone": val_res["der_tone"],
                        "val_raw_base_preservation": val_res["raw_base_preservation_rate"],
                        "val_guarded_base_preservation": val_res["guarded_base_preservation_rate"],
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    history.append(v_entry)
                    with metrics_log_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(v_entry) + "\n")
                    print(
                        f"[val step {global_step}] DER-tone={val_res['der_tone_pct']:.2f}% | "
                        f"base_raw={100.0 * val_res['raw_base_preservation_rate']:.1f}% | "
                        f"base_guarded={100.0 * val_res['guarded_base_preservation_rate']:.1f}%",
                        flush=True,
                    )
                    if val_res["der_tone"] <= best_val_der:
                        best_val_der = float(val_res["der_tone"])
                        best_step = global_step
                        best_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(best_dir))
                        tokenizer.save_pretrained(str(best_dir))
                        write_json_atomic(
                            best_dir / "best_meta.json",
                            {
                                "best_step": best_step,
                                "best_val_der_tone": best_val_der,
                                "target_style": cfg.target_style,
                                "task_prefix": cfg.task_prefix,
                                "model_name_or_path": cfg.model_name_or_path,
                                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                            },
                        )

                if cfg.save_steps > 0 and (global_step % cfg.save_steps == 0 or global_step == total_steps):
                    ckpt_dir = out_dir / f"checkpoint-step-{global_step:07d}"
                    latest_saved_ckpt = _save_training_checkpoint(
                        ckpt_dir,
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=epoch + (1 if next_cursor >= len(epoch_indices) else 0),
                        batch_cursor=0 if next_cursor >= len(epoch_indices) else next_cursor,
                        best_val_der=best_val_der,
                        best_step=best_step,
                        cfg=cfg,
                        val_metrics=val_res,
                    )
                    write_json_atomic(
                        out_dir / "latest_checkpoint.json",
                        {"latest_checkpoint": str(latest_saved_ckpt), "global_step": global_step},
                    )
                    _prune_old_checkpoints(out_dir, cfg.keep_last_n)
                    _maybe_backup(latest_saved_ckpt, force=False)

                # Check optional Colab CU cap
                if cfg.cu_ledger is not None or cfg.session_start_ts is not None:
                    used_cu = read_cu_ledger_total(
                        cfg.cu_ledger,
                        session_id=cfg.session_id,
                        session_start_ts=cfg.session_start_ts,
                        cu_rate=cfg.cu_rate,
                    )
                    if used_cu >= cfg.cu_cap:
                        print(
                            f"[CU-CAP] Reached {used_cu:.3f} >= {cfg.cu_cap:.2f} CU at step {global_step}; "
                            "saving clean checkpoint and stopping.",
                            flush=True,
                        )
                        ckpt_dir = out_dir / f"checkpoint-step-{global_step:07d}"
                        latest_saved_ckpt = _save_training_checkpoint(
                            ckpt_dir,
                            model=model,
                            tokenizer=tokenizer,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            global_step=global_step,
                            epoch=epoch + (1 if next_cursor >= len(epoch_indices) else 0),
                            batch_cursor=0 if next_cursor >= len(epoch_indices) else next_cursor,
                            best_val_der=best_val_der,
                            best_step=best_step,
                            cfg=cfg,
                        )
                        _maybe_backup(latest_saved_ckpt, force=True)
                        stopped_by_cu_cap = True
                        break

    # Guarantee best_model exists even if eval_steps > total_steps
    if not best_dir.is_dir():
        val_res = _run_val()
        best_val_der = float(val_res["der_tone"])
        best_step = global_step
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        write_json_atomic(
            best_dir / "best_meta.json",
            {
                "best_step": best_step,
                "best_val_der_tone": best_val_der,
                "target_style": cfg.target_style,
                "task_prefix": cfg.task_prefix,
                "model_name_or_path": cfg.model_name_or_path,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

    # Final Kill-Gate 2.2 evaluation on unseen-speaker test split using best_model
    best_model, best_tok = load_byt5_model_and_tokenizer(best_dir, tiny_offline=False)
    best_model.to(device)
    kill_gate_report = evaluate_kill_gate_22(
        test_recs,
        lambda texts: predict_batch_guarded(
            best_model,
            best_tok,
            texts,
            device=device,
            autocast_dtype=autocast_dtype,
            use_autocast=use_autocast,
            target_style=cfg.target_style,
            task_prefix=cfg.task_prefix,
            batch_size=cfg.eval_batch_size,
            max_source_length=cfg.max_source_length,
            max_target_length=cfg.max_target_length,
            num_beams=cfg.num_beams,
        ),
        minimal_pairs=minimal_pairs,
        train_speakers=split_meta["speakers"].get("train", []),
    )
    write_json_atomic(out_dir / "kill_gate_22_report.json", kill_gate_report)
    _maybe_backup(latest_saved_ckpt, force=True)

    summary = {
        "output_dir": str(out_dir),
        "best_model_dir": str(best_dir),
        "latest_checkpoint": str(latest_saved_ckpt) if latest_saved_ckpt else None,
        "resumed_from": str(resume_ckpt) if resume_ckpt else None,
        "global_step": global_step,
        "best_step": best_step,
        "best_val_der_tone": best_val_der,
        "device": str(device),
        "autocast_dtype": str(autocast_dtype),
        "use_autocast": use_autocast,
        "stopped_by_cu_cap": stopped_by_cu_cap,
        "split_meta": split_meta,
        "tbu_conf_masking": {
            "threshold": cfg.tbu_conf_mask_threshold,
            "threshold_downstep": cfg.tbu_conf_mask_threshold_downstep,
            "weight_mode": cfg.tbu_conf_weight_mode,
            "total_diacritics_masked": total_diacritics_masked,
            "total_diacritics_seen": total_diacritics_seen,
            "fraction_masked": round(total_diacritics_masked / total_diacritics_seen, 6) if total_diacritics_seen > 0 else 0.0,
        },
        "waxal_upsampling": {
            "upsample_factor": cfg.waxal_upsample,
            "n_waxal_original": n_waxal_original,
        },
        "lexicon_supervision": {
            "lexicon_path": cfg.lexicon_path,
            "n_lexicon_added": n_lexicon_added,
            "n_lexicon_excluded": n_lexicon_excluded,
            "lexicon_upsample": cfg.lexicon_upsample,
        },
        "grammatical_tone_mix": {
            "enabled": cfg.include_grammatical_tone_mix,
            "n_gram_added": n_gram_added,
            "n_gram_excluded": n_gram_excluded,
        },
        "zero_leakage": {
            "n_train_excluded": n_train_excluded,
            "n_lexicon_excluded": n_lexicon_excluded,
            "n_gram_excluded": n_gram_excluded,
            "n_eval_sentence_excludes": len(eval_sentence_excludes),
            "n_aux_excludes": len(aux_excludes),
        },
        "kill_gate_22": {
            "gates": kill_gate_report["gates"],
            "der_tone": kill_gate_report["der_metrics"]["der_tone"],
            "der_tone_pct": kill_gate_report["der_metrics"]["der_tone_pct"],
            "der_tone_high_conf": kill_gate_report["der_metrics"].get("der_tone_high_conf"),
            "der_tone_high_conf_pct": kill_gate_report["der_metrics"].get("der_tone_high_conf_pct"),
            "downstep_h": kill_gate_report["der_metrics"].get("downstep_h"),
            "raw_base_preservation_rate": kill_gate_report["der_metrics"]["raw_base_preservation_rate"],
            "guarded_base_preservation_rate": kill_gate_report["der_metrics"][
                "guarded_base_preservation_rate"
            ],
            "minimal_pairs_pair_accuracy": (
                kill_gate_report["minimal_pairs"]["pair_disambiguation_accuracy"]
                if kill_gate_report["minimal_pairs"]
                else None
            ),
        },
    }
    write_json_atomic(out_dir / "train_summary.json", summary)
    if cfg.backup_drive_dir:
        for fname in ("train_summary.json", "kill_gate_22_report.json"):
            copy_file_atomic(out_dir / fname, Path(cfg.backup_drive_dir) / fname)
    return summary


# ---------------------------------------------------------------------------
# 5. Batch JSONL Inference for Wave 2 Step 2.3
# ---------------------------------------------------------------------------
def run_batch_jsonl_inference(
    input_jsonl: Path | str,
    output_jsonl: Path | str,
    predict_fn: Callable[[Sequence[str]], Sequence[ProjectionResult]],
    *,
    text_field: str | None = None,
    target_style: str = "unicode",
    batch_size: int = 32,
    resume: bool = False,
    model_label: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """Diacritize a JSONL corpus in batches for Wave 2 Step 2.3 with 100% base-text guard."""
    in_path = Path(input_jsonl)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if resume and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                existing_rows.append(obj)
                if "id" in obj:
                    done_ids.add(str(obj["id"]))

    pending: list[tuple[dict[str, Any], str]] = []
    total_input = 0
    with in_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            total_input += 1
            obj = json.loads(line)
            rec_id = str(obj.get("id") or f"row_{idx:06d}")
            if resume and rec_id in done_ids:
                continue
            txt = None
            if text_field:
                txt = obj.get(text_field)
            else:
                for cand in ("untoned_text", "text", "twi_text", "transcription"):
                    if obj.get(cand) is not None:
                        txt = obj[cand]
                        break
            if txt is None:
                raise ValueError(f"Row {rec_id!r} has no text field (tried {text_field or 'untoned_text/text/twi_text/transcription'})")
            untoned = strip_surface_tones(str(txt), style="auto")
            pending.append((obj, untoned))

    new_rows: list[dict[str, Any]] = []
    raw_preserved = 0
    guarded_preserved = 0
    guard_modified = 0

    for start in range(0, len(pending), max(1, batch_size)):
        chunk = pending[start : start + max(1, batch_size)]
        chunk_texts = [u for _, u in chunk]
        preds = list(predict_fn(chunk_texts))
        if len(preds) != len(chunk):
            raise RuntimeError(f"predict_fn returned {len(preds)} results for batch of {len(chunk)}")
        for (orig, untoned), pred in zip(chunk, preds):
            if pred.raw_base_preserved:
                raw_preserved += 1
            if pred.guarded_base_preserved:
                guarded_preserved += 1
            if pred.guard_modified:
                guard_modified += 1
            enriched = dict(orig)
            primary_toned = pred.guarded_ascii if target_style == "ascii" else pred.guarded_unicode
            enriched.update(
                {
                    "untoned_text": pred.untoned_text,
                    "toned_text": primary_toned,
                    "toned_unicode": pred.guarded_unicode,
                    "toned_ascii": pred.guarded_ascii,
                    "tbu_tones": pred.tbu_tones,
                    "tone_sequence": pred.tbu_tones,
                    "tone_style": target_style,
                    "raw_pred": pred.raw_pred,
                    "base_text_preserved_raw": pred.raw_base_preserved,
                    "base_text_preserved_guarded": pred.guarded_base_preserved,
                    "guard_modified": pred.guard_modified,
                    "diacritizer_model": model_label,
                }
            )
            new_rows.append(enriched)

    all_rows = existing_rows + new_rows
    write_jsonl_atomic(out_path, all_rows)

    n_new = len(new_rows)
    return {
        "input_jsonl": str(in_path),
        "output_jsonl": str(out_path),
        "total_input_rows": total_input,
        "resumed_existing_rows": len(existing_rows),
        "newly_diacritized_rows": n_new,
        "total_output_rows": len(all_rows),
        "raw_base_preservation_rate": round(raw_preserved / n_new, 6) if n_new else 1.0,
        "guarded_base_preservation_rate": round(guarded_preserved / n_new, 6) if n_new else 1.0,
        "guard_intervention_rate": round(guard_modified / n_new, 6) if n_new else 0.0,
    }


# ---------------------------------------------------------------------------
# 6. Synthetic Dataset Generator & Offline CPU `--smoke-test`
# ---------------------------------------------------------------------------
def build_synthetic_step21_dataset(n_speakers: int = 6) -> list[dict[str, Any]]:
    """Create a realistic speaker-disjoint synthetic Asante Twi Step 2.1 dataset."""
    templates: list[tuple[str, list[str], str]] = [
        ("Saa aduane yi yɛ papa paa.", ["H", "L", "L", "L", "L", "H", "H", "H", "H", "H", "H", "L"], "waxal_twi"),
        ("Me papa kɔɔ afuom anɔpa yi.", ["L", "L", "L", "L", "L", "L", "H", "L", "L", "L", "L", "H", "H"], "waxal_twi"),
        ("Kofi dan no si bepɔ no so.", ["H", "H", "!H", "H", "H", "H", "L", "H", "H", "H"], "bible_tts"),
        ("Mmofra no resua adeɛ wɔ fie.", ["L", "H", "L", "H", "L", "L", "H", "L", "H", "L", "H", "L", "H"], "waxal_twi"),
        ("Ama tɔ borɔdeɛ wɔ dwa so.", ["L", "H", "H", "L", "H", "L", "H", "H", "H", "H"], "new_twi_tts"),
        ("Nnipa nyinaa pɛ asomdwoeɛ.", ["L", "H", "L", "H", "L", "L", "H", "L", "H", "L", "H", "L", "H"], "bible_tts"),
    ]
    records: list[dict[str, Any]] = []
    idx = 0
    for spk_i in range(n_speakers):
        spk_id = f"spk_{spk_i:02d}"
        for utt_i, (text, tones, src) in enumerate(templates):
            tbu_n = len(find_akan_tbu_positions(text))
            aligned_tones = tones[:tbu_n]
            if len(aligned_tones) < tbu_n:
                aligned_tones = aligned_tones + ["L"] * (tbu_n - len(aligned_tones))
            aligned_tones, _ = enforce_akan_tone_phonology(aligned_tones)
            conf = round(0.60 + 0.06 * ((spk_i + utt_i) % 7), 3)
            records.append(
                {
                    "id": f"syn_{idx:04d}",
                    "speaker_id": spk_id,
                    "source": src,
                    "untoned_text": text,
                    "toned_unicode": apply_surface_tones(text, aligned_tones, style="unicode", strict=True),
                    "toned_ascii": apply_surface_tones(text, aligned_tones, style="ascii", strict=True),
                    "tbu_tones": aligned_tones,
                    "mean_confidence": conf,
                    "split": "",
                }
            )
            idx += 1
    return records


def run_smoke_test(out_dir: Path | str | None = None) -> dict[str, Any]:
    """Run an offline tiny synthetic CPU end-to-end smoke test (train -> resume -> eval -> infer)."""
    import tempfile

    cleanup_tmp = out_dir is None
    work_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="byt5_smoke_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        synth_records = build_synthetic_step21_dataset(n_speakers=6)
        data_jsonl = work_dir / "step21_synth.jsonl"
        write_jsonl_atomic(data_jsonl, synth_records)

        # Mini synthetic minimal pairs (matching minimal_pairs_40.json schema)
        mini_pairs = [
            {
                "id": "mp_01",
                "pair_group": "lex_01_papa_good_father",
                "category": "lexical_minimal_pair",
                "twi_text": "Saa aduane yi yɛ papa paa.",
                "target_word": "papa",
                "expected_tone_pattern": "H.H",
                "contrast_partner_id": "mp_02",
            },
            {
                "id": "mp_02",
                "pair_group": "lex_01_papa_good_father",
                "category": "lexical_minimal_pair",
                "twi_text": "Me papa kɔɔ afuom anɔpa yi.",
                "target_word": "papa",
                "expected_tone_pattern": "L.L",
                "contrast_partner_id": "mp_01",
            },
        ]

        loaded, load_stats = load_step21_jsonl(data_jsonl, min_confidence=0.55)
        run_dir = work_dir / "run"

        # Phase 1: Train 2 steps & save checkpoint
        cfg1 = ByT5TrainConfig(
            model_name_or_path="tiny-offline-byt5",
            tiny_model_for_smoke=True,
            device="cpu",
            precision="fp32",
            batch_size=4,
            eval_batch_size=8,
            grad_accum_steps=1,
            learning_rate=5e-3,
            max_steps=2,
            eval_steps=2,
            save_steps=2,
            logging_steps=1,
            val_ratio=0.17,
            test_ratio=0.17,
            max_source_length=128,
            max_target_length=160,
            seed=42,
            resume=False,
        )
        sum1 = train_byt5_diacritizer(loaded, run_dir, cfg1, minimal_pairs=mini_pairs)

        # Phase 2: Resume from step 2 -> step 4
        cfg2 = ByT5TrainConfig(
            **{
                **asdict(cfg1),
                "max_steps": 4,
                "eval_steps": 2,
                "save_steps": 2,
                "resume": True,
            }
        )
        sum2 = train_byt5_diacritizer(loaded, run_dir, cfg2, minimal_pairs=mini_pairs)

        # Phase 3: Batch JSONL inference on Step 2.3 input manifest
        infer_in = work_dir / "step23_in.jsonl"
        infer_out = work_dir / "step23_out.jsonl"
        write_jsonl_atomic(
            infer_in,
            [
                {"id": "t1", "text": "Saa aduane yi yɛ papa paa."},
                {"id": "t2", "text": "Kofi dan no si bepɔ no so."},
            ],
        )
        device, autocast_dtype, use_autocast = resolve_device_and_precision("cpu", "fp32")
        best_model, best_tok = load_byt5_model_and_tokenizer(sum2["best_model_dir"], tiny_offline=False)
        best_model.to(device)
        infer_stats = run_batch_jsonl_inference(
            infer_in,
            infer_out,
            lambda texts: predict_batch_guarded(
                best_model,
                best_tok,
                texts,
                device=device,
                autocast_dtype=autocast_dtype,
                use_autocast=use_autocast,
                batch_size=4,
                max_source_length=128,
                max_target_length=160,
            ),
            batch_size=4,
            model_label="tiny-offline-byt5-smoke",
        )

        result = {
            "ok": True,
            "load_stats": load_stats,
            "phase1_step": sum1["global_step"],
            "phase2_step": sum2["global_step"],
            "resumed_from": sum2["resumed_from"],
            "speaker_disjoint": sum2["split_meta"]["is_speaker_disjoint"],
            "guarded_base_preservation_rate": sum2["kill_gate_22"]["guarded_base_preservation_rate"],
            "infer_stats": infer_stats,
        }
        assert result["phase1_step"] == 2
        assert result["phase2_step"] == 4
        assert result["resumed_from"] is not None
        assert result["speaker_disjoint"] is True
        assert result["guarded_base_preservation_rate"] == 1.0
        assert infer_stats["guarded_base_preservation_rate"] == 1.0
        return result
    finally:
        if cleanup_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (`train`, `eval`, `infer`, `--smoke-test`)
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 3 Wave 2 Step 2.2: Contextual Twi Surface-Tone Diacritizer (google/byt5-small)."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny offline synthetic CPU end-to-end smoke test (train -> resume -> eval -> infer).",
    )
    parser.add_argument(
        "--smoke-out-dir",
        type=Path,
        default=None,
        help="Optional output directory to preserve --smoke-test artifacts.",
    )

    sub = parser.add_subparsers(dest="cmd")

    # smoke-test subcommand alias
    p_smoke = sub.add_parser("smoke-test", help="Run tiny offline synthetic CPU end-to-end smoke test.")
    p_smoke.add_argument("--out-dir", type=Path, default=None)

    # train subcommand
    p_train = sub.add_parser("train", help="Fine-tune google/byt5-small on Step 2.1 JSONL.")
    p_train.add_argument("--input-jsonl", type=Path, nargs="+", required=True)
    p_train.add_argument("--output-dir", type=Path, required=True)
    p_train.add_argument("--model-name-or-path", default=DEFAULT_MODEL_NAME)
    p_train.add_argument("--target-style", choices=("unicode", "ascii"), default="unicode")
    p_train.add_argument("--task-prefix", default="")
    p_train.add_argument("--min-confidence", type=float, default=0.0)
    p_train.add_argument(
        "--confidence-weighting",
        choices=("none", "linear", "clipped", "power"),
        default="clipped",
    )
    p_train.add_argument("--confidence-min-weight", type=float, default=0.25)
    p_train.add_argument("--confidence-power", type=float, default=1.0)
    p_train.add_argument("--val-ratio", type=float, default=0.10)
    p_train.add_argument("--test-ratio", type=float, default=0.10)
    p_train.add_argument("--resplit", action="store_true", help="Ignore existing split column and re-split speaker-disjointly.")
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--eval-batch-size", type=int, default=32)
    p_train.add_argument("--grad-accum", type=int, default=2)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--weight-decay", type=float, default=0.01)
    p_train.add_argument("--warmup-ratio", type=float, default=0.06)
    p_train.add_argument("--max-grad-norm", type=float, default=1.0)
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--eval-steps", type=int, default=250)
    p_train.add_argument("--save-steps", type=int, default=500)
    p_train.add_argument("--logging-steps", type=int, default=25)
    p_train.add_argument("--keep-last-n", type=int, default=2)
    p_train.add_argument("--max-source-length", type=int, default=512)
    p_train.add_argument("--max-target-length", type=int, default=640)
    p_train.add_argument("--num-beams", type=int, default=1)
    p_train.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--backup-drive-dir", default=None)
    p_train.add_argument("--backup-interval-minutes", type=float, default=30.0)
    p_train.add_argument("--cu-ledger", default=None)
    p_train.add_argument("--cu-cap", type=float, default=18.0)
    p_train.add_argument("--cu-rate", type=float, default=9.6)
    p_train.add_argument("--session-id", default=None)
    p_train.add_argument("--session-start-ts", type=float, default=None)
    p_train.add_argument("--minimal-pairs-json", type=Path, default=DEFAULT_MINIMAL_PAIRS_JSON)
    # Per-TBU confidence masking (Audit #4 & #2a)
    p_train.add_argument(
        "--tbu-conf-mask-threshold",
        type=float,
        default=0.90,
        help="Mask tone-diacritic bytes of TBUs with confidence below this threshold (0.0 disables).",
    )
    p_train.add_argument(
        "--tbu-conf-mask-threshold-downstep",
        type=float,
        default=None,
        help="Optional separate confidence mask threshold for !H (downstep) TBUs; defaults to --tbu-conf-mask-threshold when omitted.",
    )
    p_train.add_argument(
        "--tbu-conf-weight-mode",
        choices=("mask", "none"),
        default="mask",
        help="Per-TBU confidence masking mode: 'mask' sets -100 on diacritic bytes of low-conf TBUs.",
    )
    # WAXAL upsampling (Audit #5 & #3)
    p_train.add_argument(
        "--waxal-upsample",
        type=int,
        default=1,
        help="Upsample waxal_twi records in train split by this factor (train-only, never val/test).",
    )
    # Lexicon supervision (Audit #5)
    p_train.add_argument(
        "--lexicon-path",
        default=None,
        help="Path to Wiktionary Akan tones JSON for train-only lexicon supervision.",
    )
    p_train.add_argument(
        "--lexicon-upsample",
        type=int,
        default=1,
        help="Upsample factor for lexicon training examples.",
    )
    # Grammatical-tone mix (Audit #5)
    p_train.add_argument(
        "--include-grammatical-tone-mix",
        action="store_true",
        default=False,
        help="Generate train-only grammatical-tone templates (negation, aspect, downstep).",
    )
    # Zero-leakage guard
    p_train.add_argument(
        "--exclude-texts-json",
        action="append",
        default=None,
        help="JSON file(s) of texts to exclude from training (may be passed multiple times).",
    )
    p_train.add_argument(
        "--eval-30-json",
        type=Path,
        default=DEFAULT_EVAL_30_JSON,
        help="Path to eval_sentences_30.json for automatic zero-leakage exclusion.",
    )

    # eval subcommand
    p_eval = sub.add_parser("eval", help="Run Kill-Gate 2.2 evaluation on a trained checkpoint.")
    p_eval.add_argument("--model-dir", type=Path, required=True)
    p_eval.add_argument("--eval-jsonl", type=Path, nargs="+", required=True)
    p_eval.add_argument("--split", default="test", help="Split to evaluate ('test', 'val', or 'all').")
    p_eval.add_argument("--split-manifest", type=Path, default=None, help="Optional split_manifest.json to check speaker disjointness.")
    p_eval.add_argument("--minimal-pairs-json", type=Path, default=DEFAULT_MINIMAL_PAIRS_JSON)
    p_eval.add_argument("--output-json", type=Path, required=True)
    p_eval.add_argument("--predictions-jsonl", type=Path, default=None)
    p_eval.add_argument("--target-style", choices=("unicode", "ascii"), default="unicode")
    p_eval.add_argument("--task-prefix", default="")
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--max-source-length", type=int, default=512)
    p_eval.add_argument("--max-target-length", type=int, default=640)
    p_eval.add_argument("--num-beams", type=int, default=1)
    p_eval.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--max-der-tone", type=float, default=0.15)
    p_eval.add_argument("--strict-der-tone", type=float, default=0.12)
    p_eval.add_argument("--min-pair-accuracy", type=float, default=0.70)

    # infer subcommand
    p_infer = sub.add_parser("infer", help="Batch JSONL diacritization for Wave 2 Step 2.3.")
    p_infer.add_argument("--model-dir", type=Path, required=True)
    p_infer.add_argument("--input-jsonl", type=Path, required=True)
    p_infer.add_argument("--output-jsonl", type=Path, required=True)
    p_infer.add_argument("--text-field", default=None)
    p_infer.add_argument("--target-style", choices=("unicode", "ascii"), default="unicode")
    p_infer.add_argument("--task-prefix", default="")
    p_infer.add_argument("--batch-size", type=int, default=32)
    p_infer.add_argument("--max-source-length", type=int, default=512)
    p_infer.add_argument("--max-target-length", type=int, default=640)
    p_infer.add_argument("--num-beams", type=int, default=1)
    p_infer.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    p_infer.add_argument("--device", default="auto")
    p_infer.add_argument("--resume", action="store_true")

    return parser


def _load_optional_minimal_pairs(path: Path | None) -> list[dict[str, Any]] | None:
    if path is None or not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, list) else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.smoke_test or args.cmd == "smoke-test":
        out_dir = getattr(args, "out_dir", None) or args.smoke_out_dir
        res = run_smoke_test(out_dir=out_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "train":
        records, load_stats = load_step21_jsonl(args.input_jsonl, min_confidence=args.min_confidence)
        print(f"[load] {json.dumps(load_stats)}", flush=True)
        cfg = ByT5TrainConfig(
            model_name_or_path=args.model_name_or_path,
            target_style=args.target_style,
            task_prefix=args.task_prefix,
            min_confidence=args.min_confidence,
            confidence_weighting=args.confidence_weighting,
            confidence_min_weight=args.confidence_min_weight,
            confidence_power=args.confidence_power,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            force_resplit=args.resplit,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            grad_accum_steps=args.grad_accum,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            epochs=args.epochs,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            keep_last_n=args.keep_last_n,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            num_beams=args.num_beams,
            precision=args.precision,
            device=args.device,
            seed=args.seed,
            resume=args.resume,
            backup_drive_dir=args.backup_drive_dir,
            backup_interval_minutes=args.backup_interval_minutes,
            cu_ledger=args.cu_ledger,
            cu_cap=args.cu_cap,
            cu_rate=args.cu_rate,
            session_id=args.session_id,
            session_start_ts=args.session_start_ts,
            tbu_conf_mask_threshold=args.tbu_conf_mask_threshold,
            tbu_conf_mask_threshold_downstep=args.tbu_conf_mask_threshold_downstep,
            tbu_conf_weight_mode=args.tbu_conf_weight_mode,
            waxal_upsample=args.waxal_upsample,
            lexicon_path=args.lexicon_path,
            lexicon_upsample=args.lexicon_upsample,
            include_grammatical_tone_mix=args.include_grammatical_tone_mix,
            exclude_texts_json=args.exclude_texts_json,
            eval_30_json=str(args.eval_30_json) if args.eval_30_json else None,
        )
        mp = _load_optional_minimal_pairs(args.minimal_pairs_json)
        eval30 = _load_optional_minimal_pairs(args.eval_30_json)
        summary = train_byt5_diacritizer(
            records, args.output_dir, cfg, minimal_pairs=mp, eval_30_items=eval30
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "eval":
        records, _ = load_step21_jsonl(args.eval_jsonl, min_confidence=0.0)
        if args.split.lower() != "all":
            target_split = _normalize_split_name(args.split)
            eval_recs = [r for r in records if _normalize_split_name(r.get("split")) == target_split]
            if not eval_recs:
                raise ValueError(f"No records matched split={args.split!r} in {args.eval_jsonl}")
        else:
            eval_recs = records

        train_speakers: list[str] | None = None
        if args.split_manifest and args.split_manifest.is_file():
            sm = json.loads(args.split_manifest.read_text(encoding="utf-8"))
            train_speakers = list((sm.get("speakers") or {}).get("train") or [])

        device, autocast_dtype, use_autocast = resolve_device_and_precision(args.device, args.precision)
        model, tokenizer = load_byt5_model_and_tokenizer(args.model_dir, tiny_offline=False)
        model.to(device)
        mp = _load_optional_minimal_pairs(args.minimal_pairs_json)
        report = evaluate_kill_gate_22(
            eval_recs,
            lambda texts: predict_batch_guarded(
                model,
                tokenizer,
                texts,
                device=device,
                autocast_dtype=autocast_dtype,
                use_autocast=use_autocast,
                target_style=args.target_style,
                task_prefix=args.task_prefix,
                batch_size=args.batch_size,
                max_source_length=args.max_source_length,
                max_target_length=args.max_target_length,
                num_beams=args.num_beams,
            ),
            minimal_pairs=mp,
            train_speakers=train_speakers,
            max_der_tone=args.max_der_tone,
            strict_der_tone=args.strict_der_tone,
            min_pair_accuracy=args.min_pair_accuracy,
        )
        write_json_atomic(args.output_json, report)
        if args.predictions_jsonl:
            write_jsonl_atomic(args.predictions_jsonl, report["predictions"])
        print(
            json.dumps(
                {
                    "output_json": str(args.output_json),
                    "gates": report["gates"],
                    "der_tone_pct": report["der_metrics"]["der_tone_pct"],
                    "der_tone_high_conf_pct": report["der_metrics"].get("der_tone_high_conf_pct"),
                    "downstep_h": report["der_metrics"].get("downstep_h"),
                    "raw_base_preservation_rate": report["der_metrics"]["raw_base_preservation_rate"],
                    "guarded_base_preservation_rate": report["der_metrics"][
                        "guarded_base_preservation_rate"
                    ],
                    "minimal_pairs_pair_accuracy_pct": (
                        report["minimal_pairs"]["pair_disambiguation_accuracy_pct"]
                        if report["minimal_pairs"]
                        else None
                    ),
                    "minimal_pairs_by_category": report.get("minimal_pairs_by_category"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "infer":
        device, autocast_dtype, use_autocast = resolve_device_and_precision(args.device, args.precision)
        model, tokenizer = load_byt5_model_and_tokenizer(args.model_dir, tiny_offline=False)
        model.to(device)
        stats = run_batch_jsonl_inference(
            args.input_jsonl,
            args.output_jsonl,
            lambda texts: predict_batch_guarded(
                model,
                tokenizer,
                texts,
                device=device,
                autocast_dtype=autocast_dtype,
                use_autocast=use_autocast,
                target_style=args.target_style,
                task_prefix=args.task_prefix,
                batch_size=args.batch_size,
                max_source_length=args.max_source_length,
                max_target_length=args.max_target_length,
                num_beams=args.num_beams,
            ),
            text_field=args.text_field,
            target_style=args.target_style,
            batch_size=args.batch_size,
            resume=args.resume,
            model_label=str(args.model_dir),
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
