#!/usr/bin/env python3
"""Stage 3 Wave 3 Step 3.2a — Contrastive VRPO Pair Rollout, Mining, Packing, Verification & Summary.

Forensic target (Stage 3.1b):
  `raft_s200` (SHA-256 `a8d507944d30aa53947eae5ecd7c62bdf884a8ec2640b5f767db72c2e8fd1a60`)
  cleared `asante_24 = 0.7284` (PASS) & `CF-40 = 87.5%` (0 drops), but positive-only SFT left
  `pitch_glitch_rate = 0.00536` (`14/30` pass) & `octave_jump_total = 32` across `16/30` clips
  (`raft_soup` cut octave jumps to `15`, `HNR = 15.58 dB`).

Stage 3.2a generates `N=400` clean Asante prompts × `K=6` rollouts (`2,400` clips, `8` chunks of
`50`, `save_tokens=True` for ALL rollouts) from `raft_s200` and mines matched same-prompt
`(winner, loser)` pairs with raw `(8, T)` `int16` Higgs `.npy` tokens for BOTH winner & loser
(zero codec round-trip).

Six public workflows & matching CLI subcommands:
  1. `build-pair-prompt-pool` (`build_pair_prompt_pool`):
     Reuses `wave3_raft_dataset.build_raft_prompt_pool` with `n_prompts=400`, `seed=20261232`,
     `waxal_ratio=0.75`, 4-layer anti-leakage (Eval-30, CF-40, WAXAL val, plus optional
     `--exclude-prompts-jsonl`), pure 2-class Unicode (zero downstep `↓`/`ꜜ`).
  2. `build-pair-rollout-manifest` (`build_pair_rollout_manifest`):
     Reuses `wave3_raft_dataset.build_raft_rollout_manifest` (`k_rollouts=6`, `chunk_size=50`,
     `base_seed=32000`, `save_tokens=True`, `denoise=False`), writing `rollout_manifest.json`
     + per-chunk `chunk_XXX_manifest.json`.
  3. `mine-contrastive-pairs` (`mine_contrastive_pairs`):
     Mines matched same-`(prompt_id, ref_id, toned_text)` `(winner, loser)` pairs across
     Tier 0 (`human_ear_ab`, 2.00) -> Tier 1 (`octave_jump`, 1.35) -> Tier 2 (`pitch_glitch`, 1.25)
     -> Tier 3 (`prosody_tier4`, 1.00) -> Tier 4 (`tone_cer`, 1.00), enforcing strict raw-token
     hygiene on BOTH winner and loser; emits `mined_pairs.jsonl`, `pair_mining_summary.json`,
     and `paired_token_files.json`.
  4. `pack-vrpo-pairs` (`pack_vrpo_pairs`):
     Packs merged mined pairs (with optional `--tokens-dir` path remapping) into balanced
     deterministic `.tar` shards (`vrpo_pairs_0000.tar`..) containing 3 members per pair
     (`{pair_id}.json`, `{pair_id}.w.npy`, `{pair_id}.l.npy`), plus `pairs_manifest.jsonl`,
     `vrpo_pairs.lst`, and `vrpo_pack_summary.json` (with per-shard SHA-256).
  5. `verify-vrpo-pairs` (`verify_vrpo_pairs`):
     Independently audits shard SHA-256s, all 3 members per pair, `(8, T)` `int16` in `[0, 1023]`,
     `w != l`, length-ratio guard, pure 2-class Unicode (zero downstep), and 4-layer anti-leakage
     against Eval-30 / CF-40 / WAXAL val; exits non-zero on violation.
  6. `summarize-step32` (`summarize_step32_results`, `format_step32_summary_md`):
     Reuses `wave3_score_batch.evaluate_step31_promotion_gates` and `_extract_step31_arm_metrics`
     (computing `fante_6` and per-clip Tier-4 breakdowns from per-clip CSVs if omitted from
     `slices`), compares baselines (`arm_d_s300`, `step30_ref_free_bo8`, `raft_s200`, `raft_soup`)
     vs Stage 3.2 arms (`vrpo_s100`, `vrpo_s200`, `vrpo_s300`, `vrpo_soup_raft`, `vrpo_soup_armd`),
     and writes `step32_summary.json` + `step32_summary.md`.

All heavy ML imports are absent/lazy (pure stdlib + numpy + soundfile at top level).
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
import re
import sys
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf  # noqa: F401 (explicitly permitted lightweight audio dep)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_tone_extractor as EX  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402
import wave3_bo8_worker as W3W  # noqa: E402
import wave3_raft_dataset as W3R  # noqa: E402


# ---------------------------------------------------------------------------
# Constants: Stage 3.2a Forensic Target, Hygiene Defaults, Tiers & Baselines
# ---------------------------------------------------------------------------
RAFT_S200_SHA256: str = "a8d507944d30aa53947eae5ecd7c62bdf884a8ec2640b5f767db72c2e8fd1a60"

DEFAULT_PAIR_N_PROMPTS: int = 400
DEFAULT_PAIR_PROMPT_SEED: int = 20261232
DEFAULT_PAIR_WAXAL_RATIO: float = 0.75
DEFAULT_PAIR_PROMPT_PREFIX: str = "vrpo_p"

DEFAULT_PAIR_K_ROLLOUTS: int = 6
DEFAULT_PAIR_CHUNK_SIZE: int = 50
DEFAULT_PAIR_BASE_SEED: int = 32000
DEFAULT_PAIR_PHASE: str = "stage32_vrpo_rollout"

# Calibrated Stage 3.2a hygiene defaults (Stage 3.1b empirical calibration)
DEFAULT_MAX_TRIM_REMOVED_S: float = 6.0
DEFAULT_MIN_TRIM_KEPT_RATIO: float = 0.55
DEFAULT_MAX_RAW_TAIL_DROP_DB: float = 25.0
DEFAULT_MAX_DUR_DIFF_S: float = 0.16
DEFAULT_MAX_LENGTH_RATIO_DIFF: float = 0.35
DEFAULT_MIN_TOKEN_FRAMES: int = 12
DEFAULT_MAX_TOKEN_FRAMES: int = 2000

# Winner gate defaults
DEFAULT_WINNER_MAX_OCTAVE_JUMPS: int = 0
DEFAULT_WINNER_MAX_PITCH_GLITCH: float = 0.0035
DEFAULT_WINNER_MIN_HNR_DB: float = 14.5
DEFAULT_WINNER_MAX_CER: float = 12.0
DEFAULT_WINNER_MAX_TAIL_CHAR_CER_18: float = 45.0
DEFAULT_WINNER_MAX_BIGRAM_REPEAT_EXCESS: int = 1

# Loser tier thresholds & weights
TIER1_MIN_OCTAVE_JUMPS: int = 1
TIER2_MIN_PITCH_GLITCH: float = 0.0045
TIER2_MIN_DELTA_GLITCH: float = 0.0015
TIER3_MIN_DELTA_TIER4: int = 1
TIER3_MIN_DELTA_HNR_DB: float = 1.0
TIER4_MIN_DELTA_CER: float = 3.0
TIER4_MIN_DELTA_CMD_TONE: float = 0.08
TIER4_MIN_DELTA_RANK: float = 0.15

PAIR_CATEGORY_WEIGHTS: dict[str, float] = {
    "human_ear_ab": 2.00,
    "octave_jump": 1.35,
    "pitch_glitch": 1.25,
    "prosody_tier4": 1.00,
    "tone_cer": 1.00,
}

PAIR_CATEGORY_TIERS: dict[str, int] = {
    "human_ear_ab": 0,
    "octave_jump": 1,
    "pitch_glitch": 2,
    "prosody_tier4": 3,
    "tone_cer": 4,
}

DEFAULT_MAX_PAIRS_PER_PROMPT: int = 1
MAX_ALLOWED_PAIRS_PER_PROMPT: int = 2
DEFAULT_NUM_PACK_SHARDS: int = 4

VRPO_PAIR_LANGUAGE_CODE: str = "tw"
VRPO_PAIR_REQUIRED_JSON_KEYS: tuple[str, ...] = (
    "pair_id",
    "prompt_id",
    "text",
    "untoned_text",
    "language",
    "ref_id",
    "pair_category",
    "pair_weight",
    "w_frames",
    "l_frames",
    "w_metrics",
    "l_metrics",
    "margins",
    "winner_cand_id",
    "loser_cand_id",
)

# Audited Eval-30 slice K sets (mirrors stage3_eval_v2.py without top-level librosa/parselmouth)
FANTE_6_KS: frozenset[int] = frozenset({11, 27, 96, 137, 138, 159})
CLEAN_EAR_6_KS: frozenset[int] = frozenset({100, 102, 106, 172, 182, 189})
TIER4_PER_CLIP_PASS_COLS: tuple[str, ...] = (
    "pass_artic_rate",
    "pass_rf_range_st",
    "pass_rf_resid_sd",
    "pass_hnr_db",
    "pass_pitch_glitch_rate",
    "pass_spectral_slope",
)

# Locked Stage 3.1b baselines (from results/step31_verifier_raft/step31_summary.json)
RAFT_S200_BASELINE: dict[str, Any] = {
    "label": "Stage 3.1b RAFT s200 (Step 3.2 init)",
    "tone_bacc_2class": 0.7144,
    "asante_24_tone_bacc_2class": 0.7284,
    "fante_6_tone_bacc_2class": 0.6584,
    "clean_ear_6_tone_bacc_2class": 0.7962,
    "unit_r": 0.4507,
    "cer_pct": 9.06,
    "wer_pct": 31.93,
    "tier4_on_means_pass": 5,
    "tier4_clip_all_pass_rate": 0.2333,
    "pitch_glitch_rate": 0.005362,
    "hnr_db": 15.3371,
    "octave_jump_total": 32,
    "cf40_flip_accuracy": 0.875,
    "cf40_no_voiced_f0": 0,
    "cf40_valid_pairs": 40,
    "cf40_total_pairs": 40,
    "cf40_mean_signed_delta_f0_st": 3.3539,
}

RAFT_SOUP_BASELINE: dict[str, Any] = {
    "label": "Stage 3.1b RAFT Soup (0.5 arm_d + 0.5 raft_s200)",
    "tone_bacc_2class": 0.6999,
    "asante_24_tone_bacc_2class": 0.7102,
    "fante_6_tone_bacc_2class": 0.6586,
    "clean_ear_6_tone_bacc_2class": 0.7510,
    "unit_r": 0.4437,
    "cer_pct": 8.86,
    "wer_pct": 29.27,
    "tier4_on_means_pass": 5,
    "tier4_clip_all_pass_rate": 0.2333,
    "pitch_glitch_rate": 0.004491,
    "hnr_db": 15.5837,
    "octave_jump_total": 15,
    "cf40_flip_accuracy": None,
    "cf40_no_voiced_f0": None,
    "cf40_valid_pairs": None,
    "cf40_total_pairs": None,
    "cf40_mean_signed_delta_f0_st": None,
}

STEP32_BASELINE_ARM_ORDER: tuple[str, ...] = (
    "arm_d_s300",
    "step30_ref_free_bo8",
    "raft_s200",
    "raft_soup",
)
STEP32_CANDIDATE_ARM_ORDER: tuple[str, ...] = (
    "vrpo_s100",
    "vrpo_s200",
    "vrpo_s300",
    "vrpo_soup_raft",
    "vrpo_soup_armd",
)
STEP32_ARM_LABELS: dict[str, str] = {
    "arm_d_s300": "Arm D `s300`",
    "step30_ref_free_bo8": "Step 3.0 Bo8",
    "raft_s200": "`raft_s200`",
    "raft_soup": "`raft_soup`",
    "vrpo_s100": "`vrpo_s100`",
    "vrpo_s200": "`vrpo_s200`",
    "vrpo_s300": "`vrpo_s300`",
    "vrpo_soup_raft": "`vrpo_soup_raft`",
    "vrpo_soup_armd": "`vrpo_soup_armd`",
}

_DOWNSTEP_CHARS: tuple[str, ...] = ("\u2193", "\ua71c")  # ↓ and ꜜ


# ---------------------------------------------------------------------------
# Internal Helpers (Pure Stdlib + NumPy; Lazy wave3_score_batch Import)
# ---------------------------------------------------------------------------
def _get_wave3_score_batch() -> Any:
    """Lazily import `wave3_score_batch` to keep top-level imports pure stdlib+numpy+soundfile."""
    import wave3_score_batch as W3S  # noqa: E402

    return W3S


def _has_downstep_char(text: str) -> bool:
    return any(ch in text for ch in _DOWNSTEP_CHARS)


def _validate_pure_2cl_unicode_strict(text: str, *, label: str) -> tuple[dict[str, Any] | None, str | None]:
    """Validate pure 2-class Unicode Twi and explicitly reject both `↓` (U+2193) and `ꜜ` (U+A71C)."""
    if not text or not str(text).strip():
        return None, "missing_text"
    if _has_downstep_char(text):
        return None, "downstep_present"
    return W3R._validate_pure_2cl_unicode(text, label=label)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resolve_token_path(
    raw_path: str | Path | None,
    cand_id: str,
    tokens_dirs: Sequence[Path],
    *,
    chunk_idx: int | None = None,
) -> Path | None:
    """Resolve an `.npy` token path, supporting `--tokens-dir` remapping across flat or chunk dirs."""
    candidates: list[Path] = []
    if raw_path is not None and str(raw_path).strip():
        p = Path(str(raw_path).strip())
        candidates.append(p)
        base_name = p.name
    else:
        base_name = f"{cand_id}.npy" if cand_id else ""

    for tdir in tokens_dirs:
        if base_name:
            candidates.append(tdir / base_name)
        if cand_id:
            candidates.append(tdir / f"{cand_id}.npy")
        if chunk_idx is not None:
            csub = tdir / f"chunk_{int(chunk_idx):03d}"
            if base_name:
                candidates.append(csub / base_name)
            if cand_id:
                candidates.append(csub / f"{cand_id}.npy")

    for cp in candidates:
        if cp.is_file():
            return cp.resolve()
    return None


def _load_and_validate_higgs_npy(
    path: Path,
    *,
    min_tokens: int = DEFAULT_MIN_TOKEN_FRAMES,
    max_tokens: int = DEFAULT_MAX_TOKEN_FRAMES,
) -> tuple[np.ndarray | None, str | None]:
    """Load an `.npy` file and verify `(8, T)` `int16` with values strictly in `[0, 1023]`."""
    if not path.is_file():
        return None, "missing_token_npy"
    try:
        arr = np.load(str(path), allow_pickle=False)
    except Exception:
        return None, "corrupt_token_npy"
    return _validate_higgs_array(arr, min_tokens=min_tokens, max_tokens=max_tokens)


def _validate_higgs_array(
    arr: Any,
    *,
    min_tokens: int = DEFAULT_MIN_TOKEN_FRAMES,
    max_tokens: int = DEFAULT_MAX_TOKEN_FRAMES,
) -> tuple[np.ndarray | None, str | None]:
    """Validate an in-memory Higgs token ndarray: `(8, T)`, `int16`, `[0, 1023]`, `T` in bounds."""
    if (
        not isinstance(arr, np.ndarray)
        or arr.ndim != 2
        or int(arr.shape[0]) != W3W.DEFAULT_HIGGS_NUM_CODEBOOKS
        or arr.dtype != np.int16
    ):
        return None, "invalid_token_shape_or_dtype"

    t_frames = int(arr.shape[1])
    if t_frames < int(min_tokens) or t_frames > int(max_tokens):
        return None, "token_length_out_of_range"

    if int(arr.min()) < 0 or int(arr.max()) > W3R.HIGGS_VOCAB_MAX_VALID:
        return None, "token_value_out_of_range"

    return np.ascontiguousarray(arr, dtype=np.int16), None


def _extract_ids_from_jsonl_files(paths: Sequence[Path]) -> set[str]:
    """Extract `id`, `orig_id`, and `prompt_id` values from JSONL files for ID anti-leakage."""
    ids: set[str] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Exclusion JSONL not found: {p}")
        for row in W2.load_jsonl(p):
            for key in ("orig_id", "id", "prompt_id"):
                val = str(row.get(key) or "").strip()
                if val:
                    ids.add(val)
    return ids


def _length_ratio_diff(w_frames: int, l_frames: int) -> float:
    denom = max(int(w_frames), int(l_frames), 1)
    return float(abs(int(w_frames) - int(l_frames)) / float(denom))


def _row_cer(row: Mapping[str, Any]) -> float | None:
    for col in ("cer_pct", "cer"):
        v = W3R._parse_float(row.get(col))
        if v is not None:
            return v
    return None


def _row_rank_score(row: Mapping[str, Any]) -> float | None:
    for col in ("bo8_composite_score", "rank_score", "composite_score"):
        v = W3R._parse_float(row.get(col))
        if v is not None:
            return v
    return None


def _compact_metrics_dict(cand: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact scalar metrics dict for winner/loser storage in mined & packed JSON."""
    keys = (
        "cer_pct",
        "pitch_glitch_rate",
        "octave_jump_count",
        "hnr_db",
        "tier4_pass_count",
        "cmd_tone_bacc_2class",
        "cmd_hl_delta_st",
        "bo8_composite_score",
        "tail_char_cer_18",
        "max_bigram_repeat_excess",
        "is_hard_tail_cliff",
        "raw_is_hard_tail_cliff",
        "raw_tail_max_20ms_drop_db",
        "trim_removed_s",
        "trim_kept_ratio",
        "raw_duration_s",
        "trimmed_duration_s",
        "slot",
    )
    return {k: cand.get(k) for k in keys if k in cand}


def _mean_or_none(vals: Sequence[float | None], *, digits: int = 4) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(float(np.mean(clean)), int(digits))


# ---------------------------------------------------------------------------
# 1. Build Stage 3.2a Pair Prompt Pool (Reuses wave3_raft_dataset)
# ---------------------------------------------------------------------------
def build_pair_prompt_pool(
    *,
    waxal_train_txts_dir: Path | str | None = None,
    waxal_train_data_lst: Path | str | None = None,
    extra_asante_jsonl: Path | str | None = None,
    dev_txts_dir: Path | str | None = None,
    dev_data_lst: Path | str | None = None,
    val_jsonl: Path | str | Sequence[Path | str] | None = None,
    eval30_json: Path | str | Sequence[Path | str] | None = None,
    eval220_tsv: Path | str | None = None,
    cf40_json: Path | str | Sequence[Path | str] | None = None,
    waxal_test_parquet: Path | str | None = None,
    staged_refs_manifest: Path | str | None = None,
    exclude_prompts_jsonl: Path | str | Sequence[Path | str] | None = None,
    extra_exclude_ids: Sequence[str] | str = W3R.DEFAULT_EXTRA_EXCLUDE_IDS,
    n_prompts: int = DEFAULT_PAIR_N_PROMPTS,
    waxal_ratio: float = DEFAULT_PAIR_WAXAL_RATIO,
    seed: int = DEFAULT_PAIR_PROMPT_SEED,
    prompt_id_prefix: str = DEFAULT_PAIR_PROMPT_PREFIX,
    out_jsonl: Path | str | None = None,
    stats_json: Path | str | None = None,
) -> dict[str, Any]:
    """Build Stage 3.2a leakage-free Asante prompt pool (default `N=400`, `seed=20261232`).

    Reuses `wave3_raft_dataset.build_raft_prompt_pool` and adds direct support for WAXAL
    `--val-jsonl` and `--exclude-prompts-jsonl` (e.g. Stage 3.1 prompt pools) on top of
    Eval-30, Eval-220, CF-40 (both sides), WAXAL test, held-out dev, and staged refs.
    """
    if not W3R._is_dot_free_id(prompt_id_prefix):
        raise ValueError(f"prompt_id_prefix must be dot-free alphanumeric/_/-, got {prompt_id_prefix!r}")

    eval30_paths = W3R._coerce_path_list(eval30_json)
    val_paths = W3R._coerce_path_list(val_jsonl)
    excl_prompt_paths = W3R._coerce_path_list(exclude_prompts_jsonl)

    for p in val_paths:
        if not p.is_file():
            raise FileNotFoundError(f"val_jsonl not found: {p}")
    for p in excl_prompt_paths:
        if not p.is_file():
            raise FileNotFoundError(f"exclude_prompts_jsonl not found: {p}")

    combined_exclude_ids = set(W3R._coerce_id_set(extra_exclude_ids))
    val_ids = _extract_ids_from_jsonl_files(val_paths) if val_paths else set()
    excl_prompt_ids = _extract_ids_from_jsonl_files(excl_prompt_paths) if excl_prompt_paths else set()
    combined_exclude_ids.update(val_ids)
    combined_exclude_ids.update(excl_prompt_ids)

    # Pre-exclude any candidate IDs containing U+2193 (`↓`) or U+A71C (`ꜜ`) so `build_raft_prompt_pool`
    # never wastes a stratified quota slot on a downstep-arrow row.
    downstep_arrow_ids: set[str] = set()
    pre_scan_files: list[Path] = []
    if waxal_train_txts_dir is not None or waxal_train_data_lst is not None:
        pre_scan_files.extend(
            W3R._collect_jsonl_files_from_dir_or_lst(
                waxal_train_txts_dir,
                waxal_train_data_lst,
                label="waxal_train",
            )
        )
    if extra_asante_jsonl is not None and Path(extra_asante_jsonl).is_file():
        pre_scan_files.append(Path(extra_asante_jsonl).resolve())
    for sf_path in pre_scan_files:
        for row in W2.load_jsonl(sf_path):
            txt = W3R._extract_toned_text_from_row(row)
            if txt and _has_downstep_char(txt):
                for key in ("id", "orig_id"):
                    val = str(row.get(key) or "").strip()
                    if val:
                        downstep_arrow_ids.add(val)
    combined_exclude_ids.update(downstep_arrow_ids)

    # Pass val_jsonl & exclude_prompts_jsonl into build_raft_prompt_pool's ExclusionIndex
    # so BOTH exact normalized matches (any length) and >=25-char sentences are blocked.
    combined_eval_exclusions: list[Path] = [*eval30_paths, *val_paths, *excl_prompt_paths]

    res = W3R.build_raft_prompt_pool(
        waxal_train_txts_dir=waxal_train_txts_dir,
        waxal_train_data_lst=waxal_train_data_lst,
        extra_asante_jsonl=extra_asante_jsonl,
        dev_txts_dir=dev_txts_dir,
        dev_data_lst=dev_data_lst,
        eval30_json=combined_eval_exclusions if combined_eval_exclusions else None,
        eval220_tsv=eval220_tsv,
        cf40_json=cf40_json,
        waxal_test_parquet=waxal_test_parquet,
        staged_refs_manifest=staged_refs_manifest,
        extra_exclude_ids=sorted(combined_exclude_ids),
        target_count=int(n_prompts),
        waxal_ratio=float(waxal_ratio),
        seed=int(seed),
        out_jsonl=None,
        stats_json=None,
    )

    prompts_out: list[dict[str, Any]] = []
    for idx, row in enumerate(res["prompts"], 1):
        toned_text = str(row.get("toned_text") or row.get("text") or "").strip()
        _, tone_err = _validate_pure_2cl_unicode_strict(toned_text, label=f"pair_pool[{idx}]")
        if tone_err is not None:
            raise W2.ToneConsistencyError(
                f"Prompt pool item {idx} failed strict pure 2-class Unicode check ({tone_err}): {toned_text!r}"
            )
        pid = f"{prompt_id_prefix}{idx:04d}"
        if not W3R._is_dot_free_id(pid):
            raise ValueError(f"Generated prompt_id is not dot-free: {pid!r}")
        prompts_out.append({**row, "prompt_id": pid, "id": pid, "language": VRPO_PAIR_LANGUAGE_CODE})

    if out_jsonl is not None:
        W2.write_jsonl_atomic(out_jsonl, prompts_out)

    stats = {
        **res["stats"],
        "stage": "stage32a_vrpo_pairs",
        "source_checkpoint_sha256": RAFT_S200_SHA256,
        "prompt_id_prefix": prompt_id_prefix,
        "val_jsonl_files": [str(p.resolve()) for p in val_paths],
        "exclude_prompts_jsonl_files": [str(p.resolve()) for p in excl_prompt_paths],
        "n_val_ids_excluded": int(len(val_ids)),
        "n_exclude_prompt_ids": int(len(excl_prompt_ids)),
        "n_downstep_arrow_ids_excluded": int(len(downstep_arrow_ids)),
        "out_jsonl": str(Path(out_jsonl).resolve()) if out_jsonl is not None else None,
        "created_utc": W2._utc_now(),
    }
    if stats_json is not None:
        W2.write_json_atomic(stats_json, stats)

    return {
        "prompts": prompts_out,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# 2. Build Stage 3.2a Pair Rollout Manifest (Reuses wave3_raft_dataset)
# ---------------------------------------------------------------------------
def build_pair_rollout_manifest(
    *,
    prompts_jsonl: Path | str,
    staged_refs_manifest: Path | str,
    out_manifest: Path | str,
    wav_dir: Path | str,
    token_dir: Path | str,
    k_rollouts: int = DEFAULT_PAIR_K_ROLLOUTS,
    chunk_size: int = DEFAULT_PAIR_CHUNK_SIZE,
    chunk_dir: Path | str | None = None,
    base_seed: int = DEFAULT_PAIR_BASE_SEED,
    phase: str = DEFAULT_PAIR_PHASE,
    source_checkpoint_sha256: str = RAFT_S200_SHA256,
) -> dict[str, Any]:
    """Build `wave3_bo8_worker.py`-ready rollout manifest + per-chunk `chunk_XXX_manifest.json`.

    Reuses `wave3_raft_dataset.build_raft_rollout_manifest` with `k_rollouts=6`, `chunk_size=50`,
    `base_seed=32000`, `save_tokens=True`, `denoise=False` enforced on every job.
    """
    out_manifest_p = Path(out_manifest).resolve()
    eff_chunk_dir = Path(chunk_dir).resolve() if chunk_dir is not None else (out_manifest_p.parent / "chunks")

    base_res = W3R.build_raft_rollout_manifest(
        prompts_jsonl=prompts_jsonl,
        staged_refs_manifest=staged_refs_manifest,
        out_manifest=out_manifest_p,
        wav_dir=wav_dir,
        token_dir=token_dir,
        k=int(k_rollouts),
        chunk_size=int(chunk_size),
        chunk_dir=None,
        base_seed=int(base_seed),
    )

    full_payload = json.loads(out_manifest_p.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = list(full_payload.get("jobs") or [])
    active_refs: dict[str, Any] = dict(full_payload.get("refs") or {})

    chunks_map: dict[int, list[dict[str, Any]]] = {}
    for job in jobs:
        job["phase"] = str(phase)
        job["save_tokens"] = True
        job["denoise"] = False
        toned_text = str(job.get("text") or "")
        _, tone_err = _validate_pure_2cl_unicode_strict(toned_text, label=f"rollout:{job.get('job_id')}")
        if tone_err is not None:
            raise W2.ToneConsistencyError(f"Rollout job {job.get('job_id')!r} failed tone check: {tone_err}")
        c_idx = int(job.get("chunk_idx", 0))
        chunks_map.setdefault(c_idx, []).append(job)

    full_payload["stage"] = "stage32a_vrpo_rollout"
    full_payload["phase"] = str(phase)
    full_payload["k_rollouts"] = int(k_rollouts)
    full_payload["save_tokens"] = True
    full_payload["denoise"] = False
    full_payload["source_checkpoint_sha256"] = str(source_checkpoint_sha256)
    full_payload["jobs"] = jobs
    W2.write_json_atomic(out_manifest_p, full_payload)

    eff_chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: list[str] = []
    for c_idx in sorted(chunks_map.keys()):
        c_jobs = chunks_map[c_idx]
        c_prompts = len({str(j["prompt_id"]) for j in c_jobs})
        c_payload = {
            "stage": "stage32a_vrpo_rollout",
            "phase": str(phase),
            "k": int(k_rollouts),
            "k_rollouts": int(k_rollouts),
            "chunk_idx": int(c_idx),
            "n_prompts": int(c_prompts),
            "n_jobs": int(len(c_jobs)),
            "save_tokens": True,
            "denoise": False,
            "source_checkpoint_sha256": str(source_checkpoint_sha256),
            "refs": active_refs,
            "jobs": c_jobs,
        }
        cp = W2.write_json_atomic(eff_chunk_dir / f"chunk_{c_idx:03d}_manifest.json", c_payload)
        chunk_paths.append(str(cp.resolve()))

    return {
        **base_res,
        "k_rollouts": int(k_rollouts),
        "phase": str(phase),
        "save_tokens": True,
        "denoise": False,
        "source_checkpoint_sha256": str(source_checkpoint_sha256),
        "chunk_dir": str(eff_chunk_dir),
        "chunk_manifests": chunk_paths,
        "created_utc": W2._utc_now(),
    }


# ---------------------------------------------------------------------------
# 3. Mine Contrastive Same-Prompt (Winner, Loser) Pairs
# ---------------------------------------------------------------------------
def _load_candidates_csvs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Load & deduplicate scored candidate CSV(s) from `score-raft-rollouts`."""
    if not paths:
        raise ValueError("At least one candidates_csv path is required")
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"candidates_csv not found: {p}")
        with open(p, encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                cid = str(row.get("job_id") or row.get("cand_id") or row.get("id") or f"row_{p.stem}_{idx}").strip()
                prev = by_id.get(cid)
                if prev is None:
                    by_id[cid] = dict(row)
                    order.append(cid)
                else:
                    # Prefer row without error; otherwise keep latest
                    prev_err = bool(str(prev.get("error") or "").strip())
                    cur_err = bool(str(row.get("error") or "").strip())
                    if prev_err and not cur_err:
                        by_id[cid] = dict(row)
                    elif not cur_err:
                        by_id[cid] = dict(row)
    return [by_id[cid] for cid in order]


def _validate_candidate_hygiene(
    row: Mapping[str, Any],
    tel: Mapping[str, Any] | None,
    *,
    tokens_dirs: Sequence[Path],
    max_trim_removed_s: float,
    min_trim_kept_ratio: float,
    max_raw_tail_drop_db: float,
    max_dur_diff_s: float,
    min_tokens: int,
    max_tokens: int,
    frame_rate: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate strict raw-token + telemetry hygiene on a single candidate (winner or loser)."""
    cand_id = str(row.get("job_id") or row.get("cand_id") or row.get("id") or "").strip()
    if not W3R._is_dot_free_id(cand_id):
        return None, "invalid_cand_id"
    if str(row.get("error") or "").strip():
        return None, "candidate_error"

    prompt_id = str(row.get("prompt_id") or (tel.get("prompt_id") if tel else "") or "").strip()
    if not W3R._is_dot_free_id(prompt_id):
        return None, "invalid_prompt_id"

    ref_id = str(row.get("ref_id") or (tel.get("ref_id") if tel else "") or "").strip()
    if not ref_id:
        return None, "missing_ref_id"

    toned_text = W3R._extract_toned_text_from_row(row)
    _, tone_err = _validate_pure_2cl_unicode_strict(toned_text, label=f"cand:{cand_id}")
    if tone_err is not None:
        return None, tone_err
    untoned_text = str(row.get("untoned_text") or W2.strip_surface_tones(toned_text)).strip()

    if tel is None:
        return None, "missing_telemetry"
    if str(tel.get("status") or "").strip().lower() != "ok":
        return None, "telemetry_not_ok"

    tok_meta = tel.get("token_meta") if isinstance(tel.get("token_meta"), Mapping) else {}
    token_chunks = W3R._parse_int(
        tel.get("token_chunks") if tel.get("token_chunks") is not None else tok_meta.get("token_chunks")
    )
    if token_chunks != 1:
        return None, "token_chunks_ne_1"

    stripped_frames = W3R._parse_int(
        tel.get("stripped_prompt_frames")
        if tel.get("stripped_prompt_frames") is not None
        else tok_meta.get("stripped_prompt_frames")
    )
    if stripped_frames is None or stripped_frames != 0:
        return None, "stripped_prompt_frames_nonzero"

    raw_cliff = W3R._parse_bool(tel.get("raw_is_hard_tail_cliff"))
    if raw_cliff is None:
        return None, "missing_raw_tail_cliff_telemetry"
    if raw_cliff is True:
        return None, "raw_hard_tail_cliff"

    raw_drop_db = W3R._parse_float(tel.get("raw_tail_max_20ms_drop_db"))
    if raw_drop_db is None:
        return None, "missing_raw_tail_drop_telemetry"
    if raw_drop_db > float(max_raw_tail_drop_db):
        return None, "excess_raw_tail_drop_db"

    post_cliff_tel = W3R._parse_bool(tel.get("is_hard_tail_cliff"))
    post_cliff_row = W3R._parse_bool(row.get("is_hard_tail_cliff"))
    if post_cliff_tel is True or post_cliff_row is True:
        return None, "hard_tail_cliff"
    if post_cliff_tel is None and post_cliff_row is None:
        return None, "missing_post_tail_cliff_telemetry"

    raw_dur = W3R._parse_float(tel.get("raw_duration_s"))
    trim_dur = W3R._parse_float(tel.get("trimmed_duration_s"))
    if raw_dur is None or raw_dur <= 0.0 or trim_dur is None or trim_dur <= 0.0:
        return None, "missing_duration_telemetry"

    trim_removed = W3R._parse_float(tel.get("trim_removed_s"))
    if trim_removed is None:
        trim_removed = raw_dur - trim_dur
    if trim_removed > float(max_trim_removed_s):
        return None, "excess_trim_removed"

    chunk_idx = W3R._parse_int(row.get("chunk_idx"))
    if chunk_idx is None:
        chunk_idx = W3R._parse_int(tel.get("chunk_idx"))

    tok_path = _resolve_token_path(
        row.get("token_path") or tel.get("token_path"),
        cand_id,
        tokens_dirs,
        chunk_idx=chunk_idx,
    )
    if tok_path is None:
        return None, "missing_token_npy"

    arr, tok_err = _load_and_validate_higgs_npy(tok_path, min_tokens=min_tokens, max_tokens=max_tokens)
    if tok_err is not None or arr is None:
        return None, tok_err or "invalid_token_npy"

    n_frames = int(arr.shape[1])
    tok_dur_s = float(n_frames) / float(frame_rate)
    if abs(tok_dur_s - raw_dur) > float(max_dur_diff_s):
        return None, "token_raw_duration_mismatch"

    trim_kept_ratio = float(trim_dur) / float(tok_dur_s)
    if trim_kept_ratio < float(min_trim_kept_ratio):
        return None, "low_trim_kept_ratio"

    slot_val = W3R._parse_int(row.get("slot"))
    if slot_val is None:
        m_slot = W3R._SLOT_SUFFIX_RE.search(cand_id)
        slot_val = int(m_slot.group(1)) if m_slot else 0

    clean = {
        "cand_id": cand_id,
        "prompt_id": prompt_id,
        "ref_id": ref_id,
        "toned_text": toned_text,
        "untoned_text": untoned_text,
        "slot": int(slot_val),
        "chunk_idx": chunk_idx,
        "wav_path": str(row.get("wav_path") or tel.get("wav_path") or ""),
        "token_path": str(tok_path),
        "n_frames": int(n_frames),
        "tokens_sha256": _sha256_bytes(arr.tobytes()),
        "cer_pct": _row_cer(row),
        "pitch_glitch_rate": W3R._parse_float(row.get("pitch_glitch_rate")),
        "octave_jump_count": W3R._parse_int(row.get("octave_jump_count")),
        "hnr_db": W3R._parse_float(row.get("hnr_db")),
        "tier4_pass_count": W3R._parse_int(row.get("tier4_pass_count")),
        "cmd_tone_bacc_2class": W3R._parse_float(row.get("cmd_tone_bacc_2class")),
        "cmd_hl_delta_st": W3R._parse_float(row.get("cmd_hl_delta_st")),
        "bo8_composite_score": _row_rank_score(row),
        "tail_char_cer_18": W3R._parse_float(row.get("tail_char_cer_18")),
        "max_bigram_repeat_excess": W3R._parse_int(row.get("max_bigram_repeat_excess")),
        "is_hard_tail_cliff": False,
        "raw_is_hard_tail_cliff": False,
        "raw_tail_max_20ms_drop_db": round(float(raw_drop_db), 4),
        "trim_removed_s": round(float(trim_removed), 4),
        "trim_kept_ratio": round(float(trim_kept_ratio), 4),
        "raw_duration_s": round(float(raw_dur), 4),
        "trimmed_duration_s": round(float(trim_dur), 4),
    }
    return clean, None


def _check_winner_gates(
    cand: Mapping[str, Any],
    *,
    max_octave_jumps: int,
    max_pitch_glitch: float,
    min_hnr_db: float,
    max_cer: float,
    max_tail_char_cer_18: float,
    max_bigram_repeat_excess: int,
) -> list[str]:
    """Return list of failed winner-gate reasons (empty list == eligible winner)."""
    failed: list[str] = []

    oct_cnt = cand.get("octave_jump_count")
    if oct_cnt is None or int(oct_cnt) > int(max_octave_jumps):
        failed.append("winner_octave_jump")

    glitch = cand.get("pitch_glitch_rate")
    if glitch is None or float(glitch) > float(max_pitch_glitch):
        failed.append("winner_pitch_glitch")

    hnr = cand.get("hnr_db")
    if hnr is None or float(hnr) < float(min_hnr_db):
        failed.append("winner_low_hnr")

    cer = cand.get("cer_pct")
    if cer is None or float(cer) > float(max_cer):
        failed.append("winner_high_cer")

    if bool(cand.get("is_hard_tail_cliff")):
        failed.append("winner_hard_tail_cliff")

    tcer = cand.get("tail_char_cer_18")
    if tcer is None or float(tcer) > float(max_tail_char_cer_18):
        failed.append("winner_high_tail_char_cer_18")

    bg = cand.get("max_bigram_repeat_excess")
    if bg is None or int(bg) > int(max_bigram_repeat_excess):
        failed.append("winner_bigram_repeat")

    return failed


def _compute_pair_margins(w: Mapping[str, Any], l: Mapping[str, Any]) -> dict[str, float | int | None]:
    """Compute signed winner-vs-loser margins (positive == winner strictly cleaner/better)."""
    def _diff(a: Any, b: Any, *, digits: int = 6) -> float | None:
        fa = W3R._parse_float(a)
        fb = W3R._parse_float(b)
        if fa is None or fb is None:
            return None
        return round(fa - fb, digits)

    w_oct = W3R._parse_int(w.get("octave_jump_count"))
    l_oct = W3R._parse_int(l.get("octave_jump_count"))
    delta_oct = int(l_oct - w_oct) if (w_oct is not None and l_oct is not None) else None

    w_t4 = W3R._parse_int(w.get("tier4_pass_count"))
    l_t4 = W3R._parse_int(l.get("tier4_pass_count"))
    delta_t4 = int(w_t4 - l_t4) if (w_t4 is not None and l_t4 is not None) else None

    return {
        "delta_octave_jumps": delta_oct,
        "delta_glitch": _diff(l.get("pitch_glitch_rate"), w.get("pitch_glitch_rate"), digits=6),
        "delta_hnr": _diff(w.get("hnr_db"), l.get("hnr_db"), digits=4),
        "delta_tier4": delta_t4,
        "delta_cer": _diff(l.get("cer_pct"), w.get("cer_pct"), digits=4),
        "delta_cmd_tone": _diff(w.get("cmd_tone_bacc_2class"), l.get("cmd_tone_bacc_2class"), digits=4),
        "delta_rank": _diff(w.get("bo8_composite_score"), l.get("bo8_composite_score"), digits=6),
        "length_ratio_diff": round(_length_ratio_diff(int(w["n_frames"]), int(l["n_frames"])), 6),
    }


def _classify_loser_tier(
    w: Mapping[str, Any],
    l: Mapping[str, Any],
    margins: Mapping[str, Any],
) -> tuple[str | None, int | None, float | None, tuple[Any, ...]]:
    """Classify loser `l` vs clean winner `w` into Tier 1..4 (highest priority wins)."""
    l_oct = W3R._parse_int(l.get("octave_jump_count"))
    l_glitch = W3R._parse_float(l.get("pitch_glitch_rate"))
    w_t4 = W3R._parse_int(w.get("tier4_pass_count"))
    l_t4 = W3R._parse_int(l.get("tier4_pass_count"))
    w_hnr = W3R._parse_float(w.get("hnr_db"))
    l_hnr = W3R._parse_float(l.get("hnr_db"))

    d_glitch = W3R._parse_float(margins.get("delta_glitch"))
    d_t4 = W3R._parse_int(margins.get("delta_tier4"))
    d_hnr = W3R._parse_float(margins.get("delta_hnr"))
    d_cer = W3R._parse_float(margins.get("delta_cer"))
    d_cmd = W3R._parse_float(margins.get("delta_cmd_tone"))
    d_rank = W3R._parse_float(margins.get("delta_rank"))

    # Tier 1: octave_jump (weight 1.35) — highest jumps, then highest glitch rate
    if l_oct is not None and l_oct >= TIER1_MIN_OCTAVE_JUMPS:
        sort_key = (
            int(l_oct),
            float(l_glitch) if l_glitch is not None else -1.0,
            float(d_cer) if d_cer is not None else -999.0,
            str(l["cand_id"]),
        )
        return "octave_jump", 1, PAIR_CATEGORY_WEIGHTS["octave_jump"], sort_key

    # Tier 2: pitch_glitch (weight 1.25) — pitch_glitch_rate >= 0.0045 and delta_glitch >= 0.0015
    if (
        l_glitch is not None
        and d_glitch is not None
        and l_glitch >= TIER2_MIN_PITCH_GLITCH
        and d_glitch >= TIER2_MIN_DELTA_GLITCH
    ):
        sort_key = (
            float(d_glitch),
            float(l_glitch),
            float(d_hnr) if d_hnr is not None else -999.0,
            str(l["cand_id"]),
        )
        return "pitch_glitch", 2, PAIR_CATEGORY_WEIGHTS["pitch_glitch"], sort_key

    # Tier 3: prosody_tier4 (weight 1.00) — tier4_pass_count <= w_tier4 - 1 or hnr_db <= w_hnr - 1.0
    t4_drop = (l_t4 is not None and w_t4 is not None and l_t4 <= w_t4 - TIER3_MIN_DELTA_TIER4)
    hnr_drop = (l_hnr is not None and w_hnr is not None and l_hnr <= w_hnr - TIER3_MIN_DELTA_HNR_DB)
    if t4_drop or hnr_drop:
        sort_key = (
            int(d_t4) if d_t4 is not None else 0,
            float(d_hnr) if d_hnr is not None else -999.0,
            float(d_glitch) if d_glitch is not None else -1.0,
            str(l["cand_id"]),
        )
        return "prosody_tier4", 3, PAIR_CATEGORY_WEIGHTS["prosody_tier4"], sort_key

    # Tier 4: tone_cer (weight 1.00) — delta_cer >= 3.0 or delta_cmd_tone >= 0.08 or delta_rank >= 0.15
    cer_gap = d_cer is not None and d_cer >= TIER4_MIN_DELTA_CER
    cmd_gap = d_cmd is not None and d_cmd >= TIER4_MIN_DELTA_CMD_TONE
    rank_gap = d_rank is not None and d_rank >= TIER4_MIN_DELTA_RANK
    if cer_gap or cmd_gap or rank_gap:
        comp_margin = (
            max(0.0, float(d_cer or 0.0)) / 10.0
            + max(0.0, float(d_cmd or 0.0)) * 2.0
            + max(0.0, float(d_rank or 0.0))
        )
        sort_key = (
            round(comp_margin, 6),
            float(d_cer) if d_cer is not None else -999.0,
            float(d_cmd) if d_cmd is not None else -999.0,
            str(l["cand_id"]),
        )
        return "tone_cer", 4, PAIR_CATEGORY_WEIGHTS["tone_cer"], sort_key

    return None, None, None, ()


def _parse_ear_pair_ids(row: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Extract `(winner_cand_id, loser_cand_id)` from an Amos blind A/B rating JSONL record."""
    w_id = str(row.get("winner_cand_id") or row.get("winner_job_id") or row.get("winner_id") or "").strip()
    l_id = str(row.get("loser_cand_id") or row.get("loser_job_id") or row.get("loser_id") or "").strip()
    if w_id and l_id:
        return w_id, l_id

    cand_a = str(row.get("cand_a") or row.get("a_cand_id") or row.get("a_job_id") or "").strip()
    cand_b = str(row.get("cand_b") or row.get("b_cand_id") or row.get("b_job_id") or "").strip()
    choice = str(row.get("choice") or row.get("winner") or row.get("preferred") or "").strip()
    if cand_a and cand_b and choice:
        c_low = choice.lower()
        if c_low in ("a", "left", "1") or choice == cand_a:
            return cand_a, cand_b
        if c_low in ("b", "right", "2") or choice == cand_b:
            return cand_b, cand_a
    return None, None


def _winner_rank_key(cand: Mapping[str, Any]) -> tuple[Any, ...]:
    """Deterministic key to pick the best clean winner within a `(prompt_id, ref_id, toned_text)` group."""
    rk = cand.get("bo8_composite_score")
    t4 = cand.get("tier4_pass_count")
    glitch = cand.get("pitch_glitch_rate")
    hnr = cand.get("hnr_db")
    cer = cand.get("cer_pct")
    cmd = cand.get("cmd_tone_bacc_2class")
    return (
        1 if rk is not None else 0,
        float(rk) if rk is not None else -1.0,
        int(t4) if t4 is not None else -1,
        -(float(glitch) if glitch is not None else 1.0),
        float(hnr) if hnr is not None else -999.0,
        -(float(cer) if cer is not None else 999.0),
        float(cmd) if cmd is not None else -1.0,
        str(cand["cand_id"]),
    )


def mine_contrastive_pairs(
    *,
    candidates_csv: Path | str | Sequence[Path | str],
    telemetry_jsonl: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    ear_pairs_jsonl: Path | str | Sequence[Path | str] | None = None,
    tokens_dir: Path | str | Sequence[Path | str] | None = None,
    max_pairs_per_prompt: int = DEFAULT_MAX_PAIRS_PER_PROMPT,
    max_trim_removed_s: float = DEFAULT_MAX_TRIM_REMOVED_S,
    min_trim_kept_ratio: float = DEFAULT_MIN_TRIM_KEPT_RATIO,
    max_raw_tail_drop_db: float = DEFAULT_MAX_RAW_TAIL_DROP_DB,
    max_dur_diff_s: float = DEFAULT_MAX_DUR_DIFF_S,
    max_length_ratio_diff: float = DEFAULT_MAX_LENGTH_RATIO_DIFF,
    min_tokens: int = DEFAULT_MIN_TOKEN_FRAMES,
    max_tokens: int = DEFAULT_MAX_TOKEN_FRAMES,
    frame_rate: float = W3R.HIGGS_FRAME_RATE,
    winner_max_octave_jumps: int = DEFAULT_WINNER_MAX_OCTAVE_JUMPS,
    winner_max_pitch_glitch: float = DEFAULT_WINNER_MAX_PITCH_GLITCH,
    winner_min_hnr_db: float = DEFAULT_WINNER_MIN_HNR_DB,
    winner_max_cer: float = DEFAULT_WINNER_MAX_CER,
    winner_max_tail_char_cer_18: float = DEFAULT_WINNER_MAX_TAIL_CHAR_CER_18,
    winner_max_bigram_repeat_excess: int = DEFAULT_WINNER_MAX_BIGRAM_REPEAT_EXCESS,
) -> dict[str, Any]:
    """Mine matched same-prompt `(winner, loser)` pairs with strict token hygiene on BOTH sides."""
    max_ppp = int(max_pairs_per_prompt)
    if max_ppp < 1 or max_ppp > MAX_ALLOWED_PAIRS_PER_PROMPT:
        raise ValueError(
            f"max_pairs_per_prompt must be in [1, {MAX_ALLOWED_PAIRS_PER_PROMPT}], got {max_pairs_per_prompt}"
        )
    if float(frame_rate) <= 0.0:
        raise ValueError(f"frame_rate must be > 0, got {frame_rate}")
    if float(max_length_ratio_diff) < 0.0 or float(max_length_ratio_diff) > 1.0:
        raise ValueError(f"max_length_ratio_diff must be in [0.0, 1.0], got {max_length_ratio_diff}")

    cand_csv_paths = W3R._coerce_path_list(candidates_csv)
    raw_candidates = _load_candidates_csvs(cand_csv_paths)
    tel_map = W3R._load_telemetry_map(telemetry_jsonl)
    tokens_dirs = [p.resolve() for p in W3R._coerce_path_list(tokens_dir)]

    hygiene_rejections: Counter[str] = Counter()
    winner_rejections: Counter[str] = Counter()
    loser_rejections: Counter[str] = Counter()
    prompt_rejections: Counter[str] = Counter()
    ear_rejections: Counter[str] = Counter()

    clean_by_id: dict[str, dict[str, Any]] = {}
    clean_by_prompt: dict[str, list[dict[str, Any]]] = {}
    all_prompt_ids: set[str] = set()

    for row in raw_candidates:
        pid_raw = str(row.get("prompt_id") or "").strip()
        if pid_raw:
            all_prompt_ids.add(pid_raw)
        cid = str(row.get("job_id") or row.get("cand_id") or row.get("id") or "").strip()
        tel = tel_map.get(cid)
        clean, err = _validate_candidate_hygiene(
            row,
            tel,
            tokens_dirs=tokens_dirs,
            max_trim_removed_s=float(max_trim_removed_s),
            min_trim_kept_ratio=float(min_trim_kept_ratio),
            max_raw_tail_drop_db=float(max_raw_tail_drop_db),
            max_dur_diff_s=float(max_dur_diff_s),
            min_tokens=int(min_tokens),
            max_tokens=int(max_tokens),
            frame_rate=float(frame_rate),
        )
        if err is not None or clean is None:
            hygiene_rejections[err or "unknown_hygiene_error"] += 1
            continue
        clean_by_id[clean["cand_id"]] = clean
        clean_by_prompt.setdefault(clean["prompt_id"], []).append(clean)
        all_prompt_ids.add(clean["prompt_id"])

    selected_by_prompt: dict[str, list[dict[str, Any]]] = {}
    used_pair_keys: set[tuple[str, str]] = set()
    used_losers_by_prompt: dict[str, set[str]] = {}

    def _make_pair_record(
        *,
        w: Mapping[str, Any],
        l: Mapping[str, Any],
        category: str,
        tier: int,
        weight: float,
        margins: Mapping[str, Any],
        ear_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        chunk_idx = w.get("chunk_idx") if w.get("chunk_idx") is not None else l.get("chunk_idx")
        rec: dict[str, Any] = {
            "prompt_id": str(w["prompt_id"]),
            "ref_id": str(w["ref_id"]),
            "text": str(w["toned_text"]),
            "toned_text": str(w["toned_text"]),
            "untoned_text": str(w["untoned_text"]),
            "language": VRPO_PAIR_LANGUAGE_CODE,
            "language_id": W2.OMNIVOICE_LANG_ID,
            "pair_category": str(category),
            "pair_tier": int(tier),
            "pair_weight": float(weight),
            "winner_cand_id": str(w["cand_id"]),
            "loser_cand_id": str(l["cand_id"]),
            "winner_slot": int(w["slot"]),
            "loser_slot": int(l["slot"]),
            "winner_token_path": str(w["token_path"]),
            "loser_token_path": str(l["token_path"]),
            "winner_wav_path": str(w.get("wav_path") or ""),
            "loser_wav_path": str(l.get("wav_path") or ""),
            "w_frames": int(w["n_frames"]),
            "l_frames": int(l["n_frames"]),
            "length_ratio_diff": float(margins["length_ratio_diff"]),
            "chunk_idx": chunk_idx,
            "w_metrics": _compact_metrics_dict(w),
            "l_metrics": _compact_metrics_dict(l),
            "margins": dict(margins),
        }
        if ear_meta:
            rec["ear_meta"] = dict(ear_meta)
        return rec

    # 1. Optional Amos blind A/B ear pairs (Tier 0, weight 2.00 — highest priority)
    ear_paths = W3R._coerce_path_list(ear_pairs_jsonl)
    n_ear_input = 0
    n_ear_mined = 0
    for ep in ear_paths:
        if not ep.is_file():
            raise FileNotFoundError(f"ear_pairs_jsonl not found: {ep}")
        for ear_row in W2.load_jsonl(ep):
            n_ear_input += 1
            w_id, l_id = _parse_ear_pair_ids(ear_row)
            if not w_id or not l_id:
                ear_rejections["missing_winner_or_loser_id"] += 1
                continue
            if w_id == l_id:
                ear_rejections["same_cand_id"] += 1
                continue
            w = clean_by_id.get(w_id)
            l = clean_by_id.get(l_id)
            if w is None or l is None:
                ear_rejections["candidate_missing_or_failed_hygiene"] += 1
                continue
            if (
                w["prompt_id"] != l["prompt_id"]
                or w["ref_id"] != l["ref_id"]
                or w["toned_text"] != l["toned_text"]
            ):
                ear_rejections["prompt_ref_text_mismatch"] += 1
                continue
            if w["tokens_sha256"] == l["tokens_sha256"]:
                ear_rejections["identical_tokens"] += 1
                continue
            lrd = _length_ratio_diff(int(w["n_frames"]), int(l["n_frames"]))
            if lrd > float(max_length_ratio_diff):
                ear_rejections["length_ratio_exceeded"] += 1
                continue
            pid = str(w["prompt_id"])
            cur_list = selected_by_prompt.setdefault(pid, [])
            if len(cur_list) >= max_ppp:
                ear_rejections["max_pairs_per_prompt_reached"] += 1
                continue
            if (w_id, l_id) in used_pair_keys or l_id in used_losers_by_prompt.get(pid, set()):
                ear_rejections["duplicate_pair_or_loser"] += 1
                continue

            margins = _compute_pair_margins(w, l)
            ear_meta = {
                k: ear_row[k]
                for k in ("rater", "notes", "rating_id", "confidence")
                if k in ear_row and ear_row[k] is not None
            }
            cur_list.append(
                _make_pair_record(
                    w=w,
                    l=l,
                    category="human_ear_ab",
                    tier=PAIR_CATEGORY_TIERS["human_ear_ab"],
                    weight=PAIR_CATEGORY_WEIGHTS["human_ear_ab"],
                    margins=margins,
                    ear_meta=ear_meta,
                )
            )
            used_pair_keys.add((w_id, l_id))
            used_losers_by_prompt.setdefault(pid, set()).add(l_id)
            n_ear_mined += 1

    # 2. Automated Tier 1..4 pair mining per prompt (strictly same prompt_id/ref_id/toned_text)
    n_prompts_with_winner = 0
    for pid in sorted(all_prompt_ids):
        cands = clean_by_prompt.get(pid, [])
        if not cands:
            prompt_rejections["no_hygiene_passing_candidates"] += 1
            continue

        # Group strictly by (prompt_id, ref_id, toned_text)
        by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for c in cands:
            gkey = (str(c["prompt_id"]), str(c["ref_id"]), str(c["toned_text"]))
            by_group.setdefault(gkey, []).append(c)

        prompt_has_winner = False
        candidate_pairs: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        prompt_had_same_ref_other = False
        prompt_had_len_ok_other = False

        for gkey in sorted(by_group.keys()):
            grp = by_group[gkey]
            eligible_winners: list[dict[str, Any]] = []
            for c in grp:
                w_fails = _check_winner_gates(
                    c,
                    max_octave_jumps=int(winner_max_octave_jumps),
                    max_pitch_glitch=float(winner_max_pitch_glitch),
                    min_hnr_db=float(winner_min_hnr_db),
                    max_cer=float(winner_max_cer),
                    max_tail_char_cer_18=float(winner_max_tail_char_cer_18),
                    max_bigram_repeat_excess=int(winner_max_bigram_repeat_excess),
                )
                if not w_fails:
                    eligible_winners.append(c)
                else:
                    for reason in w_fails:
                        winner_rejections[reason] += 1

            if not eligible_winners:
                continue
            prompt_has_winner = True

            # Choose the single cleanest winner for this (prompt_id, ref_id, toned_text) group
            winner = max(eligible_winners, key=_winner_rank_key)

            for cand in grp:
                if cand["cand_id"] == winner["cand_id"]:
                    continue
                prompt_had_same_ref_other = True
                if cand["tokens_sha256"] == winner["tokens_sha256"]:
                    loser_rejections["identical_tokens"] += 1
                    continue
                lrd = _length_ratio_diff(int(winner["n_frames"]), int(cand["n_frames"]))
                if lrd > float(max_length_ratio_diff):
                    loser_rejections["length_ratio_exceeded"] += 1
                    continue
                prompt_had_len_ok_other = True

                margins = _compute_pair_margins(winner, cand)
                cat, tier, weight, tier_sort = _classify_loser_tier(winner, cand, margins)
                if cat is None or tier is None or weight is None:
                    loser_rejections["no_tier_margin"] += 1
                    continue

                rec = _make_pair_record(
                    w=winner,
                    l=cand,
                    category=cat,
                    tier=tier,
                    weight=weight,
                    margins=margins,
                )
                # Lower tier number = higher priority (Tier 1 before Tier 2 before Tier 3 before Tier 4)
                rank_tuple = (-int(tier), tier_sort)
                candidate_pairs.append((rank_tuple, rec))

        if prompt_has_winner:
            n_prompts_with_winner += 1

        cur_list = selected_by_prompt.setdefault(pid, [])
        if len(cur_list) >= max_ppp:
            continue

        if not candidate_pairs:
            if not cur_list:
                if not prompt_has_winner:
                    prompt_rejections["no_eligible_winner"] += 1
                elif not prompt_had_same_ref_other:
                    prompt_rejections["no_same_ref_loser"] += 1
                elif not prompt_had_len_ok_other:
                    prompt_rejections["all_losers_failed_length_or_distinct_guard"] += 1
                else:
                    prompt_rejections["no_loser_cleared_tier_margin"] += 1
            continue

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        for _rk, rec in candidate_pairs:
            if len(cur_list) >= max_ppp:
                break
            w_id = rec["winner_cand_id"]
            l_id = rec["loser_cand_id"]
            if (w_id, l_id) in used_pair_keys or l_id in used_losers_by_prompt.get(pid, set()):
                continue
            cur_list.append(rec)
            used_pair_keys.add((w_id, l_id))
            used_losers_by_prompt.setdefault(pid, set()).add(l_id)

    # Flatten deterministically and assign globally unique dot-free `pair_id`
    mined_pairs: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    for pid in sorted(selected_by_prompt.keys()):
        for local_i, rec in enumerate(selected_by_prompt[pid]):
            pair_id = f"{pid}_pair{local_i}"
            if not W3R._is_dot_free_id(pair_id) or pair_id in seen_pair_ids:
                raise ValueError(f"Generated invalid/duplicate pair_id: {pair_id!r}")
            seen_pair_ids.add(pair_id)
            mined_pairs.append({"pair_id": pair_id, **rec})

    # Write outputs atomically
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    mined_jsonl_p = W2.write_jsonl_atomic(out_root / "mined_pairs.jsonl", mined_pairs)

    # Build paired_token_files.json (exact .npy paths to sync per chunk)
    by_chunk_sets: dict[str, set[str]] = {}
    all_token_files: set[str] = set()
    by_pair_map: dict[str, dict[str, Any]] = {}
    for p in mined_pairs:
        ck = f"chunk_{int(p['chunk_idx']):03d}" if p.get("chunk_idx") is not None else "unknown"
        w_tp = str(p["winner_token_path"])
        l_tp = str(p["loser_token_path"])
        by_chunk_sets.setdefault(ck, set()).update((w_tp, l_tp))
        all_token_files.update((w_tp, l_tp))
        by_pair_map[str(p["pair_id"])] = {
            "prompt_id": p["prompt_id"],
            "pair_category": p["pair_category"],
            "chunk_idx": p.get("chunk_idx"),
            "winner_cand_id": p["winner_cand_id"],
            "winner_token_path": w_tp,
            "loser_cand_id": p["loser_cand_id"],
            "loser_token_path": l_tp,
        }

    paired_token_files = {
        "n_pairs": int(len(mined_pairs)),
        "n_unique_token_files": int(len(all_token_files)),
        "files": sorted(all_token_files),
        "by_chunk": {ck: sorted(paths) for ck, paths in sorted(by_chunk_sets.items())},
        "by_pair": by_pair_map,
        "created_utc": W2._utc_now(),
    }
    paired_tokens_p = W2.write_json_atomic(out_root / "paired_token_files.json", paired_token_files)

    # Build pair_mining_summary.json (category counts, mean margins, rejection reasons)
    cat_counts = Counter(str(p["pair_category"]) for p in mined_pairs)
    margin_keys = (
        ("delta_octave_jumps", 4),
        ("delta_glitch", 6),
        ("delta_hnr", 4),
        ("delta_tier4", 4),
        ("delta_cer", 4),
        ("delta_cmd_tone", 4),
        ("delta_rank", 6),
        ("length_ratio_diff", 6),
    )

    def _agg_margins(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
        return {
            mk: _mean_or_none([r["margins"].get(mk) for r in rows], digits=dig)
            for mk, dig in margin_keys
        }

    mean_margins_by_category: dict[str, dict[str, float | None]] = {}
    for cat in PAIR_CATEGORY_WEIGHTS.keys():
        sub = [p for p in mined_pairs if p["pair_category"] == cat]
        if sub:
            mean_margins_by_category[cat] = _agg_margins(sub)

    summary = {
        "n_candidates_input": int(len(raw_candidates)),
        "n_candidates_hygiene_pass": int(len(clean_by_id)),
        "n_candidates_hygiene_rejected": int(len(raw_candidates) - len(clean_by_id)),
        "n_prompts_total": int(len(all_prompt_ids)),
        "n_prompts_with_winner": int(n_prompts_with_winner),
        "n_prompts_mined": int(len({p["prompt_id"] for p in mined_pairs})),
        "n_pairs_mined": int(len(mined_pairs)),
        "n_ear_pairs_input": int(n_ear_input),
        "n_ear_pairs_mined": int(n_ear_mined),
        "category_counts": {k: int(cat_counts.get(k, 0)) for k in PAIR_CATEGORY_WEIGHTS.keys()},
        "category_weights": dict(PAIR_CATEGORY_WEIGHTS),
        "mean_margins": _agg_margins(mined_pairs),
        "mean_margins_by_category": mean_margins_by_category,
        "hygiene_rejection_reasons": {k: int(v) for k, v in sorted(hygiene_rejections.items())},
        "winner_rejection_reasons": {k: int(v) for k, v in sorted(winner_rejections.items())},
        "loser_rejection_reasons": {k: int(v) for k, v in sorted(loser_rejections.items())},
        "prompt_rejection_reasons": {k: int(v) for k, v in sorted(prompt_rejections.items())},
        "ear_pair_rejection_reasons": {k: int(v) for k, v in sorted(ear_rejections.items())},
        "config": {
            "max_pairs_per_prompt": int(max_ppp),
            "max_trim_removed_s": float(max_trim_removed_s),
            "min_trim_kept_ratio": float(min_trim_kept_ratio),
            "max_raw_tail_drop_db": float(max_raw_tail_drop_db),
            "max_dur_diff_s": float(max_dur_diff_s),
            "max_length_ratio_diff": float(max_length_ratio_diff),
            "min_tokens": int(min_tokens),
            "max_tokens": int(max_tokens),
            "frame_rate": float(frame_rate),
            "winner_gates": {
                "max_octave_jumps": int(winner_max_octave_jumps),
                "max_pitch_glitch": float(winner_max_pitch_glitch),
                "min_hnr_db": float(winner_min_hnr_db),
                "max_cer": float(winner_max_cer),
                "max_tail_char_cer_18": float(winner_max_tail_char_cer_18),
                "max_bigram_repeat_excess": int(winner_max_bigram_repeat_excess),
            },
        },
        "out_dir": str(out_root),
        "mined_pairs_jsonl": str(mined_jsonl_p.resolve()),
        "paired_token_files_json": str(paired_tokens_p.resolve()),
        "created_utc": W2._utc_now(),
    }
    summary_p = W2.write_json_atomic(out_root / "pair_mining_summary.json", summary)
    summary["pair_mining_summary_json"] = str(summary_p.resolve())
    return summary


# ---------------------------------------------------------------------------
# 4a. Pack Deterministic Contrastive VRPO Pair Shards (.tar + .lst + manifest)
# ---------------------------------------------------------------------------
def _encode_npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr, dtype=np.int16), allow_pickle=False)
    return buf.getvalue()


def _add_deterministic_tar_member(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    ti = tarfile.TarInfo(name=name)
    ti.size = len(payload)
    ti.mtime = 0
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.mode = 0o644
    tf.addfile(ti, io.BytesIO(payload))


def pack_vrpo_pairs(
    *,
    mined_pairs_jsonl: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    tokens_dir: Path | str | Sequence[Path | str] | None = None,
    staged_refs_manifest: Path | str | None = None,
    num_shards: int = DEFAULT_NUM_PACK_SHARDS,
    min_tokens: int = DEFAULT_MIN_TOKEN_FRAMES,
    max_tokens: int = DEFAULT_MAX_TOKEN_FRAMES,
    max_length_ratio_diff: float = DEFAULT_MAX_LENGTH_RATIO_DIFF,
) -> dict[str, Any]:
    """Pack validated `(winner, loser)` pairs into balanced deterministic `vrpo_pairs_XXXX.tar` shards."""
    if int(num_shards) <= 0:
        raise ValueError(f"num_shards must be > 0, got {num_shards}")

    pair_jsonl_paths = W3R._coerce_path_list(mined_pairs_jsonl)
    if not pair_jsonl_paths:
        raise ValueError("At least one mined_pairs_jsonl path is required")
    raw_pairs: list[dict[str, Any]] = []
    for p in pair_jsonl_paths:
        if not p.is_file():
            raise FileNotFoundError(f"mined_pairs_jsonl not found: {p}")
        raw_pairs.extend(W2.load_jsonl(p))

    tokens_dirs = [p.resolve() for p in W3R._coerce_path_list(tokens_dir)]
    staged_refs = W3R._load_staged_refs(staged_refs_manifest) if staged_refs_manifest else {}

    rejections: Counter[str] = Counter()
    rejection_examples: dict[str, list[str]] = {}

    def _reject(reason: str, label: str) -> None:
        rejections[reason] += 1
        ex = rejection_examples.setdefault(reason, [])
        if len(ex) < 5:
            ex.append(label)

    kept: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()

    for idx, row in enumerate(raw_pairs):
        pair_id = str(row.get("pair_id") or "").strip()
        label = pair_id or f"row_{idx}"

        if not W3R._is_dot_free_id(pair_id):
            _reject("invalid_pair_id", label)
            continue
        if pair_id in seen_pair_ids:
            _reject("duplicate_pair_id", pair_id)
            continue

        prompt_id = str(row.get("prompt_id") or "").strip()
        if not W3R._is_dot_free_id(prompt_id):
            _reject("invalid_prompt_id", pair_id)
            continue

        ref_id = str(row.get("ref_id") or "").strip()
        if not ref_id:
            _reject("missing_ref_id", pair_id)
            continue

        winner_cand_id = str(row.get("winner_cand_id") or "").strip()
        loser_cand_id = str(row.get("loser_cand_id") or "").strip()
        if (
            not W3R._is_dot_free_id(winner_cand_id)
            or not W3R._is_dot_free_id(loser_cand_id)
            or winner_cand_id == loser_cand_id
        ):
            _reject("invalid_or_equal_cand_ids", pair_id)
            continue

        text = str(row.get("text") or row.get("toned_text") or "").strip()
        _, tone_err = _validate_pure_2cl_unicode_strict(text, label=f"pack:{pair_id}")
        if tone_err is not None:
            _reject(tone_err, pair_id)
            continue
        untoned_text = W2.strip_surface_tones(text).strip()

        category = str(row.get("pair_category") or "").strip()
        if not category:
            _reject("missing_pair_category", pair_id)
            continue
        weight = W3R._parse_float(row.get("pair_weight"))
        if weight is None:
            weight = PAIR_CATEGORY_WEIGHTS.get(category)
        if weight is None or weight <= 0.0:
            _reject("invalid_pair_weight", pair_id)
            continue

        chunk_idx = W3R._parse_int(row.get("chunk_idx"))
        w_tok_p = _resolve_token_path(row.get("winner_token_path"), winner_cand_id, tokens_dirs, chunk_idx=chunk_idx)
        l_tok_p = _resolve_token_path(row.get("loser_token_path"), loser_cand_id, tokens_dirs, chunk_idx=chunk_idx)
        if w_tok_p is None:
            _reject("missing_winner_token_npy", pair_id)
            continue
        if l_tok_p is None:
            _reject("missing_loser_token_npy", pair_id)
            continue

        w_arr, w_err = _load_and_validate_higgs_npy(w_tok_p, min_tokens=min_tokens, max_tokens=max_tokens)
        if w_err is not None or w_arr is None:
            _reject(f"winner_{w_err or 'invalid_npy'}", pair_id)
            continue
        l_arr, l_err = _load_and_validate_higgs_npy(l_tok_p, min_tokens=min_tokens, max_tokens=max_tokens)
        if l_err is not None or l_arr is None:
            _reject(f"loser_{l_err or 'invalid_npy'}", pair_id)
            continue

        if np.array_equal(w_arr, l_arr):
            _reject("identical_winner_loser_tokens", pair_id)
            continue

        w_frames = int(w_arr.shape[1])
        l_frames = int(l_arr.shape[1])
        lrd = _length_ratio_diff(w_frames, l_frames)
        if lrd > float(max_length_ratio_diff):
            _reject("length_ratio_exceeded", pair_id)
            continue

        ref_text = row.get("ref_text")
        if (not ref_text) and ref_id in staged_refs:
            spec = staged_refs[ref_id]
            rt = str(spec.get("ref_text") or spec.get("text") or "").strip()
            if not rt and spec.get("ref_txt") and Path(str(spec["ref_txt"])).is_file():
                rt = Path(str(spec["ref_txt"])).read_text(encoding="utf-8").strip()
            ref_text = rt or None

        margins = dict(row.get("margins") or {})
        margins["length_ratio_diff"] = round(lrd, 6)

        meta_json = {
            "pair_id": pair_id,
            "prompt_id": prompt_id,
            "text": text,
            "untoned_text": untoned_text,
            "language": VRPO_PAIR_LANGUAGE_CODE,
            "language_id": W2.OMNIVOICE_LANG_ID,
            "ref_id": ref_id,
            "ref_text": ref_text if ref_text else None,
            "pair_category": category,
            "pair_weight": round(float(weight), 4),
            "w_frames": int(w_frames),
            "l_frames": int(l_frames),
            "w_metrics": dict(row.get("w_metrics") or {}),
            "l_metrics": dict(row.get("l_metrics") or {}),
            "margins": margins,
            "winner_cand_id": winner_cand_id,
            "loser_cand_id": loser_cand_id,
        }
        seen_pair_ids.add(pair_id)
        kept.append(
            {
                "pair_id": pair_id,
                "pair_category": category,
                "meta": meta_json,
                "w_arr": w_arr,
                "l_arr": l_arr,
            }
        )

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "vrpo_pack_summary.json"

    if not kept:
        empty_sum = {
            "out_dir": out_root.as_posix(),
            "num_shards": 0,
            "n_pairs_input": int(len(raw_pairs)),
            "n_pairs_packed": 0,
            "n_pairs_rejected": int(len(raw_pairs)),
            "rejection_breakdown": {k: int(v) for k, v in sorted(rejections.items())},
            "rejection_examples": {k: v for k, v in sorted(rejection_examples.items())},
            "shards": [],
            "created_utc": W2._utc_now(),
        }
        W2.write_json_atomic(summary_path, empty_sum)
        raise ValueError(
            f"0/{len(raw_pairs)} mined pairs passed pack validation. Rejections: {dict(sorted(rejections.items()))}"
        )

    # Deterministic category-stratified round-robin shard assignment
    kept.sort(key=lambda item: (str(item["pair_category"]), str(item["pair_id"])))
    eff_num_shards = min(int(num_shards), len(kept))
    shard_buckets: list[list[dict[str, Any]]] = [[] for _ in range(eff_num_shards)]
    for i, item in enumerate(kept):
        shard_buckets[i % eff_num_shards].append(item)

    lst_lines: list[str] = []
    manifest_rows: list[dict[str, Any]] = []
    shard_records: list[dict[str, Any]] = []
    total_w_frames = 0
    total_l_frames = 0

    for shard_idx, bucket in enumerate(shard_buckets):
        # Deterministic ordering within each shard by pair_id
        bucket.sort(key=lambda item: str(item["pair_id"]))
        shard_name = f"vrpo_pairs_{shard_idx:04d}.tar"
        tar_path = (out_root / shard_name).resolve()
        tmp_tar = tar_path.with_name(f"{tar_path.name}.tmp.{os.getpid()}")

        shard_w_frames = 0
        shard_l_frames = 0
        shard_cats: Counter[str] = Counter()

        with tarfile.open(tmp_tar, mode="w") as tf:
            for item in bucket:
                pid = str(item["pair_id"])
                meta = item["meta"]
                meta_bytes = json.dumps(
                    W2._json_safe(meta),
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                ).encode("utf-8")
                w_bytes = _encode_npy_bytes(item["w_arr"])
                l_bytes = _encode_npy_bytes(item["l_arr"])

                _add_deterministic_tar_member(tf, f"{pid}.json", meta_bytes)
                _add_deterministic_tar_member(tf, f"{pid}.w.npy", w_bytes)
                _add_deterministic_tar_member(tf, f"{pid}.l.npy", l_bytes)

                shard_w_frames += int(meta["w_frames"])
                shard_l_frames += int(meta["l_frames"])
                shard_cats[str(meta["pair_category"])] += 1
                manifest_rows.append(
                    {
                        **meta,
                        "shard_idx": int(shard_idx),
                        "shard_name": shard_name,
                        "shard_path": tar_path.as_posix(),
                    }
                )

        os.replace(tmp_tar, tar_path)
        lst_lines.append(tar_path.as_posix())
        shard_records.append(
            {
                "shard_idx": int(shard_idx),
                "shard_name": shard_name,
                "tar_path": tar_path.as_posix(),
                "sha256": W3R._sha256_file(tar_path),
                "n_pairs": int(len(bucket)),
                "w_frames_total": int(shard_w_frames),
                "l_frames_total": int(shard_l_frames),
                "category_counts": {k: int(v) for k, v in sorted(shard_cats.items())},
            }
        )
        total_w_frames += shard_w_frames
        total_l_frames += shard_l_frames

    pairs_manifest_path = (out_root / "pairs_manifest.jsonl").resolve()
    W2.write_jsonl_atomic(pairs_manifest_path, manifest_rows)

    vrpo_pairs_lst_path = (out_root / "vrpo_pairs.lst").resolve()
    W2.write_text_atomic(vrpo_pairs_lst_path, "\n".join(lst_lines) + "\n")

    all_cats = Counter(str(item["pair_category"]) for item in kept)
    summary = {
        "out_dir": out_root.as_posix(),
        "num_shards": int(eff_num_shards),
        "n_pairs_input": int(len(raw_pairs)),
        "n_pairs_packed": int(len(kept)),
        "n_pairs_rejected": int(len(raw_pairs) - len(kept)),
        "rejection_breakdown": {k: int(v) for k, v in sorted(rejections.items())},
        "rejection_examples": {k: v for k, v in sorted(rejection_examples.items())},
        "category_counts": {k: int(v) for k, v in sorted(all_cats.items())},
        "w_frames_total": int(total_w_frames),
        "l_frames_total": int(total_l_frames),
        "mean_w_frames": round(total_w_frames / float(len(kept)), 2),
        "mean_l_frames": round(total_l_frames / float(len(kept)), 2),
        "pairs_manifest_jsonl": pairs_manifest_path.as_posix(),
        "pairs_manifest_sha256": W3R._sha256_file(pairs_manifest_path),
        "vrpo_pairs_lst": vrpo_pairs_lst_path.as_posix(),
        "vrpo_pairs_lst_sha256": W3R._sha256_file(vrpo_pairs_lst_path),
        "shards": shard_records,
        "created_utc": W2._utc_now(),
    }
    W2.write_json_atomic(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# 4b. Independent VRPO Pair Shard Verifier (SHA-256 + Schema + 4-Layer Anti-Leakage)
# ---------------------------------------------------------------------------
def _build_4layer_exclusion_index(
    *,
    eval30_json: Path | str | Sequence[Path | str] | None = None,
    eval220_tsv: Path | str | None = None,
    cf40_json: Path | str | Sequence[Path | str] | None = None,
    val_jsonl: Path | str | Sequence[Path | str] | None = None,
    waxal_test_parquet: Path | str | None = None,
    staged_refs_manifest: Path | str | None = None,
    exclude_prompts_jsonl: Path | str | Sequence[Path | str] | None = None,
    extra_exclude_ids: Sequence[str] | str = W3R.DEFAULT_EXTRA_EXCLUDE_IDS,
) -> tuple[EX.ExclusionIndex, set[str]]:
    """Build 4-layer anti-leakage `ExclusionIndex` and ID blocklist for independent verification."""
    excl_idx = EX.ExclusionIndex(min_sentence_chars=25)
    excl_ids: set[str] = set(W3R._coerce_id_set(extra_exclude_ids))

    for i, ep in enumerate(W3R._coerce_path_list(eval30_json)):
        src = "eval30" if i == 0 else f"eval30_{i}"
        excl_idx.add_source(src, W3R._load_all_exclusion_texts(ep, include_cf_sides=False), min_sentence_chars=25)

    if eval220_tsv is not None:
        excl_idx.add_source(
            "eval220",
            W3R._load_all_exclusion_texts(eval220_tsv, include_cf_sides=False),
            min_sentence_chars=25,
        )

    if waxal_test_parquet is not None:
        excl_idx.add_source(
            "waxal_test",
            W3R._load_all_exclusion_texts(waxal_test_parquet, include_cf_sides=False),
            min_sentence_chars=25,
        )

    cf_texts: list[str] = []
    for cp in W3R._coerce_path_list(cf40_json):
        cf_texts.extend(W3R._load_all_exclusion_texts(cp, include_cf_sides=True))
    if cf_texts:
        excl_idx.add_source("cf40", cf_texts, min_sentence_chars=15)

    val_paths = W3R._coerce_path_list(val_jsonl)
    if val_paths:
        val_texts: list[str] = []
        for vp in val_paths:
            val_texts.extend(W3R._load_all_exclusion_texts(vp, include_cf_sides=False))
        excl_idx.add_source("waxal_val", val_texts, min_sentence_chars=25)
        excl_ids.update(_extract_ids_from_jsonl_files(val_paths))

    excl_prompt_paths = W3R._coerce_path_list(exclude_prompts_jsonl)
    if excl_prompt_paths:
        ep_texts: list[str] = []
        for epp in excl_prompt_paths:
            ep_texts.extend(W3R._load_all_exclusion_texts(epp, include_cf_sides=False))
        excl_idx.add_source("exclude_prompts", ep_texts, min_sentence_chars=25)
        excl_ids.update(_extract_ids_from_jsonl_files(excl_prompt_paths))

    if staged_refs_manifest is not None:
        staged_refs = W3R._load_staged_refs(staged_refs_manifest)
        ref_texts: list[str] = []
        for rid, spec in staged_refs.items():
            excl_ids.add(rid)
            utt_id = str(spec.get("utt_id") or "").strip()
            if utt_id:
                excl_ids.add(utt_id)
            rt = str(spec.get("ref_text") or spec.get("text") or "").strip()
            if not rt and spec.get("ref_txt") and Path(str(spec["ref_txt"])).is_file():
                rt = Path(str(spec["ref_txt"])).read_text(encoding="utf-8").strip()
            if rt:
                ref_texts.append(W2.strip_surface_tones(rt))
        if ref_texts:
            excl_idx.add_source("staged_refs", ref_texts, min_sentence_chars=15)

    return excl_idx, excl_ids


def _resolve_shard_tar_path(raw_path: str, pack_root: Path, shard_name: str | None = None) -> Path:
    """Resolve shard `.tar` path, preferring `pack_root / shard_name` so copied packs verify locally."""
    cand = Path(raw_path)
    by_name = pack_root / (shard_name or cand.name)
    if by_name.is_file():
        return by_name.resolve()
    if cand.is_file():
        return cand.resolve()
    return by_name


def verify_vrpo_pairs(
    *,
    pack_dir: Path | str | None = None,
    summary_json: Path | str | None = None,
    eval30_json: Path | str | Sequence[Path | str] | None = None,
    eval220_tsv: Path | str | None = None,
    cf40_json: Path | str | Sequence[Path | str] | None = None,
    val_jsonl: Path | str | Sequence[Path | str] | None = None,
    waxal_test_parquet: Path | str | None = None,
    staged_refs_manifest: Path | str | None = None,
    exclude_prompts_jsonl: Path | str | Sequence[Path | str] | None = None,
    extra_exclude_ids: Sequence[str] | str = W3R.DEFAULT_EXTRA_EXCLUDE_IDS,
    min_tokens: int = DEFAULT_MIN_TOKEN_FRAMES,
    max_tokens: int = DEFAULT_MAX_TOKEN_FRAMES,
    max_length_ratio_diff: float = DEFAULT_MAX_LENGTH_RATIO_DIFF,
    out_json: Path | str | None = None,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Independently audit packed VRPO `.tar` shards, SHA-256s, token integrity, and 4-layer anti-leakage."""
    if pack_dir is None and summary_json is None:
        raise ValueError("Provide at least one of pack_dir or summary_json")

    sum_p = Path(summary_json).resolve() if summary_json is not None else (Path(pack_dir).resolve() / "vrpo_pack_summary.json")
    pack_root = Path(pack_dir).resolve() if pack_dir is not None else sum_p.parent

    errors: list[str] = []
    max_errors_stored = 200
    total_error_count = 0

    def _err(msg: str) -> None:
        nonlocal total_error_count
        total_error_count += 1
        if len(errors) < max_errors_stored:
            errors.append(msg)

    excl_idx, excl_ids = _build_4layer_exclusion_index(
        eval30_json=eval30_json,
        eval220_tsv=eval220_tsv,
        cf40_json=cf40_json,
        val_jsonl=val_jsonl,
        waxal_test_parquet=waxal_test_parquet,
        staged_refs_manifest=staged_refs_manifest,
        exclude_prompts_jsonl=exclude_prompts_jsonl,
        extra_exclude_ids=extra_exclude_ids,
    )

    if not sum_p.is_file():
        _err(f"vrpo_pack_summary.json not found: {sum_p}")
        summary_doc: dict[str, Any] = {}
    else:
        try:
            summary_doc = json.loads(sum_p.read_text(encoding="utf-8"))
        except Exception as exc:
            _err(f"Failed to parse vrpo_pack_summary.json: {exc}")
            summary_doc = {}

    shards_meta = list(summary_doc.get("shards") or [])
    if not shards_meta:
        _err("No shards recorded in vrpo_pack_summary.json")

    # Verify vrpo_pairs.lst
    lst_p = pack_root / "vrpo_pairs.lst"
    if not lst_p.is_file() and summary_doc.get("vrpo_pairs_lst"):
        lst_p = Path(str(summary_doc["vrpo_pairs_lst"]))
    lst_names: list[str] = []
    if not lst_p.is_file():
        _err(f"vrpo_pairs.lst not found: {lst_p}")
    else:
        if summary_doc.get("vrpo_pairs_lst_sha256"):
            actual_lst_sha = W3R._sha256_file(lst_p)
            if actual_lst_sha != summary_doc["vrpo_pairs_lst_sha256"]:
                _err(
                    f"vrpo_pairs.lst SHA-256 mismatch: expected {summary_doc['vrpo_pairs_lst_sha256']}, "
                    f"got {actual_lst_sha}"
                )
        for line in lst_p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                lst_names.append(Path(s.split()[0]).name)

    summary_names = [str(sh.get("shard_name") or Path(str(sh.get("tar_path") or "")).name) for sh in shards_meta]
    if lst_names and summary_names and lst_names != summary_names:
        _err(f"vrpo_pairs.lst shards {lst_names} != summary shards {summary_names}")

    # Verify pairs_manifest.jsonl
    manifest_p = pack_root / "pairs_manifest.jsonl"
    if not manifest_p.is_file() and summary_doc.get("pairs_manifest_jsonl"):
        manifest_p = Path(str(summary_doc["pairs_manifest_jsonl"]))
    manifest_ids: list[str] = []
    if not manifest_p.is_file():
        _err(f"pairs_manifest.jsonl not found: {manifest_p}")
    else:
        if summary_doc.get("pairs_manifest_sha256"):
            actual_man_sha = W3R._sha256_file(manifest_p)
            if actual_man_sha != summary_doc["pairs_manifest_sha256"]:
                _err(
                    f"pairs_manifest.jsonl SHA-256 mismatch: expected {summary_doc['pairs_manifest_sha256']}, "
                    f"got {actual_man_sha}"
                )
        try:
            for mrow in W2.load_jsonl(manifest_p):
                manifest_ids.append(str(mrow.get("pair_id") or ""))
        except Exception as exc:
            _err(f"Failed reading pairs_manifest.jsonl: {exc}")

    global_pair_ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    per_shard_report: list[dict[str, Any]] = []
    total_pairs_verified = 0

    for sh in shards_meta:
        shard_name = str(sh.get("shard_name") or Path(str(sh.get("tar_path") or "")).name)
        tar_p = _resolve_shard_tar_path(str(sh.get("tar_path") or ""), pack_root, shard_name=shard_name)
        tag = f"shard[{shard_name}]"

        if not tar_p.is_file():
            _err(f"{tag}: missing tar file {tar_p}")
            continue

        expected_sha = str(sh.get("sha256") or "")
        actual_sha = W3R._sha256_file(tar_p)
        if not expected_sha:
            _err(f"{tag}: missing sha256 in vrpo_pack_summary.json")
        elif actual_sha != expected_sha:
            _err(f"{tag}: SHA-256 mismatch (expected {expected_sha}, got {actual_sha})")

        members_by_pair: dict[str, dict[str, bytes]] = {}
        seen_member_names: set[str] = set()
        try:
            with tarfile.open(tar_p, mode="r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    mname = member.name
                    if mname in seen_member_names:
                        _err(f"{tag}: duplicate tar member {mname!r}")
                        continue
                    seen_member_names.add(mname)

                    if mname.endswith(".w.npy"):
                        pid = mname[:-6]
                        slot_kind = "w"
                    elif mname.endswith(".l.npy"):
                        pid = mname[:-6]
                        slot_kind = "l"
                    elif mname.endswith(".json"):
                        pid = mname[:-5]
                        slot_kind = "json"
                    else:
                        _err(f"{tag}: unexpected tar member {mname!r}")
                        continue

                    if not W3R._is_dot_free_id(pid):
                        _err(f"{tag}: pair_id not dot-free in member {mname!r}")
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        _err(f"{tag}[{pid}]: unreadable member {mname!r}")
                        continue
                    members_by_pair.setdefault(pid, {})[slot_kind] = fh.read()
        except Exception as exc:
            _err(f"{tag}: failed reading tar archive {tar_p}: {exc}")
            continue

        exp_n = W3R._parse_int(sh.get("n_pairs"))
        if exp_n is not None and len(members_by_pair) != exp_n:
            _err(f"{tag}: pair count {len(members_by_pair)} != summary n_pairs {exp_n}")

        shard_ok_pairs = 0
        for pid in sorted(members_by_pair.keys()):
            if pid in global_pair_ids:
                _err(f"{tag}[{pid}]: duplicate pair_id across shards")
                continue
            global_pair_ids.add(pid)

            parts = members_by_pair[pid]
            missing_parts = [k for k in ("json", "w", "l") if k not in parts]
            if missing_parts:
                _err(f"{tag}[{pid}]: missing required tar member(s): {missing_parts}")
                continue

            # 1. Parse and check JSON metadata
            try:
                meta = json.loads(parts["json"].decode("utf-8"))
            except Exception as exc:
                _err(f"{tag}[{pid}]: invalid JSON metadata: {exc}")
                continue
            if not isinstance(meta, Mapping):
                _err(f"{tag}[{pid}]: JSON metadata is not an object")
                continue

            missing_keys = [k for k in VRPO_PAIR_REQUIRED_JSON_KEYS if k not in meta]
            if missing_keys:
                _err(f"{tag}[{pid}]: missing required JSON keys: {missing_keys}")
                continue
            if str(meta.get("pair_id")) != pid:
                _err(f"{tag}[{pid}]: meta.pair_id {meta.get('pair_id')!r} != {pid!r}")
            if str(meta.get("language")) != VRPO_PAIR_LANGUAGE_CODE:
                _err(f"{tag}[{pid}]: meta.language {meta.get('language')!r} != {VRPO_PAIR_LANGUAGE_CODE!r}")
            if not meta.get("winner_cand_id") or not meta.get("loser_cand_id") or meta["winner_cand_id"] == meta["loser_cand_id"]:
                _err(f"{tag}[{pid}]: winner_cand_id and loser_cand_id must be distinct non-empty IDs")
            pw = W3R._parse_float(meta.get("pair_weight"))
            if pw is None or pw <= 0.0:
                _err(f"{tag}[{pid}]: invalid pair_weight {meta.get('pair_weight')!r}")

            # 2. Validate pure 2-class Unicode + zero downstep
            text = str(meta.get("text") or "")
            _, tone_err = _validate_pure_2cl_unicode_strict(text, label=f"{tag}[{pid}]")
            if tone_err is not None:
                _err(f"{tag}[{pid}]: text failed pure 2-class Unicode check ({tone_err})")
            untoned = W2.strip_surface_tones(text).strip()
            if str(meta.get("untoned_text") or "").strip() != untoned:
                _err(f"{tag}[{pid}]: untoned_text mismatch with stripped text")

            # 3. 4-layer anti-leakage check
            if not EX.is_latin_text(untoned):
                _err(f"{tag}[{pid}]: non-Latin text")
            if EX.is_fante_utterance(untoned):
                _err(f"{tag}[{pid}]: Fante dialect leakage detected")
            leak_hit = excl_idx.check(untoned)
            if leak_hit is not None:
                _err(
                    f"{tag}[{pid}]: anti-leakage violation ({leak_hit['match_type']}) against "
                    f"{leak_hit['sources']}"
                )
            for id_field in ("prompt_id", "winner_cand_id", "loser_cand_id"):
                hit_id = W3R._id_matches_excluded(str(meta.get(id_field) or ""), excl_ids)
                if hit_id is not None:
                    _err(f"{tag}[{pid}]: {id_field}={meta.get(id_field)!r} matched excluded ID {hit_id!r}")

            # 4. Validate winner & loser (8, T) int16 arrays in [0, 1023] + w != l + length-ratio guard
            try:
                w_arr = np.load(io.BytesIO(parts["w"]), allow_pickle=False)
            except Exception as exc:
                _err(f"{tag}[{pid}]: corrupt .w.npy payload: {exc}")
                continue
            try:
                l_arr = np.load(io.BytesIO(parts["l"]), allow_pickle=False)
            except Exception as exc:
                _err(f"{tag}[{pid}]: corrupt .l.npy payload: {exc}")
                continue

            w_clean, w_err = _validate_higgs_array(w_arr, min_tokens=min_tokens, max_tokens=max_tokens)
            if w_err is not None or w_clean is None:
                _err(f"{tag}[{pid}]: .w.npy invalid ({w_err})")
                continue
            l_clean, l_err = _validate_higgs_array(l_arr, min_tokens=min_tokens, max_tokens=max_tokens)
            if l_err is not None or l_clean is None:
                _err(f"{tag}[{pid}]: .l.npy invalid ({l_err})")
                continue

            w_t = int(w_clean.shape[1])
            l_t = int(l_clean.shape[1])
            if W3R._parse_int(meta.get("w_frames")) != w_t:
                _err(f"{tag}[{pid}]: meta.w_frames={meta.get('w_frames')} != .w.npy T={w_t}")
            if W3R._parse_int(meta.get("l_frames")) != l_t:
                _err(f"{tag}[{pid}]: meta.l_frames={meta.get('l_frames')} != .l.npy T={l_t}")
            if np.array_equal(w_clean, l_clean):
                _err(f"{tag}[{pid}]: winner and loser token arrays are identical")
            lrd = _length_ratio_diff(w_t, l_t)
            if lrd > float(max_length_ratio_diff):
                _err(
                    f"{tag}[{pid}]: length_ratio_diff={lrd:.4f} > max_length_ratio_diff={max_length_ratio_diff:.4f} "
                    f"(w={w_t}, l={l_t})"
                )

            category_counts[str(meta.get("pair_category") or "unknown")] += 1
            shard_ok_pairs += 1
            total_pairs_verified += 1

        per_shard_report.append(
            {
                "shard_name": shard_name,
                "tar_path": tar_p.as_posix(),
                "sha256": actual_sha,
                "sha256_ok": bool(expected_sha and actual_sha == expected_sha),
                "n_pairs": int(len(members_by_pair)),
                "n_pairs_verified": int(shard_ok_pairs),
            }
        )

    if manifest_ids and set(manifest_ids) != global_pair_ids:
        only_man = sorted(set(manifest_ids) - global_pair_ids)[:5]
        only_tar = sorted(global_pair_ids - set(manifest_ids))[:5]
        _err(
            f"pairs_manifest.jsonl pair_ids ({len(manifest_ids)}) != tar pair_ids ({len(global_pair_ids)}); "
            f"only_manifest={only_man}, only_tar={only_tar}"
        )

    report = {
        "ok": bool(total_error_count == 0 and total_pairs_verified > 0),
        "pack_dir": pack_root.as_posix(),
        "summary_json": sum_p.as_posix(),
        "n_shards": int(len(shards_meta)),
        "n_pairs_verified": int(total_pairs_verified),
        "n_unique_pair_ids": int(len(global_pair_ids)),
        "category_counts": {k: int(v) for k, v in sorted(category_counts.items())},
        "exclusion_sources": excl_idx.source_counts,
        "error_count": int(total_error_count),
        "errors": errors,
        "per_shard": per_shard_report,
        "verified_utc": W2._utc_now(),
    }
    if out_json is not None:
        W2.write_json_atomic(out_json, report)
    if raise_on_error and not report["ok"]:
        raise AssertionError(f"VRPO pair verification FAILED ({total_error_count} errors): {errors[:5]}")
    return report


# ---------------------------------------------------------------------------
# 5. Summarize Stage 3.2 Contrastive VRPO Results (Reuses wave3_score_batch)
# ---------------------------------------------------------------------------
def compute_per_clip_csv_diagnostics(per_clip_csv: Path | str) -> dict[str, Any]:
    """Compute `fante_6`, `clean_ear_6`, and per-clip Tier-4 / octave-jump breakdown from Eval-30 CSV."""
    p = Path(per_clip_csv)
    if not p.is_file():
        raise FileNotFoundError(f"per_clip_csv not found: {p}")
    with open(p, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    ok_rows = [r for r in rows if not str(r.get("error") or "").strip()]
    n_ok = len(ok_rows)

    fante_baccs: list[float] = []
    clean_ear_baccs: list[float] = []
    asante_baccs: list[float] = []
    axis_pass_counts: dict[str, int] = {col: 0 for col in TIER4_PER_CLIP_PASS_COLS}
    t4_all_pass = 0
    t4_hist: Counter[int] = Counter()
    oct_total = 0
    oct_affected = 0
    oct_zero = 0

    for r in ok_rows:
        k_val = W3R._parse_int(r.get("k"))
        is_fante = W3R._parse_bool(r.get("is_fante"))
        if is_fante is None and k_val is not None:
            is_fante = k_val in FANTE_6_KS
        is_clean_ear = W3R._parse_bool(r.get("is_clean_ear_test"))
        if is_clean_ear is None and k_val is not None:
            is_clean_ear = k_val in CLEAN_EAR_6_KS

        bacc = W3R._parse_float(r.get("tone_bacc_2class"))
        if bacc is not None:
            if is_fante:
                fante_baccs.append(bacc)
            else:
                asante_baccs.append(bacc)
            if is_clean_ear:
                clean_ear_baccs.append(bacc)

        passed_this = 0
        for col in TIER4_PER_CLIP_PASS_COLS:
            flag = W3R._parse_bool(r.get(col))
            if flag is True:
                axis_pass_counts[col] += 1
                passed_this += 1

        t4_cnt = W3R._parse_int(r.get("tier4_pass_count"))
        if t4_cnt is None:
            t4_cnt = passed_this
        t4_hist[int(t4_cnt)] += 1

        all_flag = W3R._parse_bool(r.get("tier4_all_pass"))
        if all_flag is True or (all_flag is None and t4_cnt == len(TIER4_PER_CLIP_PASS_COLS)):
            t4_all_pass += 1

        oct_cnt = W3R._parse_int(r.get("octave_jump_count")) or 0
        oct_total += int(oct_cnt)
        if oct_cnt > 0:
            oct_affected += 1
        else:
            oct_zero += 1

    axis_breakdown = {
        col: {
            "passed": int(axis_pass_counts[col]),
            "total": int(n_ok),
            "rate": round(axis_pass_counts[col] / float(max(1, n_ok)), 4) if n_ok > 0 else None,
        }
        for col in TIER4_PER_CLIP_PASS_COLS
    }
    return {
        "per_clip_csv": str(p.resolve()),
        "n_clips_ok": int(n_ok),
        "fante_6_tone_bacc_2class": round(float(np.mean(fante_baccs)), 4) if fante_baccs else None,
        "fante_6_n": int(len(fante_baccs)),
        "asante_24_tone_bacc_2class": round(float(np.mean(asante_baccs)), 4) if asante_baccs else None,
        "clean_ear_6_tone_bacc_2class": round(float(np.mean(clean_ear_baccs)), 4) if clean_ear_baccs else None,
        "tier4_all_pass_count": int(t4_all_pass),
        "tier4_all_pass_rate": round(t4_all_pass / float(max(1, n_ok)), 4) if n_ok > 0 else None,
        "tier4_axis_pass": axis_breakdown,
        "tier4_pass_count_hist": {str(k): int(v) for k, v in sorted(t4_hist.items())},
        "octave_jump_total": int(oct_total),
        "octave_jump_clips_affected": int(oct_affected),
        "octave_jump_zero_clips": int(oct_zero),
    }


def _extract_step32_arm_metrics(
    W3S: Any,
    eval_doc: Mapping[str, Any] | None,
    cf40_doc: Mapping[str, Any] | None = None,
    *,
    per_clip_csv: Path | str | None = None,
    label: str = "",
    prefer_key: str = "single_take",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Reuse `W3S._extract_step31_arm_metrics` and augment with `fante_6`, `clean_ear_6`, and Tier-4 breakdown."""
    base = W3S._extract_step31_arm_metrics(eval_doc, cf40_doc, label=label, prefer_key=prefer_key)
    if base is None and per_clip_csv is None:
        return None, None
    metrics = dict(base) if base is not None else {"label": label}

    # Check if eval_doc already has fante_6 / clean_ear_6 / wer_pct
    ev_src: Mapping[str, Any] = eval_doc or {}
    if "support_gate" in ev_src and isinstance(ev_src["support_gate"], Mapping):
        sg = ev_src["support_gate"]
        ev_src = sg.get(prefer_key) or sg.get("single_take") or sg.get("ref_free_bo8") or {}
    elif "overall" in ev_src and isinstance(ev_src["overall"], Mapping):
        ev_src = {**ev_src["overall"], "slices": ev_src.get("slices")}

    slices = ev_src.get("slices") if isinstance(ev_src.get("slices"), Mapping) else {}

    def _slice_bacc(slice_name: str, direct_key: str) -> float | None:
        v = W3R._parse_float(ev_src.get(direct_key))
        if v is not None:
            return v
        sdoc = slices.get(slice_name) if isinstance(slices.get(slice_name), Mapping) else {}
        v = W3R._parse_float(sdoc.get("tone_bacc_2class"))
        if v is None:
            v = W3R._parse_float(sdoc.get("tone_bacc_2class_mean"))
        return v

    metrics["fante_6_tone_bacc_2class"] = _slice_bacc("fante_6", "fante_6_tone_bacc_2class")
    metrics["clean_ear_6_tone_bacc_2class"] = _slice_bacc("clean_ear_6", "clean_ear_6_tone_bacc_2class")
    metrics["wer_pct"] = W3R._parse_float(ev_src.get("wer_pct"))

    breakdown: dict[str, Any] | None = None
    if per_clip_csv is not None and Path(per_clip_csv).is_file():
        breakdown = compute_per_clip_csv_diagnostics(per_clip_csv)
        if metrics.get("fante_6_tone_bacc_2class") is None:
            metrics["fante_6_tone_bacc_2class"] = breakdown["fante_6_tone_bacc_2class"]
        if metrics.get("asante_24_tone_bacc_2class") is None:
            metrics["asante_24_tone_bacc_2class"] = breakdown["asante_24_tone_bacc_2class"]
        if metrics.get("clean_ear_6_tone_bacc_2class") is None:
            metrics["clean_ear_6_tone_bacc_2class"] = breakdown["clean_ear_6_tone_bacc_2class"]
        if metrics.get("octave_jump_total") is None:
            metrics["octave_jump_total"] = breakdown["octave_jump_total"]
        if metrics.get("tier4_clip_all_pass_rate") is None:
            metrics["tier4_clip_all_pass_rate"] = breakdown["tier4_all_pass_rate"]

    return metrics, breakdown


def summarize_step32_results(
    *,
    arm_d_s300: Mapping[str, Any] | None = None,
    step30_ref_free_bo8: Mapping[str, Any] | None = None,
    raft_s200: Mapping[str, Any] | None = None,
    raft_soup: Mapping[str, Any] | None = None,
    vrpo_s100: Mapping[str, Any] | None = None,
    vrpo_s200: Mapping[str, Any] | None = None,
    vrpo_s300: Mapping[str, Any] | None = None,
    vrpo_soup_raft: Mapping[str, Any] | None = None,
    vrpo_soup_armd: Mapping[str, Any] | None = None,
    per_clip_csvs: Mapping[str, Path | str | None] | None = None,
    pair_mining_summary: Mapping[str, Any] | None = None,
    gates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Stage 3.2 VRPO arms vs baselines on all 11/11 gates + per-clip Tier-4 breakdown."""
    W3S = _get_wave3_score_batch()
    eff_gates = dict(W3S.STEP31_PROMOTION_GATES)
    if gates:
        eff_gates.update(gates)

    csv_map = dict(per_clip_csvs or {})
    arms: dict[str, dict[str, Any]] = {}
    tier4_breakdowns: dict[str, dict[str, Any]] = {}

    default_step30 = {
        **W3S.STEP30_REF_FREE_BO8_BASELINE,
        "fante_6_tone_bacc_2class": 0.6480,
        "clean_ear_6_tone_bacc_2class": 0.8076,
    }

    baseline_specs = (
        ("arm_d_s300", arm_d_s300 or W3S.ARM_D_S300_BASELINE, "Arm D s300", "single_take"),
        ("step30_ref_free_bo8", step30_ref_free_bo8 or default_step30, "Step 3.0 Ref-Free Bo8", "ref_free_bo8"),
        ("raft_s200", raft_s200 or RAFT_S200_BASELINE, "Stage 3.1b RAFT s200", "single_take"),
        ("raft_soup", raft_soup or RAFT_SOUP_BASELINE, "Stage 3.1b RAFT Soup", "single_take"),
    )
    for name, raw_doc, lbl, pref_key in baseline_specs:
        m, bd = _extract_step32_arm_metrics(
            W3S,
            raw_doc,
            per_clip_csv=csv_map.get(name),
            label=lbl,
            prefer_key=pref_key,
        )
        if m is not None:
            arms[name] = m
        if bd is not None:
            tier4_breakdowns[name] = bd

    candidate_names: list[str] = []
    candidate_specs = (
        ("vrpo_s100", vrpo_s100, "Stage 3.2 VRPO s100"),
        ("vrpo_s200", vrpo_s200, "Stage 3.2 VRPO s200"),
        ("vrpo_s300", vrpo_s300, "Stage 3.2 VRPO s300"),
        ("vrpo_soup_raft", vrpo_soup_raft, "Stage 3.2 VRPO Soup (RAFT)"),
        ("vrpo_soup_armd", vrpo_soup_armd, "Stage 3.2 VRPO Soup (Arm D)"),
    )
    for name, raw_doc, lbl in candidate_specs:
        if raw_doc is not None or csv_map.get(name) is not None:
            m, bd = _extract_step32_arm_metrics(
                W3S,
                raw_doc,
                per_clip_csv=csv_map.get(name),
                label=lbl,
                prefer_key="single_take",
            )
            if m is not None:
                arms[name] = m
                candidate_names.append(name)
            if bd is not None:
                tier4_breakdowns[name] = bd

    baseline_set = set(STEP32_BASELINE_ARM_ORDER)
    gate_evals = {
        name: W3S.evaluate_step31_promotion_gates(
            m,
            gates=eff_gates,
            treat_missing_as_na=(name in baseline_set),
        )
        for name, m in arms.items()
    }

    def _cand_rank_key(name: str) -> tuple[int, int, float]:
        ge = gate_evals[name]
        m = arms[name]
        bacc = W3R._parse_float(m.get("tone_bacc_2class")) or 0.0
        ur = W3R._parse_float(m.get("unit_r")) or 0.0
        cer = W3R._parse_float(m.get("cer_pct"))
        glitch = W3R._parse_float(m.get("pitch_glitch_rate"))
        oct_j = W3R._parse_float(m.get("octave_jump_total"))
        cer_pen = 0.01 * cer if cer is not None else 1.0
        glitch_pen = 10.0 * glitch if glitch is not None else 0.1
        oct_pen = 0.002 * oct_j if oct_j is not None else 0.1
        return (1 if ge["all_pass"] else 0, int(ge["n_passed"]), float(bacc + 0.5 * ur - cer_pen - glitch_pen - oct_pen))

    passing_cands = [n for n in candidate_names if gate_evals[n]["all_pass"]]
    promoted_arm = max(passing_cands, key=_cand_rank_key) if passing_cands else None
    best_candidate_arm = max(candidate_names, key=_cand_rank_key) if candidate_names else None

    raft_m = arms.get("raft_s200") or RAFT_S200_BASELINE
    raft_n_passed = int(gate_evals["raft_s200"]["n_passed"]) if "raft_s200" in gate_evals else 3

    if promoted_arm is not None:
        verdict = "PROMOTE"
        ge_p = gate_evals[promoted_arm]
        recommendation = (
            f"Promote `{promoted_arm}` as the new Stage 3.2 single-take checkpoint (clears all "
            f"{ge_p['n_passed']}/{ge_p['n_total']} promotion gates over `raft_s200`). "
            "Proceed to Amos blind ear-check on the 7 matched clips."
        )
    elif best_candidate_arm is not None:
        bm = arms[best_candidate_arm]
        ge_b = gate_evals[best_candidate_arm]
        b_glitch = W3R._parse_float(bm.get("pitch_glitch_rate"))
        r_glitch = W3R._parse_float(raft_m.get("pitch_glitch_rate"))
        b_oct = W3R._parse_float(bm.get("octave_jump_total"))
        r_oct = W3R._parse_float(raft_m.get("octave_jump_total"))
        b_bacc = W3R._parse_float(bm.get("tone_bacc_2class"))
        r_bacc = W3R._parse_float(raft_m.get("tone_bacc_2class"))
        b_as24 = W3R._parse_float(bm.get("asante_24_tone_bacc_2class"))
        b_cer = W3R._parse_float(bm.get("cer_pct"))
        r_cer = W3R._parse_float(raft_m.get("cer_pct"))

        more_gates = int(ge_b["n_passed"]) > raft_n_passed
        cleaner_acoustics = bool(
            b_glitch is not None
            and r_glitch is not None
            and b_glitch < r_glitch
            and b_oct is not None
            and r_oct is not None
            and b_oct < r_oct
            and (b_as24 is None or b_as24 >= 0.715)
            and (b_cer is None or b_cer <= 9.5)
        )
        better_tone_or_cer = bool(
            ((b_bacc is not None and r_bacc is not None and b_bacc > r_bacc)
             or (b_cer is not None and r_cer is not None and b_cer < r_cer))
            and (b_oct is None or r_oct is None or b_oct <= r_oct)
            and (b_glitch is None or r_glitch is None or b_glitch <= r_glitch)
        )
        improved = bool(more_gates or cleaner_acoustics or better_tone_or_cer)
        verdict = "PARTIAL_IMPROVEMENT" if improved else "HOLD_RAFT_S200"
        failed_str = ", ".join(ge_b["failed_gates"])
        if verdict == "PARTIAL_IMPROVEMENT":
            recommendation = (
                f"Best Stage 3.2 candidate `{best_candidate_arm}` passed {ge_b['n_passed']}/{ge_b['n_total']} gates "
                f"(vs `raft_s200` {raft_n_passed}/{ge_b['n_total']}; failed: {failed_str}). "
                "Review per-clip Tier-4 / octave-jump gains and Amos ear-checks before promoting or iterating."
            )
        else:
            recommendation = (
                f"Hold `raft_s200`: best Stage 3.2 candidate `{best_candidate_arm}` passed "
                f"{ge_b['n_passed']}/{ge_b['n_total']} gates (failed: {failed_str}) without improving cleanly "
                "over `raft_s200`."
            )
    else:
        verdict = "HOLD_RAFT_S200"
        recommendation = "No Stage 3.2 candidate summaries provided; hold `raft_s200`."

    delta_cols = (
        ("tone_bacc_2class", 4),
        ("asante_24_tone_bacc_2class", 4),
        ("fante_6_tone_bacc_2class", 4),
        ("unit_r", 4),
        ("cer_pct", 4),
        ("tier4_clip_all_pass_rate", 4),
        ("pitch_glitch_rate", 6),
        ("hnr_db", 4),
        ("octave_jump_total", 0),
        ("cf40_flip_accuracy", 4),
    )

    def _deltas_vs(ref_m: Mapping[str, Any] | None, cand_m: Mapping[str, Any]) -> dict[str, Any]:
        if not ref_m:
            return {}
        out_d: dict[str, Any] = {}
        for col, dig in delta_cols:
            rv = W3R._parse_float(ref_m.get(col))
            cv = W3R._parse_float(cand_m.get(col))
            if rv is not None and cv is not None:
                out_d[f"delta_{col}"] = int(round(cv - rv)) if dig == 0 else round(cv - rv, dig)
            else:
                out_d[f"delta_{col}"] = None
        return out_d

    return {
        "stage": "stage32_vrpo_apo_zero",
        "source_checkpoint_sha256": RAFT_S200_SHA256,
        "verdict": verdict,
        "promoted_arm": promoted_arm,
        "best_candidate_arm": best_candidate_arm,
        "recommendation": recommendation,
        "promotion_gates": eff_gates,
        "arms": arms,
        "gate_evaluations": gate_evals,
        "per_clip_tier4_breakdown": tier4_breakdowns,
        "deltas_vs_raft_s200": {n: _deltas_vs(arms.get("raft_s200"), arms[n]) for n in candidate_names},
        "deltas_vs_arm_d_s300": {n: _deltas_vs(arms.get("arm_d_s300"), arms[n]) for n in candidate_names},
        "pair_mining_summary": dict(pair_mining_summary) if pair_mining_summary else None,
        "created_utc": W2._utc_now(),
    }


def format_step32_summary_md(summary: Mapping[str, Any]) -> str:
    """Format `step32_summary.json` into a readable Stage 3.2 Contrastive VRPO promotion report."""
    arms = summary.get("arms") or {}
    ge = summary.get("gate_evaluations") or {}
    gates = summary.get("promotion_gates") or {}
    breakdowns = summary.get("per_clip_tier4_breakdown") or {}

    arm_order = [
        k for k in (*STEP32_BASELINE_ARM_ORDER, *STEP32_CANDIDATE_ARM_ORDER) if k in arms
    ]

    def _fmt(val: Any, spec: str = ".4f", suf: str = "", scale: float = 1.0) -> str:
        fv = W3R._parse_float(val)
        return f"{fv * scale:{spec}}{suf}" if fv is not None else "—"

    lines = [
        f"# Stage 3.2 Contrastive VRPO (APO-zero) Summary: **{summary.get('verdict', 'UNKNOWN')}**",
        "",
        f"> {summary.get('recommendation', '')}",
        "",
        f"- **Init checkpoint (`raft_s200`) SHA-256:** `{summary.get('source_checkpoint_sha256', RAFT_S200_SHA256)}`",
        f"- **Promoted arm:** `{summary.get('promoted_arm') or 'None'}`",
        f"- **Best candidate arm:** `{summary.get('best_candidate_arm') or 'None'}`",
        "",
        "## Promotion Gate Comparison (11/11 Gates)",
        "",
        "| Metric | Promotion Gate | " + " | ".join(STEP32_ARM_LABELS.get(k, k) for k in arm_order) + " |",
        "|---|---:|" + "---:|" * len(arm_order),
    ]

    metric_rows = [
        ("`tone_bacc_2class` (Locked-30)", f">= {gates.get('min_tone_bacc_2class', 0.720):.3f}", "tone_bacc_2class", ".4f", "", 1.0),
        ("`asante_24` `tone_bacc_2class`", f">= {gates.get('min_asante_24_tone_bacc_2class', 0.725):.3f}", "asante_24_tone_bacc_2class", ".4f", "", 1.0),
        ("`fante_6` `tone_bacc_2class`", "*(slice)*", "fante_6_tone_bacc_2class", ".4f", "", 1.0),
        ("`clean_ear_6` `tone_bacc_2class`", "*(slice)*", "clean_ear_6_tone_bacc_2class", ".4f", "", 1.0),
        ("`unit_r`", f">= {gates.get('min_unit_r', 0.485):.3f}", "unit_r", ".4f", "", 1.0),
        ("Griot `CER`", f"<= {gates.get('max_cer_pct', 8.5):.1f}%", "cer_pct", ".2f", "%", 1.0),
        ("Tier-4 on means", f">= {int(gates.get('min_tier4_on_means_pass', 6))}/6", "tier4_on_means_pass", ".0f", "/6", 1.0),
        ("Per-clip Tier-4 6/6", f">= {gates.get('min_tier4_clip_all_pass_rate', 0.35) * 100.0:.0f}%", "tier4_clip_all_pass_rate", ".1f", "%", 100.0),
        ("`pitch_glitch_rate`", f"<= {gates.get('max_pitch_glitch_rate', 0.0035):.4f}", "pitch_glitch_rate", ".5f", "", 1.0),
        ("`hnr_db`", f">= {gates.get('min_hnr_db', 15.5):.1f} dB", "hnr_db", ".2f", " dB", 1.0),
        ("`octave_jump_total`", f"<= {int(gates.get('max_octave_jump_total', 5))}", "octave_jump_total", ".0f", "", 1.0),
        ("CF-40 `flip_accuracy`", f">= {gates.get('min_cf40_flip_accuracy', 0.80) * 100.0:.0f}%", "cf40_flip_accuracy", ".1f", "%", 100.0),
        ("CF-40 `no_voiced_f0`", f"== {int(gates.get('max_cf40_no_voiced_f0', 0))}", "cf40_no_voiced_f0", ".0f", "", 1.0),
    ]
    for label, thresh, key, spec, suf, scale in metric_rows:
        vals = [_fmt(arms[a].get(key), spec, suf, scale) for a in arm_order]
        lines.append(f"| {label} | {thresh} | " + " | ".join(vals) + " |")

    def _pass_cell(ev_g: Mapping[str, Any]) -> str:
        n_p = int(ev_g["n_passed"])
        n_ev = int(ev_g.get("n_evaluated", ev_g["n_total"]))
        n_na = len(ev_g.get("na_gates") or [])
        if ev_g["all_pass"]:
            return f"**{n_p}/{ev_g['n_total']}**"
        if n_na > 0:
            return f"{n_p}/{n_ev} ({n_na} —)"
        return f"{n_p}/{ev_g['n_total']}"

    pass_cells = [_pass_cell(ge[a]) for a in arm_order]
    lines.append("| **Promotion Gates Passed** | **11/11** | " + " | ".join(pass_cells) + " |")
    lines.append("")

    if breakdowns:
        bd_arms = [a for a in arm_order if a in breakdowns]
        lines.extend(
            [
                "## Per-Clip Tier-4 & Octave-Jump Breakdown",
                "",
                "| Arm | Clips | `pitch_glitch` Pass | `hnr_db` Pass | `artic_rate` Pass | `rf_range` Pass | `rf_resid_sd` Pass | `slope` Pass | All 6/6 | Octave Jumps (Clips) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a in bd_arms:
            bd = breakdowns[a]
            n_ok = int(bd.get("n_clips_ok") or 0)
            ax = bd.get("tier4_axis_pass") or {}

            def _ax_cell(col: str) -> str:
                entry = ax.get(col) or {}
                return f"{int(entry.get('passed', 0))}/{int(entry.get('total', n_ok))}"

            lines.append(
                f"| {STEP32_ARM_LABELS.get(a, a)} | {n_ok} | "
                f"{_ax_cell('pass_pitch_glitch_rate')} | {_ax_cell('pass_hnr_db')} | "
                f"{_ax_cell('pass_artic_rate')} | {_ax_cell('pass_rf_range_st')} | "
                f"{_ax_cell('pass_rf_resid_sd')} | {_ax_cell('pass_spectral_slope')} | "
                f"{int(bd.get('tier4_all_pass_count', 0))}/{n_ok} | "
                f"{int(bd.get('octave_jump_total', 0))} ({int(bd.get('octave_jump_clips_affected', 0))}/{n_ok}) |"
            )
        lines.append("")

    cand_arms = [a for a in STEP32_CANDIDATE_ARM_ORDER if a in arms]
    if cand_arms:
        lines.append("## Stage 3.2 Arm Verdicts & Deltas vs `raft_s200`")
        lines.append("")
        deltas_raft = summary.get("deltas_vs_raft_s200") or {}
        for a in cand_arms:
            ev_g = ge[a]
            status = "PASS" if ev_g["all_pass"] else f"FAIL ({', '.join(ev_g['failed_gates'])})"
            d = deltas_raft.get(a) or {}
            d_oct = d.get("delta_octave_jump_total")
            d_gl = d.get("delta_pitch_glitch_rate")
            d_hnr = d.get("delta_hnr_db")
            d_as24 = d.get("delta_asante_24_tone_bacc_2class")
            delta_bits = []
            if d_oct is not None:
                delta_bits.append(f"Δoctave={d_oct:+d}")
            if d_gl is not None:
                delta_bits.append(f"Δglitch={d_gl:+.5f}")
            if d_hnr is not None:
                delta_bits.append(f"ΔHNR={d_hnr:+.2f} dB")
            if d_as24 is not None:
                delta_bits.append(f"Δasante24={d_as24:+.4f}")
            delta_str = f" [{', '.join(delta_bits)}]" if delta_bits else ""
            lines.append(
                f"- **{STEP32_ARM_LABELS.get(a, a)}:** `{ev_g['n_passed']}/{ev_g['n_total']}` — {status}{delta_str}"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _auto_discover_per_clip_csv(eval_json_path: str | None, explicit_csv: str | None) -> Path | None:
    if explicit_csv:
        return Path(explicit_csv)
    if not eval_json_path:
        return None
    parent = Path(eval_json_path).resolve().parent
    for cand_name in ("eval30_single_take_per_clip.csv", "eval30_ref_free_bo8_per_clip.csv"):
        cp = parent / cand_name
        if cp.is_file():
            return cp
    return None


def _cmd_summarize_step32(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    W3S = _get_wave3_score_batch()

    def _load_opt(p: str | None) -> dict[str, Any] | None:
        if not p:
            return None
        return json.loads(Path(p).read_text(encoding="utf-8"))

    step31_doc = _load_opt(args.step31_summary)
    step31_arms = (step31_doc.get("arms") or {}) if isinstance(step31_doc, Mapping) else {}
    step30_doc = _load_opt(args.step30_summary)

    per_clip_csvs: dict[str, Path | None] = {}
    if args.step30_summary:
        s30_csv = Path(args.step30_summary).resolve().parent / "eval30_ref_free_bo8_per_clip.csv"
        if s30_csv.is_file():
            per_clip_csvs["step30_ref_free_bo8"] = s30_csv

    arm_d_doc = _load_opt(args.arm_d_eval) or step31_arms.get("arm_d_s300")
    step31_s30_arm = step31_arms.get("step30_ref_free_bo8")
    if step30_doc is not None:
        step30_extracted, _ = _extract_step32_arm_metrics(
            W3S,
            step30_doc,
            per_clip_csv=per_clip_csvs.get("step30_ref_free_bo8"),
            label="Step 3.0 Ref-Free Bo8",
            prefer_key="ref_free_bo8",
        )
        if step30_extracted is not None:
            if isinstance(step31_s30_arm, Mapping):
                for k, v in step31_s30_arm.items():
                    if v is not None and step30_extracted.get(k) is None:
                        step30_extracted[k] = v
            step30_arm_doc: Mapping[str, Any] | None = step30_extracted
        else:
            step30_arm_doc = dict(step31_s30_arm) if isinstance(step31_s30_arm, Mapping) else None
    else:
        step30_arm_doc = dict(step31_s30_arm) if isinstance(step31_s30_arm, Mapping) else None

    def _merge_arm(
        arm_key: str,
        eval_p: str | None,
        cf_p: str | None,
        csv_p: str | None,
        label: str,
        fallback_doc: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        ev = _load_opt(eval_p)
        cf = _load_opt(cf_p)
        resolved_csv = _auto_discover_per_clip_csv(eval_p, csv_p)
        if resolved_csv is not None:
            per_clip_csvs[arm_key] = resolved_csv
        if ev is None and cf is None:
            return dict(fallback_doc) if fallback_doc is not None else None
        merged_m, _ = _extract_step32_arm_metrics(W3S, ev, cf, per_clip_csv=None, label=label)
        return merged_m

    raft_s200_m = _merge_arm(
        "raft_s200",
        args.raft_s200_eval,
        args.raft_s200_cf40,
        args.raft_s200_per_clip_csv,
        "Stage 3.1b RAFT s200",
        fallback_doc=step31_arms.get("raft_s200"),
    )
    raft_soup_m = _merge_arm(
        "raft_soup",
        args.raft_soup_eval,
        args.raft_soup_cf40,
        args.raft_soup_per_clip_csv,
        "Stage 3.1b RAFT Soup",
        fallback_doc=step31_arms.get("raft_soup"),
    )

    vrpo_arms: dict[str, dict[str, Any] | None] = {}
    for arm_key, lbl in (
        ("vrpo_s100", "Stage 3.2 VRPO s100"),
        ("vrpo_s200", "Stage 3.2 VRPO s200"),
        ("vrpo_s300", "Stage 3.2 VRPO s300"),
        ("vrpo_soup_raft", "Stage 3.2 VRPO Soup (RAFT)"),
        ("vrpo_soup_armd", "Stage 3.2 VRPO Soup (Arm D)"),
    ):
        vrpo_arms[arm_key] = _merge_arm(
            arm_key,
            getattr(args, f"{arm_key}_eval"),
            getattr(args, f"{arm_key}_cf40"),
            getattr(args, f"{arm_key}_per_clip_csv"),
            lbl,
        )

    mining_doc = _load_opt(args.pair_mining_summary)

    summary = summarize_step32_results(
        arm_d_s300=arm_d_doc,
        step30_ref_free_bo8=step30_arm_doc,
        raft_s200=raft_s200_m,
        raft_soup=raft_soup_m,
        vrpo_s100=vrpo_arms["vrpo_s100"],
        vrpo_s200=vrpo_arms["vrpo_s200"],
        vrpo_s300=vrpo_arms["vrpo_s300"],
        vrpo_soup_raft=vrpo_arms["vrpo_soup_raft"],
        vrpo_soup_armd=vrpo_arms["vrpo_soup_armd"],
        per_clip_csvs=per_clip_csvs,
        pair_mining_summary=mining_doc,
    )

    W2.write_json_atomic(out_dir / "step32_summary.json", summary)
    W2.write_text_atomic(out_dir / "step32_summary.md", format_step32_summary_md(summary))
    print(
        json.dumps(
            {
                "verdict": summary["verdict"],
                "promoted_arm": summary["promoted_arm"],
                "best_candidate_arm": summary["best_candidate_arm"],
                "gate_pass_counts": {
                    k: (
                        f"{v['n_passed']}/{v['n_evaluated']} ({len(v['na_gates'])} —)"
                        if v.get("na_gates")
                        else f"{v['n_passed']}/{v['n_total']}"
                    )
                    for k, v in summary["gate_evaluations"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 3 Wave 3 Step 3.2a Contrastive VRPO Pair Pipeline & Step 3.2 Summary"
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. build-pair-prompt-pool
    p1 = sub.add_parser(
        "build-pair-prompt-pool",
        help="Build leakage-free Asante prompt pool for Stage 3.2a VRPO rollouts (default N=400)",
    )
    p1.add_argument("--waxal-train-txts-dir", default=None)
    p1.add_argument("--waxal-train-data-lst", default=None)
    p1.add_argument("--extra-asante-jsonl", default=None)
    p1.add_argument("--dev-txts-dir", default=None)
    p1.add_argument("--dev-data-lst", default=None)
    p1.add_argument("--val-jsonl", action="append", default=None, help="WAXAL val JSONL(s) to exclude")
    p1.add_argument("--eval30-json", action="append", default=None, help="Eval-30 JSON file(s) to exclude")
    p1.add_argument("--eval220-tsv", default=None, help="Eval-220 TSV file to exclude")
    p1.add_argument("--cf40-json", action="append", default=None, help="CF-40 JSON file(s) to exclude (both sides)")
    p1.add_argument("--waxal-test-parquet", default=None)
    p1.add_argument("--staged-refs-manifest", default=None)
    p1.add_argument(
        "--exclude-prompts-jsonl",
        action="append",
        default=None,
        help="Optional prior prompt pool JSONL(s) (e.g. Stage 3.1 raft_prompts_500.jsonl) to exclude",
    )
    p1.add_argument("--extra-exclude-ids", default=",".join(W3R.DEFAULT_EXTRA_EXCLUDE_IDS))
    p1.add_argument(
        "--n-prompts",
        "--target-count",
        dest="n_prompts",
        type=int,
        default=DEFAULT_PAIR_N_PROMPTS,
    )
    p1.add_argument("--waxal-ratio", type=float, default=DEFAULT_PAIR_WAXAL_RATIO)
    p1.add_argument("--seed", type=int, default=DEFAULT_PAIR_PROMPT_SEED)
    p1.add_argument("--prompt-id-prefix", default=DEFAULT_PAIR_PROMPT_PREFIX)
    p1.add_argument("--out-jsonl", required=True)
    p1.add_argument("--stats-json", default=None)

    # 2. build-pair-rollout-manifest
    p2 = sub.add_parser(
        "build-pair-rollout-manifest",
        help="Build wave3_bo8_worker.py-ready K=6 rollout manifest + per-chunk chunk_XXX_manifest.json",
    )
    p2.add_argument("--prompts-jsonl", required=True)
    p2.add_argument("--staged-refs-manifest", required=True)
    p2.add_argument("--out-manifest", required=True)
    p2.add_argument("--wav-dir", required=True)
    p2.add_argument("--token-dir", required=True)
    p2.add_argument("--k-rollouts", "--k", dest="k_rollouts", type=int, default=DEFAULT_PAIR_K_ROLLOUTS, choices=(6, 8))
    p2.add_argument("--chunk-size", type=int, default=DEFAULT_PAIR_CHUNK_SIZE)
    p2.add_argument("--chunk-dir", default=None)
    p2.add_argument("--base-seed", type=int, default=DEFAULT_PAIR_BASE_SEED)
    p2.add_argument("--phase", default=DEFAULT_PAIR_PHASE)

    # 3. mine-contrastive-pairs
    p3 = sub.add_parser(
        "mine-contrastive-pairs",
        help="Mine matched same-prompt (winner, loser) contrastive pairs with strict raw-token hygiene",
    )
    p3.add_argument("--candidates-csv", action="append", required=True, help="Scored candidate CSV(s)")
    p3.add_argument("--telemetry-jsonl", action="append", required=True, help="Rollout worker_telemetry.jsonl path(s)")
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--ear-pairs-jsonl", action="append", default=None, help="Optional Amos blind A/B ratings JSONL")
    p3.add_argument("--tokens-dir", action="append", default=None, help="Optional .npy token dir(s) for remapping")
    p3.add_argument("--max-pairs-per-prompt", type=int, default=DEFAULT_MAX_PAIRS_PER_PROMPT, choices=(1, 2))
    p3.add_argument("--max-trim-removed-s", type=float, default=DEFAULT_MAX_TRIM_REMOVED_S)
    p3.add_argument("--min-trim-kept-ratio", type=float, default=DEFAULT_MIN_TRIM_KEPT_RATIO)
    p3.add_argument("--max-raw-tail-drop-db", type=float, default=DEFAULT_MAX_RAW_TAIL_DROP_DB)
    p3.add_argument("--max-dur-diff-s", type=float, default=DEFAULT_MAX_DUR_DIFF_S)
    p3.add_argument("--max-length-ratio-diff", type=float, default=DEFAULT_MAX_LENGTH_RATIO_DIFF)
    p3.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKEN_FRAMES)
    p3.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKEN_FRAMES)
    p3.add_argument("--frame-rate", type=float, default=W3R.HIGGS_FRAME_RATE)
    p3.add_argument("--winner-max-octave-jumps", type=int, default=DEFAULT_WINNER_MAX_OCTAVE_JUMPS)
    p3.add_argument("--winner-max-pitch-glitch", type=float, default=DEFAULT_WINNER_MAX_PITCH_GLITCH)
    p3.add_argument("--winner-min-hnr-db", type=float, default=DEFAULT_WINNER_MIN_HNR_DB)
    p3.add_argument("--winner-max-cer", type=float, default=DEFAULT_WINNER_MAX_CER)
    p3.add_argument("--winner-max-tail-char-cer-18", type=float, default=DEFAULT_WINNER_MAX_TAIL_CHAR_CER_18)
    p3.add_argument("--winner-max-bigram-repeat-excess", type=int, default=DEFAULT_WINNER_MAX_BIGRAM_REPEAT_EXCESS)

    # 4a. pack-vrpo-pairs
    p4 = sub.add_parser(
        "pack-vrpo-pairs",
        help="Pack mined contrastive pairs into balanced deterministic vrpo_pairs_XXXX.tar shards",
    )
    p4.add_argument("--mined-pairs-jsonl", action="append", required=True)
    p4.add_argument("--out-dir", required=True)
    p4.add_argument("--tokens-dir", action="append", default=None, help="Optional .npy token dir(s) for remapping")
    p4.add_argument("--staged-refs-manifest", default=None, help="Optional staged_refs_manifest.json for ref_text")
    p4.add_argument("--num-shards", type=int, default=DEFAULT_NUM_PACK_SHARDS)
    p4.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKEN_FRAMES)
    p4.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKEN_FRAMES)
    p4.add_argument("--max-length-ratio-diff", type=float, default=DEFAULT_MAX_LENGTH_RATIO_DIFF)

    # 4b. verify-vrpo-pairs
    p5 = sub.add_parser(
        "verify-vrpo-pairs",
        help="Independently verify VRPO pair shards, SHA-256s, token integrity & 4-layer anti-leakage",
    )
    p5.add_argument("--pack-dir", default=None)
    p5.add_argument("--summary-json", default=None)
    p5.add_argument("--eval30-json", action="append", default=None)
    p5.add_argument("--eval220-tsv", default=None)
    p5.add_argument("--cf40-json", action="append", default=None)
    p5.add_argument("--val-jsonl", action="append", default=None)
    p5.add_argument("--waxal-test-parquet", default=None)
    p5.add_argument("--staged-refs-manifest", default=None)
    p5.add_argument("--exclude-prompts-jsonl", action="append", default=None)
    p5.add_argument("--extra-exclude-ids", default=",".join(W3R.DEFAULT_EXTRA_EXCLUDE_IDS))
    p5.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKEN_FRAMES)
    p5.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKEN_FRAMES)
    p5.add_argument("--max-length-ratio-diff", type=float, default=DEFAULT_MAX_LENGTH_RATIO_DIFF)
    p5.add_argument("--out-json", default=None)

    # 5. summarize-step32
    p6 = sub.add_parser(
        "summarize-step32",
        help="Compare Stage 3.2 VRPO arms vs baselines across all 11/11 promotion gates",
    )
    p6.add_argument("--out-dir", required=True)
    p6.add_argument("--step31-summary", default=None)
    p6.add_argument("--step30-summary", default=None)
    p6.add_argument("--arm-d-eval", default=None)
    p6.add_argument("--raft-s200-eval", default=None)
    p6.add_argument("--raft-s200-cf40", default=None)
    p6.add_argument("--raft-s200-per-clip-csv", default=None)
    p6.add_argument("--raft-soup-eval", default=None)
    p6.add_argument("--raft-soup-cf40", default=None)
    p6.add_argument("--raft-soup-per-clip-csv", default=None)
    for arm_key in STEP32_CANDIDATE_ARM_ORDER:
        flag_base = arm_key.replace("_", "-")
        p6.add_argument(f"--{flag_base}-eval", dest=f"{arm_key}_eval", default=None)
        p6.add_argument(f"--{flag_base}-cf40", dest=f"{arm_key}_cf40", default=None)
        p6.add_argument(f"--{flag_base}-per-clip-csv", dest=f"{arm_key}_per_clip_csv", default=None)
    p6.add_argument("--pair-mining-summary", default=None)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.command == "build-pair-prompt-pool":
        res = build_pair_prompt_pool(
            waxal_train_txts_dir=args.waxal_train_txts_dir,
            waxal_train_data_lst=args.waxal_train_data_lst,
            extra_asante_jsonl=args.extra_asante_jsonl,
            dev_txts_dir=args.dev_txts_dir,
            dev_data_lst=args.dev_data_lst,
            val_jsonl=args.val_jsonl,
            eval30_json=args.eval30_json,
            eval220_tsv=args.eval220_tsv,
            cf40_json=args.cf40_json,
            waxal_test_parquet=args.waxal_test_parquet,
            staged_refs_manifest=args.staged_refs_manifest,
            exclude_prompts_jsonl=args.exclude_prompts_jsonl,
            extra_exclude_ids=args.extra_exclude_ids,
            n_prompts=args.n_prompts,
            waxal_ratio=args.waxal_ratio,
            seed=args.seed,
            prompt_id_prefix=args.prompt_id_prefix,
            out_jsonl=args.out_jsonl,
            stats_json=args.stats_json,
        )
        print(json.dumps(W2._json_safe(res["stats"]), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "build-pair-rollout-manifest":
        res = build_pair_rollout_manifest(
            prompts_jsonl=args.prompts_jsonl,
            staged_refs_manifest=args.staged_refs_manifest,
            out_manifest=args.out_manifest,
            wav_dir=args.wav_dir,
            token_dir=args.token_dir,
            k_rollouts=args.k_rollouts,
            chunk_size=args.chunk_size,
            chunk_dir=args.chunk_dir,
            base_seed=args.base_seed,
            phase=args.phase,
        )
        print(json.dumps(W2._json_safe(res), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "mine-contrastive-pairs":
        res = mine_contrastive_pairs(
            candidates_csv=args.candidates_csv,
            telemetry_jsonl=args.telemetry_jsonl,
            out_dir=args.out_dir,
            ear_pairs_jsonl=args.ear_pairs_jsonl,
            tokens_dir=args.tokens_dir,
            max_pairs_per_prompt=args.max_pairs_per_prompt,
            max_trim_removed_s=args.max_trim_removed_s,
            min_trim_kept_ratio=args.min_trim_kept_ratio,
            max_raw_tail_drop_db=args.max_raw_tail_drop_db,
            max_dur_diff_s=args.max_dur_diff_s,
            max_length_ratio_diff=args.max_length_ratio_diff,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            frame_rate=args.frame_rate,
            winner_max_octave_jumps=args.winner_max_octave_jumps,
            winner_max_pitch_glitch=args.winner_max_pitch_glitch,
            winner_min_hnr_db=args.winner_min_hnr_db,
            winner_max_cer=args.winner_max_cer,
            winner_max_tail_char_cer_18=args.winner_max_tail_char_cer_18,
            winner_max_bigram_repeat_excess=args.winner_max_bigram_repeat_excess,
        )
        print(json.dumps(W2._json_safe(res), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "pack-vrpo-pairs":
        res = pack_vrpo_pairs(
            mined_pairs_jsonl=args.mined_pairs_jsonl,
            out_dir=args.out_dir,
            tokens_dir=args.tokens_dir,
            staged_refs_manifest=args.staged_refs_manifest,
            num_shards=args.num_shards,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            max_length_ratio_diff=args.max_length_ratio_diff,
        )
        compact = {k: v for k, v in res.items() if k != "shards"}
        compact["n_shard_records"] = len(res.get("shards") or [])
        print(json.dumps(W2._json_safe(compact), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "verify-vrpo-pairs":
        rep = verify_vrpo_pairs(
            pack_dir=args.pack_dir,
            summary_json=args.summary_json,
            eval30_json=args.eval30_json,
            eval220_tsv=args.eval220_tsv,
            cf40_json=args.cf40_json,
            val_jsonl=args.val_jsonl,
            waxal_test_parquet=args.waxal_test_parquet,
            staged_refs_manifest=args.staged_refs_manifest,
            exclude_prompts_jsonl=args.exclude_prompts_jsonl,
            extra_exclude_ids=args.extra_exclude_ids,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            max_length_ratio_diff=args.max_length_ratio_diff,
            out_json=args.out_json,
        )
        compact = {k: v for k, v in rep.items() if k != "per_shard"}
        compact["n_shards_checked"] = len(rep.get("per_shard") or [])
        print(json.dumps(W2._json_safe(compact), ensure_ascii=False, indent=2), flush=True)
        return 0 if rep["ok"] else 1

    if args.command == "summarize-step32":
        return _cmd_summarize_step32(args)

    raise ValueError(f"Unknown subcommand: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
