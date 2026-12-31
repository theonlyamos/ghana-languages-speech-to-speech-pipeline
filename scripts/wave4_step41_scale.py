#!/usr/bin/env python3
"""Stage 3 Wave 4 Step 4.1 — Scaled Multi-Speaker Atomic-Tone OmniVoice (Arm A Scale).

Scales Arm A (`ghananlpcommunity/omnivoice-ghana` `checkpoint-45000` + 3 atomic tokens
`<|H|>=151676`, `<|L|>=151677`, `Ɔ=151678`; vocab `151676->151679`) cleanly from
`arm_a_init` for 2,000 Full-SFT steps (`save_steps=500`, `keep_last_n_checkpoints=4`,
`lr=1.5e-5` cosine, `warmup_ratio=0.05`, `batch_tokens=8192`, `grad_accum=1`) on:

  - **24 shards of `ghanaopenai/new-twi-tts-aligned-ipa`** (`train-00000..00023-of-00054`,
    `~60.6 h` kept across `~200+` native speakers, reusing Step 4.0 shards `0..3` read-only
    so only 20 new shards are processed, with shard-level Drive-cached Higgs tokenization)
  - **10.48 h cached `waxal_twi`** (`~9.96 h` train, 4 studio speakers)
  - **Balanced OmniVoice integer repeat mixture**: `(waxal_repeat=3, jw_repeat=2)` giving
    `~19.8%` WAXAL audio/token batch share (`~71.1 h` total).

Provides:
  - Resume-safe per-shard `jw_twi` ingestion with strict 4-source zero-leakage filtering
    (WAXAL aka-test, Eval-30, Eval-220, `minimal_pairs_40.json` `twi_text`), `EXCLUDED_WAXAL_REF_IDS`,
    digit/Fante/duration filtering, dot-free WebDataset safe IDs, parallel 24 kHz FLAC decode,
    atomic V3 conversion (`language_id="twi-asante"`), and `_DONE.json` atomic commit markers.
  - Read-only Step 4.0 shard `0..3` importer + `.lst` local path relocator & deterministic
    24-shard manifest combiner (`jw_twi_24shards_atomic_combined.lst`).
  - Step 4.1 Full-SFT `train_config.json` & balanced `data_config.json` builder.
  - Adaptive Stage-3B CF-40 ladder selector (always evaluates Top-2 incl. `arm_a_s2000`;
    runs #3/#4 automatically when `remaining_cu >= 1.50`).
  - Unified `step41_summary.json` / `step41_summary.md` comparing Step 4.0 `arm_a_s400`
    against `arm_a_s500`, `arm_a_s1000`, `arm_a_s1500`, `arm_a_s2000`, plus matched 7-clip
    (`k011, k100, k106, k124, k172, k182, k189`) 24 kHz ear-check WAV archive & Top-2
    shortlist triplet exporter.

All heavy ML/Parquet imports (`pyarrow`, `huggingface_hub`) are strictly lazy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_tts_f5 as F5  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402
import wave4_accent_probe as W4P  # noqa: E402


# ---------------------------------------------------------------------------
# Locked Step 4.1 Scaling Constants (from step41-design-and-budget)
# ---------------------------------------------------------------------------
STEP41_JW_TOTAL_SHARDS: int = 54
STEP41_JW_SHARD_START: int = 0
STEP41_JW_SHARD_END: int = 23  # Inclusive -> 24 shards (00000..00023)
STEP41_STEP40_REUSE_END: int = 3  # Shards 0..3 reused read-only from Step 4.0

STEP41_WAXAL_REPEAT: int = 3
STEP41_JW_REPEAT: int = 2
STEP41_JW_DATASET_NAME: str = "jw_twi_24shards_atomic_v3_2cl"

STEP41_TRAIN_STEPS: int = 2000
STEP41_SAVE_STEPS: int = 500
STEP41_EVAL_STEPS: int = 500
STEP41_KEEP_LAST_N_CHECKPOINTS: int = 4
STEP41_LR: float = 1.5e-5
STEP41_WARMUP_RATIO: float = 0.05
STEP41_BATCH_TOKENS: int = 8192
STEP41_GRAD_ACCUM: int = 1
STEP41_SEED: int = 42

STEP41_CHECKPOINT_LADDER: tuple[int, ...] = (500, 1000, 1500, 2000)
STEP41_EVAL_ORDER: tuple[int, ...] = (2000, 1500, 1000, 500)
STEP41_LADDER_NAMES: tuple[str, ...] = ("arm_a_s500", "arm_a_s1000", "arm_a_s1500", "arm_a_s2000")
STEP41_BASELINE_NAME: str = "arm_a_s400"

STEP41_CU_CAP: float = 18.0
STEP41_CF40_CER_GATE_PCT: float = 11.5
STEP41_CF40_MIN_REMAINING_CU: float = 1.50
STEP41_EAR_CHECK_KS: tuple[int, ...] = W4P.EAR_CHECK_KS
STEP41_EAR_CHECK_SR: int = 24000

STEP41_PROMOTION_THRESHOLDS: dict[str, float] = {
    "native_accent_min": 0.70,
    "cf40_flip_min": 0.75,
    "cer_max_pct": 11.5,
}

# P3 WebDataset hardening: strip '.' as well as non-[A-Za-z0-9_-] characters
_WEBDATASET_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_DONE_FILENAME = "_DONE.json"


# ---------------------------------------------------------------------------
# 1. Shard Naming, Safe-ID & Atomic Marker Utilities
# ---------------------------------------------------------------------------
def jw_shard_relpath(shard_idx: int, total_shards: int = STEP41_JW_TOTAL_SHARDS) -> str:
    idx = int(shard_idx)
    tot = int(total_shards)
    if not (0 <= idx < tot):
        raise ValueError(f"shard_idx {idx} out of range [0, {tot})")
    return f"data/train-{idx:05d}-of-{tot:05d}.parquet"


def jw_shard_range(
    start_idx: int = STEP41_JW_SHARD_START,
    end_idx: int = STEP41_JW_SHARD_END,
    total_shards: int = STEP41_JW_TOTAL_SHARDS,
) -> list[tuple[int, str]]:
    s, e = int(start_idx), int(end_idx)
    if s > e or s < 0 or e >= int(total_shards):
        raise ValueError(f"Invalid shard range [{s}, {e}] for total_shards={total_shards}")
    return [(i, jw_shard_relpath(i, total_shards)) for i in range(s, e + 1)]


def sanitize_webdataset_id(clip_id: str) -> str:
    """Sanitize a clip ID so it is strictly dot-free (`[A-Za-z0-9_-]+`) for WebDataset tars."""
    cleaned = _WEBDATASET_UNSAFE_RE.sub("_", str(clip_id or "").strip()).strip("_")
    return cleaned or "clip"


def relocate_and_validate_lst(
    src_lst: Path | str,
    shard_dir: Path | str,
    *,
    dst_lst: Path | str | None = None,
    allow_raw_fallback: bool = True,
) -> tuple[list[str], int, float]:
    """Relocate 4-column OmniVoice `.lst` paths against `shard_dir/{audios,txts}` and verify
    every `.tar` and `.jsonl` exists and is non-empty."""
    src_p = Path(src_lst)
    sdir = Path(shard_dir).resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Missing OmniVoice .lst manifest: {src_p}")

    out_lines: list[str] = []
    total_clips = 0
    total_secs = 0.0

    for raw_ln in src_p.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed 4-column .lst line in {src_p}: {ln!r}")
        tar_name = Path(parts[0]).name
        txt_name = Path(parts[1]).name

        tar_cand = (sdir / "audios" / tar_name).resolve()
        if not tar_cand.is_file():
            raw_tar = Path(parts[0])
            if allow_raw_fallback and raw_tar.is_file():
                tar_cand = raw_tar.resolve()
            else:
                raise FileNotFoundError(f"Missing audio token tar for {src_p}: {tar_cand}")

        txt_cand = (sdir / "txts" / txt_name).resolve()
        if not txt_cand.is_file():
            raw_txt = Path(parts[1])
            if allow_raw_fallback and raw_txt.is_file():
                txt_cand = raw_txt.resolve()
            else:
                raise FileNotFoundError(f"Missing text shard jsonl for {src_p}: {txt_cand}")

        if tar_cand.stat().st_size <= 0 or txt_cand.stat().st_size <= 0:
            raise ValueError(f"Empty shard pair detected: tar={tar_cand}, txt={txt_cand}")

        cnt = int(parts[2])
        secs = float(parts[3])
        if cnt <= 0:
            continue
        total_clips += cnt
        total_secs += secs
        out_lines.append(f"{tar_cand.as_posix()} {txt_cand.as_posix()} {cnt} {secs:.3f}")

    if not out_lines:
        raise ValueError(f"No valid non-empty shard entries found in {src_p}")

    if dst_lst is not None:
        W4P.write_text_atomic(dst_lst, "\n".join(out_lines) + "\n")
    return out_lines, total_clips, total_secs


def is_shard_done(shard_dir: Path | str) -> bool:
    """Return True iff `shard_dir/_DONE.json` is valid and all referenced tars/jsonls exist
    physically inside `shard_dir/{audios,txts}` (never falling back to external raw paths)."""
    sdir = Path(shard_dir)
    done_p = sdir / _DONE_FILENAME
    lst_p = sdir / "data_v3_2cl_atomic.lst"
    if not (done_p.is_file() and lst_p.is_file()):
        return False
    try:
        marker = json.loads(done_p.read_text(encoding="utf-8"))
        if marker.get("status") != "ok":
            return False
        lines, n_clips, _ = relocate_and_validate_lst(
            lst_p, sdir, dst_lst=None, allow_raw_fallback=False
        )
        return len(lines) > 0 and n_clips > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 2. Resume-Safe Per-Shard Ingestion, Filtering, Atomic Prep & Combination
# ---------------------------------------------------------------------------
def prepare_single_jw_shard(
    *,
    parquet_path: Path | str,
    shard_idx: int,
    out_shard_dir: Path | str,
    excl: F5.ExclusionIndex,
    min_sec: float = 1.0,
    max_sec: float = 20.0,
    max_workers: int = 4,
    limit: int = 0,
    decode_fn: Callable[[Any], tuple[Any, float]] | None = None,
) -> dict[str, Any]:
    """Filter one `jw_twi` parquet shard with 4-source zero-leakage exclusion and decode
    kept audio to 24 kHz mono FLAC in parallel (`ThreadPoolExecutor`)."""
    import pyarrow.parquet as pq

    sdir = Path(out_shard_dir)
    flac_dir = sdir / "tmp_flac_24k"
    flac_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(str(parquet_path))
    cols = [
        c
        for c in ("id", "speaker_id", "speaker", "speaker_idx", "text", "qc_pass", "duration", "audio")
        if c in pf.schema_arrow.names
    ]

    drop_counts: dict[str, int] = {}
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    raw_rows_total = 0

    for rg in range(pf.num_row_groups):
        batch = pf.read_row_group(rg, columns=cols).to_pydict()
        n = len(batch["text"])
        for i in range(n):
            raw_rows_total += 1
            raw_cid = (
                str(batch["id"][i])
                if "id" in batch and batch["id"][i] is not None and str(batch["id"][i]).strip()
                else f"jw_s{int(shard_idx):02d}_{rg:03d}_{i:05d}"
            )
            raw_txt = str(batch["text"][i] or "")
            qc_ok = bool(batch["qc_pass"][i]) if "qc_pass" in batch else True
            dur_meta = (
                float(batch["duration"][i])
                if "duration" in batch and batch["duration"][i] is not None
                else 5.0
            )
            ok, reason = W4P.filter_shared_step40_row(
                clip_id=raw_cid,
                untoned_text=raw_txt,
                duration_s=dur_meta,
                excl=excl,
                qc_pass=qc_ok,
                min_sec=float(min_sec),
                max_sec=float(max_sec),
            )
            if not ok:
                drop_counts[reason] = drop_counts.get(reason, 0) + 1
                continue

            base_safe = sanitize_webdataset_id(raw_cid)
            safe_id = base_safe
            suffix = 1
            while safe_id in seen_ids:
                safe_id = f"{base_safe}_{suffix}"
                suffix += 1
            seen_ids.add(safe_id)

            spk_val: str | None = None
            for spk_col in ("speaker_id", "speaker", "speaker_idx"):
                if spk_col in batch:
                    cand_spk = batch[spk_col][i]
                    if cand_spk is not None and str(cand_spk).strip() != "":
                        spk_val = str(cand_spk).strip()
                        break

            candidates.append(
                {
                    "safe_id": safe_id,
                    "speaker_id": spk_val if spk_val is not None else "unknown",
                    "untoned_text": F5.normalize(W4P.strip_wave4_tones(raw_txt)),
                    "audio": batch["audio"][i],
                }
            )
            if limit and len(candidates) >= int(limit):
                break
        if limit and len(candidates) >= int(limit):
            break

    dec_fn = decode_fn or (lambda aud: F5.decode_and_resample_audio(aud, target_sr=24000))

    def _decode_and_write(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        try:
            wav, dur_actual = dec_fn(item["audio"])
        except Exception:
            return None, "audio_decode_error"
        if not (float(min_sec) <= float(dur_actual) <= float(max_sec)):
            return None, "duration_actual_out_of_range"
        flac_p = flac_dir / f"{item['safe_id']}.flac"
        tmp_p = flac_p.with_name(f"{flac_p.name}.tmp.{os.getpid()}.{id(item)}.flac")
        sf.write(str(tmp_p), wav, 24000)
        os.replace(tmp_p, flac_p)
        return (
            {
                "id": item["safe_id"],
                "speaker_id": item["speaker_id"],
                "untoned_text": item["untoned_text"],
                "audio_path": str(flac_p.resolve()),
                "duration_s": round(float(dur_actual), 4),
            },
            None,
        )

    kept_rows: list[dict[str, Any]] = []
    speakers: set[str] = set()
    total_secs = 0.0

    workers = max(1, int(max_workers))
    if workers == 1 or len(candidates) <= 1:
        results = [_decode_and_write(c) for c in candidates]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_decode_and_write, candidates))

    for rec, err_reason in results:
        if rec is None:
            k = err_reason or "decode_failed"
            drop_counts[k] = drop_counts.get(k, 0) + 1
            continue
        kept_rows.append(rec)
        speakers.add(str(rec["speaker_id"]))
        total_secs += float(rec["duration_s"])

    untoned_jsonl = sdir / "untoned.jsonl"
    W4P.write_text_atomic(
        untoned_jsonl,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows),
    )
    stats = {
        "status": "ok",
        "shard_idx": int(shard_idx),
        "parquet_path": str(parquet_path),
        "raw_rows": int(raw_rows_total),
        "kept_clips": len(kept_rows),
        "keep_rate": round(len(kept_rows) / max(1, raw_rows_total), 5),
        "kept_hours": round(total_secs / 3600.0, 4),
        "unique_speakers": len(speakers),
        "drop_counts": drop_counts,
        "exclusion_sources": excl.source_counts,
        "untoned_jsonl": str(untoned_jsonl),
        "flac_dir": str(flac_dir),
    }
    W4P.write_json_atomic(sdir / "prep_stats.json", stats)
    return stats


def build_shard_atomic_jsonl(
    v3_tagged_jsonl: Path | str,
    out_atomic_jsonl: Path | str,
    *,
    language_id: str = W2.OMNIVOICE_LANG_ID,
) -> dict[str, Any]:
    """Convert V3 2-class toned shard JSONL into OmniVoice `extract_audio_tokens` JSONL with
    atomic `<|H|>/<|L|>` tags and `language_id='twi-asante'`."""
    src_p = Path(v3_tagged_jsonl)
    rows = [json.loads(ln) for ln in src_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_lines: list[str] = []
    n_h = 0
    n_l = 0
    for r in rows:
        cid = sanitize_webdataset_id(str(r["id"]))
        t_uni = str(r.get("toned_unicode") or r.get("pred_toned") or r.get("toned_text") or "")
        if not t_uni.strip():
            raise ValueError(f"Empty V3 toned text in {src_p} for id={cid!r}")
        t_atomic = W4P.convert_tone_notation_wave4(t_uni, "atomic")
        nfd = unicodedata.normalize("NFD", t_atomic)
        if any(ch in W2.TONE_COMBINING_MARKS for ch in nfd):
            raise AssertionError(f"Combining tone mark survived atomic conversion for id={cid!r}: {t_atomic!r}")
        if W4P.CHAO_H in t_atomic or W4P.CHAO_L in t_atomic or W2.DOWNSTEP_SIGN in t_atomic:
            raise AssertionError(f"Non-atomic tone symbol survived conversion for id={cid!r}: {t_atomic!r}")
        n_h += t_atomic.count(W4P.ATOMIC_H)
        n_l += t_atomic.count(W4P.ATOMIC_L)
        out_lines.append(
            json.dumps(
                {
                    "id": cid,
                    "audio_path": str(r["audio_path"]),
                    "text": t_atomic,
                    "language_id": str(language_id),
                    "duration": float(r.get("duration_s") if r.get("duration_s") is not None else r.get("duration") or 0.0),
                },
                ensure_ascii=False,
            )
        )
    W4P.write_text_atomic(out_atomic_jsonl, "\n".join(out_lines) + ("\n" if out_lines else ""))
    return {
        "status": "ok",
        "n_rows": len(out_lines),
        "language_id": str(language_id),
        "atomic_h_count": int(n_h),
        "atomic_l_count": int(n_l),
        "out_atomic_jsonl": str(out_atomic_jsonl),
    }


def finalize_shard_done_marker(
    shard_dir: Path | str,
    *,
    shard_idx: int | str,
    source: str = "step41_extracted",
    cleanup_flac_dir: Path | str | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    rebuild_lst: bool = False,
) -> dict[str, Any]:
    """Build/validate `data_v3_2cl_atomic.lst` in `shard_dir`, optionally delete temporary
    24 kHz FLACs ONLY after verifying every tar & jsonl, and write `_DONE.json` LAST atomically.

    When `rebuild_lst=True` or `source == 'step41_extracted'`, any stale `data_v3_2cl_atomic.lst`
    is never reused verbatim: the manifest is rebuilt from `data.lst` (if present) or by scanning
    `audios/shard-*.tar` + `txts/shard-*.jsonl`.
    """
    sdir = Path(shard_dir).resolve()
    audios_dir = sdir / "audios"
    txts_dir = sdir / "txts"
    raw_lst = sdir / "data.lst"
    out_lst = sdir / "data_v3_2cl_atomic.lst"
    should_rebuild = bool(rebuild_lst) or str(source) == "step41_extracted"

    if not should_rebuild and out_lst.is_file():
        lines, n_clips, total_secs = relocate_and_validate_lst(
            out_lst, sdir, dst_lst=out_lst, allow_raw_fallback=False
        )
    elif raw_lst.is_file():
        lines, n_clips, total_secs = relocate_and_validate_lst(
            raw_lst, sdir, dst_lst=out_lst, allow_raw_fallback=False
        )
    else:
        built_lines: list[str] = []
        n_clips = 0
        total_secs = 0.0
        for tar_p in sorted(audios_dir.glob("shard-*.tar")):
            txt_p = (txts_dir / f"{tar_p.stem}.jsonl").resolve()
            if not txt_p.is_file() or tar_p.stat().st_size <= 0 or txt_p.stat().st_size <= 0:
                continue
            s_rows = [json.loads(x) for x in txt_p.read_text(encoding="utf-8").splitlines() if x.strip()]
            if not s_rows:
                continue
            s_secs = sum(float(x.get("duration") or 0.0) for x in s_rows)
            n_clips += len(s_rows)
            total_secs += s_secs
            built_lines.append(f"{tar_p.resolve().as_posix()} {txt_p.as_posix()} {len(s_rows)} {s_secs:.3f}")
        if not built_lines:
            raise FileNotFoundError(f"No extracted shard-*.tar/jsonl pairs found under {sdir}")
        W4P.write_text_atomic(out_lst, "\n".join(built_lines) + "\n")
        lines = built_lines

    sha_lst = W4P.sha256_file(out_lst)

    # Disk hygiene: remove temporary 24 kHz FLACs ONLY after verifying tar/jsonl/lst integrity
    cleaned_flacs = False
    if cleanup_flac_dir is not None:
        fl_p = Path(cleanup_flac_dir).resolve()
        if fl_p.is_dir():
            shutil.rmtree(fl_p)
            cleaned_flacs = True

    marker: dict[str, Any] = {
        "status": "ok",
        "shard_idx": shard_idx,
        "source": str(source),
        "n_tars": len(lines),
        "n_clips": int(n_clips),
        "total_secs": round(float(total_secs), 3),
        "total_hours": round(float(total_secs) / 3600.0, 4),
        "sha256_lst": sha_lst,
        "cleaned_temp_flacs": cleaned_flacs,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra_meta:
        marker.update({str(k): v for k, v in extra_meta.items()})
    W4P.write_json_atomic(sdir / _DONE_FILENAME, marker)
    return marker


def import_step40_reused_shards(
    step40_jw_tokens_train_dir: Path | str,
    dst_shard_dir: Path | str,
) -> dict[str, Any]:
    """Copy Step 4.0's verified `jw_tokens/train` shards `0..3` strictly READ-ONLY into
    `dst_shard_dir`, relocate `.lst` paths to local SSD, verify every tar/jsonl, and write `_DONE.json`."""
    src_root = Path(step40_jw_tokens_train_dir)
    if (src_root / "train" / "data_v3_2cl_atomic.lst").is_file():
        src_root = src_root / "train"
    src_lst = src_root / "data_v3_2cl_atomic.lst"
    if not src_lst.is_file():
        raise FileNotFoundError(f"Step 4.0 reusable manifest not found: {src_lst}")

    dst_root = Path(dst_shard_dir).resolve()
    (dst_root / "audios").mkdir(parents=True, exist_ok=True)
    (dst_root / "txts").mkdir(parents=True, exist_ok=True)

    for raw_ln in src_lst.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed Step 4.0 .lst line: {ln!r}")
        tar_name = Path(parts[0]).name
        txt_name = Path(parts[1]).name
        src_tar = src_root / "audios" / tar_name
        src_txt = src_root / "txts" / txt_name
        if not src_tar.is_file() or not src_txt.is_file():
            raise FileNotFoundError(f"Missing Step 4.0 shard pair in {src_root}: {tar_name}, {txt_name}")
        dst_tar = dst_root / "audios" / tar_name
        dst_txt = dst_root / "txts" / txt_name
        if not (dst_tar.is_file() and dst_tar.stat().st_size == src_tar.stat().st_size):
            W4P.copy_file_atomic(src_tar, dst_tar)
        if not (dst_txt.is_file() and dst_txt.stat().st_size == src_txt.stat().st_size):
            W4P.copy_file_atomic(src_txt, dst_txt)

    W4P.copy_file_atomic(src_lst, dst_root / "data_v3_2cl_atomic.lst")
    return finalize_shard_done_marker(
        dst_root,
        shard_idx="00000_00003",
        source="step40_reuse",
        extra_meta={"reused_from": str(src_root)},
    )


def combine_shard_manifests(
    shard_dirs: Sequence[Path | str],
    out_combined_lst: Path | str,
) -> dict[str, Any]:
    """Deterministically relocate & combine all completed shard `.lst` manifests into one
    local-SSD 4-column manifest (`jw_twi_24shards_atomic_combined.lst`)."""
    if not shard_dirs:
        raise ValueError("combine_shard_manifests requires at least one shard directory")

    combined_lines: list[str] = []
    total_clips = 0
    total_secs = 0.0
    per_dir_summary: list[dict[str, Any]] = []

    for sd_raw in shard_dirs:
        sd = Path(sd_raw).resolve()
        if not is_shard_done(sd):
            raise FileNotFoundError(f"Shard directory incomplete or missing _DONE.json: {sd}")
        lines, clips, secs = relocate_and_validate_lst(
            sd / "data_v3_2cl_atomic.lst",
            sd,
            dst_lst=sd / "data_v3_2cl_atomic.lst",
            allow_raw_fallback=False,
        )
        combined_lines.extend(lines)
        total_clips += clips
        total_secs += secs
        per_dir_summary.append(
            {
                "shard_dir": sd.name,
                "n_tars": len(lines),
                "n_clips": clips,
                "hours": round(secs / 3600.0, 4),
            }
        )

    out_p = Path(out_combined_lst)
    W4P.write_text_atomic(out_p, "\n".join(combined_lines) + "\n")
    return {
        "status": "ok",
        "out_lst": str(out_p.resolve()),
        "n_shard_dirs": len(shard_dirs),
        "n_tar_shards": len(combined_lines),
        "total_clips": int(total_clips),
        "total_secs": round(float(total_secs), 3),
        "total_hours": round(float(total_secs) / 3600.0, 4),
        "sha256_lst": W4P.sha256_file(out_p),
        "per_shard_dir": per_dir_summary,
    }


# ---------------------------------------------------------------------------
# 3. Balanced Step 4.1 OmniVoice Train & Data Config Builder
# ---------------------------------------------------------------------------
def estimate_mixture_share(
    *,
    waxal_hours: float,
    jw_hours: float,
    waxal_repeat: int = STEP41_WAXAL_REPEAT,
    jw_repeat: int = STEP41_JW_REPEAT,
) -> dict[str, float]:
    eff_waxal = float(waxal_hours) * int(waxal_repeat)
    eff_jw = float(jw_hours) * int(jw_repeat)
    tot = max(eff_waxal + eff_jw, 1e-9)
    return {
        "waxal_hours": round(float(waxal_hours), 4),
        "jw_hours": round(float(jw_hours), 4),
        "total_unique_hours": round(float(waxal_hours) + float(jw_hours), 4),
        "waxal_repeat": int(waxal_repeat),
        "jw_repeat": int(jw_repeat),
        "waxal_batch_share": round(eff_waxal / tot, 5),
        "jw_batch_share": round(eff_jw / tot, 5),
    }


def build_step41_arm_a_configs(
    *,
    init_checkpoint_dir: Path | str,
    output_dir: Path | str,
    waxal_train_lst: Path | str,
    jw_train_lst: Path | str,
    dev_lst: Path | str | None = None,
    steps: int = STEP41_TRAIN_STEPS,
    save_steps: int = STEP41_SAVE_STEPS,
    eval_steps: int = STEP41_EVAL_STEPS,
    keep_last_n_checkpoints: int = STEP41_KEEP_LAST_N_CHECKPOINTS,
    learning_rate: float = STEP41_LR,
    warmup_ratio: float = STEP41_WARMUP_RATIO,
    batch_tokens: int = STEP41_BATCH_TOKENS,
    gradient_accumulation_steps: int = STEP41_GRAD_ACCUM,
    seed: int = STEP41_SEED,
    waxal_repeat: int = STEP41_WAXAL_REPEAT,
    jw_repeat: int = STEP41_JW_REPEAT,
    jw_dataset_name: str = STEP41_JW_DATASET_NAME,
    resume_from_checkpoint: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build locked Step 4.1 Full-SFT `train_config.json` & balanced `data_config.json`."""
    train_cfg, data_cfg = W4P.build_arm_a_train_config(
        init_checkpoint_dir=init_checkpoint_dir,
        output_dir=output_dir,
        waxal_train_lst=waxal_train_lst,
        jw_train_lst=jw_train_lst,
        dev_lst=dev_lst,
        steps=steps,
        save_steps=save_steps,
        eval_steps=eval_steps,
        keep_last_n_checkpoints=keep_last_n_checkpoints,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        batch_tokens=batch_tokens,
        gradient_accumulation_steps=gradient_accumulation_steps,
        seed=seed,
        waxal_repeat=waxal_repeat,
        jw_repeat=jw_repeat,
        jw_dataset_name=jw_dataset_name,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    assert train_cfg["use_lora"] is False
    assert train_cfg["lr_scheduler_type"] == "cosine"
    assert int(train_cfg["keep_last_n_checkpoints"]) >= 4, (
        "Step 4.1 requires keep_last_n_checkpoints >= 4 so s500/s1000 are not pruned before sync/eval"
    )
    return train_cfg, data_cfg


# ---------------------------------------------------------------------------
# 4. Adaptive Stage-3B CF-40 Selector, Ladder Summarizer & Ear-Check Exporter
# ---------------------------------------------------------------------------
def _parse_step_num(name: str) -> int:
    m = re.search(r"s(\d+)$", str(name))
    return int(m.group(1)) if m else 0


def rank_stage3a_checkpoints(
    ckpt_metrics: Mapping[str, Mapping[str, Any]],
    *,
    cer_gate_pct: float = STEP41_CF40_CER_GATE_PCT,
) -> list[str]:
    """Rank Step 4.1 ladder checkpoints after Stage 3A (Eval-30 + Accent Gate v2).

    Prefers checkpoints clearing `cer_pct <= cer_gate_pct`, then ranks descending by
    `native_accent_score + asante_24_tone_bacc_2class`, tie-breaking by lower CER and higher step.
    """
    names = list(ckpt_metrics.keys())

    def _sort_key(name: str) -> tuple[int, float, float, int]:
        m = ckpt_metrics[name]
        cer = m.get("cer_pct")
        cer_val = float(cer) if cer is not None and math.isfinite(float(cer)) else 999.0
        cer_ok = 1 if cer_val <= float(cer_gate_pct) else 0
        acc = m.get("native_accent_score")
        acc_val = float(acc) if acc is not None and math.isfinite(float(acc)) else 0.0
        bacc = m.get("asante_24_tone_bacc_2class")
        if bacc is None:
            bacc = m.get("tone_bacc_2class")
        bacc_val = float(bacc) if bacc is not None and math.isfinite(float(bacc)) else 0.0
        return (cer_ok, acc_val + bacc_val, -cer_val, _parse_step_num(name))

    return sorted(names, key=_sort_key, reverse=True)


def select_stage3b_cf40_plan(
    ckpt_metrics: Mapping[str, Mapping[str, Any]],
    *,
    cer_gate_pct: float = STEP41_CF40_CER_GATE_PCT,
    always_include: str = "arm_a_s2000",
    top_k_mandatory: int = 2,
) -> dict[str, Any]:
    """Select Stage-3B CF-40 execution order under `CU_CAP = 18.0`:
      - `mandatory`: Top-2 Stage-3A checkpoints (always includes `arm_a_s2000` if present).
      - `optional`: Remaining checkpoints (#3, #4) run automatically if `remaining_cu >= 1.50`.
    """
    ranked = rank_stage3a_checkpoints(ckpt_metrics, cer_gate_pct=cer_gate_pct)
    k = max(1, min(int(top_k_mandatory), len(ranked)))
    mandatory = list(ranked[:k])
    if always_include in ranked and always_include not in mandatory:
        if len(mandatory) >= 2:
            mandatory[-1] = always_include
        else:
            mandatory.append(always_include)
    optional = [c for c in ranked if c not in mandatory]
    return {
        "ranked": ranked,
        "mandatory": mandatory,
        "optional": optional,
        "full_order": mandatory + optional,
        "cer_gate_pct": float(cer_gate_pct),
        "always_include": str(always_include),
    }


def _extract_ckpt_metrics(spec: Mapping[str, Path | str | None]) -> dict[str, Any]:
    ev_j = (
        json.loads(Path(spec["eval_json"]).read_text(encoding="utf-8"))
        if spec.get("eval_json") and Path(str(spec["eval_json"])).is_file()
        else None
    )
    cf_j = (
        json.loads(Path(spec["cf40_json"]).read_text(encoding="utf-8"))
        if spec.get("cf40_json") and Path(str(spec["cf40_json"])).is_file()
        else None
    )
    ac_j = (
        json.loads(Path(spec["accent_json"]).read_text(encoding="utf-8"))
        if spec.get("accent_json") and Path(str(spec["accent_json"])).is_file()
        else None
    )
    return {
        **W4P._extract_eval30_metrics(ev_j),
        **W4P._extract_cf40_metrics(cf_j),
        **W4P._extract_accent_metrics(ac_j),
    }


def decide_step41_ladder_outcome(
    ckpt_metrics: Mapping[str, Mapping[str, Any]],
    *,
    baseline_key: str = STEP41_BASELINE_NAME,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare Step 4.1 ladder (`s500..s2000`) against Step 4.0 `arm_a_s400` baseline,
    pick Top-2 checkpoints (`top1`, `runner_up`), and compute deltas vs `s400`."""
    thr = dict(STEP41_PROMOTION_THRESHOLDS)
    if thresholds:
        thr.update({str(k): float(v) for k, v in thresholds.items()})

    ladder_candidates = {k: v for k, v in ckpt_metrics.items() if k != baseline_key}
    if not ladder_candidates:
        raise ValueError("decide_step41_ladder_outcome requires at least one Step 4.1 ladder checkpoint")

    def _f(m: Mapping[str, Any], k: str) -> float | None:
        v = m.get(k)
        return float(v) if v is not None and math.isfinite(float(v)) else None

    def _final_rank_key(name: str) -> tuple[int, int, float, float, int]:
        m = ladder_candidates[name]
        cer = _f(m, "cer_pct")
        cer_val = cer if cer is not None else 999.0
        cer_ok = 1 if cer_val <= thr["cer_max_pct"] else 0
        cf = _f(m, "cf40_flip_accuracy")
        cf_ok = 1 if (cf is not None and cf >= thr["cf40_flip_min"]) else 0
        acc = _f(m, "native_accent_score") or 0.0
        bacc = _f(m, "asante_24_tone_bacc_2class")
        if bacc is None:
            bacc = _f(m, "tone_bacc_2class") or 0.0
        composite = acc + bacc + 0.5 * (cf or 0.0)
        return (cer_ok, cf_ok, composite, -cer_val, _parse_step_num(name))

    ranked = sorted(ladder_candidates.keys(), key=_final_rank_key, reverse=True)
    top1 = ranked[0]
    runner_up = ranked[1] if len(ranked) >= 2 else None
    m1 = ladder_candidates[top1]
    base = ckpt_metrics.get(baseline_key) or {}

    def _delta(key: str) -> float | None:
        v1, v0 = _f(m1, key), _f(base, key)
        if v1 is None or v0 is None:
            return None
        return round(v1 - v0, 5)

    deltas_vs_s400 = {
        "native_accent_score": _delta("native_accent_score"),
        "asante_24_tone_bacc_2class": _delta("asante_24_tone_bacc_2class"),
        "unit_r": _delta("unit_r"),
        "cer_pct": _delta("cer_pct"),
        "cf40_flip_accuracy": _delta("cf40_flip_accuracy"),
        "cf40_signed_delta_f0_st": _delta("cf40_signed_delta_f0_st"),
        "griot_atr_eo_conf_rate": _delta("griot_atr_eo_conf_rate"),
        "hnr_db": _delta("hnr_db"),
    }

    top1_acc = _f(m1, "native_accent_score")
    top1_cf = _f(m1, "cf40_flip_accuracy")
    top1_cer = _f(m1, "cer_pct")
    acc_ok = top1_acc is not None and top1_acc >= thr["native_accent_min"]
    cf_ok = top1_cf is not None and top1_cf >= thr["cf40_flip_min"]
    cer_ok = top1_cer is not None and top1_cer <= thr["cer_max_pct"]

    d_acc = deltas_vs_s400["native_accent_score"]
    d_bacc = deltas_vs_s400["asante_24_tone_bacc_2class"]
    no_accent_regression = (d_acc is None) or (d_acc >= -0.02)
    improved_over_s400 = (
        not base
        or (
            no_accent_regression
            and (
                (d_acc is not None and d_acc >= 0.0)
                or (d_bacc is not None and d_bacc > 0.0)
            )
        )
    )

    if acc_ok and cf_ok and cer_ok and improved_over_s400:
        verdict = "SCALE_PROMOTE_WINNER"
        summary_msg = (
            f"{top1} cleared native accent ({top1_acc:.3f}), CF-40 ({top1_cf:.3f}), and CER ({top1_cer:.2f}%) "
            f"gates; confirm with matched 7-clip ear-check against s400 and {runner_up or 'ladder'}."
        )
    elif cer_ok and improved_over_s400:
        verdict = "SCALE_IMPROVED_PENDING_EAR_CHECK"
        summary_msg = (
            f"{top1} improved over {baseline_key} while holding CER <= {thr['cer_max_pct']:.1f}%; "
            "review full metrics and 7-clip ear-check shortlist before promotion."
        )
    else:
        verdict = "SCALE_REGRESSED_HOLD_S400"
        summary_msg = (
            f"No Step 4.1 checkpoint cleanly beat {baseline_key} within CER/CF-40/accent gates; "
            "inspect per-step ladder metrics and ear-check WAVs."
        )

    return {
        "verdict": verdict,
        "top1_checkpoint": top1,
        "runner_up_checkpoint": runner_up,
        "top2_checkpoints": [c for c in (top1, runner_up) if c is not None],
        "ranked_ladder": ranked,
        "baseline_checkpoint": baseline_key if base else None,
        "deltas_top1_vs_s400": deltas_vs_s400,
        "gates": {"accent_ok": acc_ok, "cf40_ok": cf_ok, "cer_ok": cer_ok},
        "thresholds": thr,
        "summary": summary_msg,
    }


def export_step41_ear_check_wavs(
    ckpt_wav_dirs: Mapping[str, Path | str],
    out_dir: Path | str,
    *,
    top2_checkpoints: Sequence[str],
    baseline_key: str = STEP41_BASELINE_NAME,
    ear_ks: Sequence[int] = STEP41_EAR_CHECK_KS,
    require_all_7: bool = True,
    expected_sr: int = STEP41_EAR_CHECK_SR,
) -> dict[str, Any]:
    """Export matched 7-clip (`k011, k100, k106, k124, k172, k182, k189`) 24 kHz ear-check WAVs:
      1. Archive every evaluated checkpoint (plus `s400` if supplied) in `out_dir/k{k:03d}_{ckpt}.wav`
      2. Focused Top-2 shortlist in `out_dir/shortlist_triplets/` (`s400_base` + `top1` + `runner_up`)
         with deterministic `blind_key.json` and `ear_test_manifest.json`.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    shortlist_dir = out_p / "shortlist_triplets"
    shortlist_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full archive using Step 4.0's proven atomic exporter
    archive_manifest = W4P.export_matched_ear_check_wavs(
        ckpt_wav_dirs,
        out_p,
        ear_ks=ear_ks,
        require_all_7=require_all_7,
    )

    # Verify 24 kHz sample rate on exported WAVs
    sample_rates: dict[str, int] = {}
    for ckpt_name, files in archive_manifest["exported_by_arm"].items():
        for fname in files:
            info = sf.info(str(out_p / fname))
            sr_val = int(info.samplerate)
            sample_rates[fname] = sr_val
            if expected_sr and sr_val != int(expected_sr):
                raise ValueError(
                    f"Ear-check WAV {fname} has sample rate {sr_val} Hz (expected {expected_sr} Hz)"
                )

    # 2. Focused Top-2 shortlist (+ baseline s400 if available)
    shortlist_roles: list[tuple[str, str]] = []
    if baseline_key in ckpt_wav_dirs:
        shortlist_roles.append(("s400_base", baseline_key))
    if len(top2_checkpoints) >= 1 and top2_checkpoints[0] in ckpt_wav_dirs:
        shortlist_roles.append(("top1", str(top2_checkpoints[0])))
    if len(top2_checkpoints) >= 2 and top2_checkpoints[1] in ckpt_wav_dirs:
        shortlist_roles.append(("runner_up", str(top2_checkpoints[1])))

    shortlist_exported: dict[str, list[str]] = {}
    for role, ckpt_name in shortlist_roles:
        role_files: list[str] = []
        for k in ear_ks:
            src_f = out_p / f"k{int(k):03d}_{ckpt_name}.wav"
            if not src_f.is_file():
                continue
            dst_name = f"k{int(k):03d}_{role}.wav"
            W4P.copy_file_atomic(src_f, shortlist_dir / dst_name)
            role_files.append(dst_name)
        shortlist_exported[role] = role_files

    blind_key = {
        "schema_version": "wave4_step41_ear_shortlist_v1",
        "ear_check_ks": [int(k) for k in ear_ks],
        "expected_sr": int(expected_sr),
        "role_to_checkpoint": {role: ckpt for role, ckpt in shortlist_roles},
        "shortlist_files": shortlist_exported,
    }
    W4P.write_json_atomic(shortlist_dir / "blind_key.json", blind_key)

    merged_manifest = {
        **archive_manifest,
        "expected_sr": int(expected_sr),
        "verified_sample_rates_hz": sorted(set(sample_rates.values())),
        "top2_checkpoints": list(top2_checkpoints),
        "shortlist_roles": {role: ckpt for role, ckpt in shortlist_roles},
        "shortlist_files": shortlist_exported,
    }
    W4P.write_json_atomic(out_p / "ear_test_manifest.json", merged_manifest)
    return merged_manifest


def summarize_step41(
    *,
    ckpt_inputs: Mapping[str, Mapping[str, Path | str | None]],
    out_dir: Path | str,
    ear_out_dir: Path | str | None = None,
    baseline_key: str = STEP41_BASELINE_NAME,
    require_all_7: bool = True,
) -> dict[str, Any]:
    """Unified Step 4.1 checkpoint-ladder summarizer (`s400` vs `s500/s1000/s1500/s2000`)
    + matched 7-clip 24 kHz ear-check WAV export for the Top-2 checkpoints."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    ckpt_metrics: dict[str, dict[str, Any]] = {}
    ckpt_wav_dirs: dict[str, Path] = {}
    for name, spec in ckpt_inputs.items():
        ckpt_metrics[str(name)] = _extract_ckpt_metrics(spec)
        if spec.get("eval_wav_dir") and Path(str(spec["eval_wav_dir"])).is_dir():
            ckpt_wav_dirs[str(name)] = Path(str(spec["eval_wav_dir"]))

    decision = decide_step41_ladder_outcome(ckpt_metrics, baseline_key=baseline_key)
    ear_manifest = None
    if ear_out_dir is not None and ckpt_wav_dirs:
        ear_manifest = export_step41_ear_check_wavs(
            ckpt_wav_dirs,
            ear_out_dir,
            top2_checkpoints=decision["top2_checkpoints"],
            baseline_key=baseline_key,
            ear_ks=STEP41_EAR_CHECK_KS,
            require_all_7=require_all_7,
        )

    summary = {
        "schema_version": "wave4_step41_summary_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoints": ckpt_metrics,
        "decision": decision,
        "ear_check_manifest": ear_manifest,
    }
    W4P.write_json_atomic(out_p / "step41_summary.json", summary)

    def _fmt(val: Any, fmt: str = ".4f") -> str:
        if val is None:
            return "—"
        if isinstance(val, int):
            return str(val)
        return format(float(val), fmt)

    ordered_names = [n for n in (baseline_key, *STEP41_LADDER_NAMES) if n in ckpt_metrics]
    for extra in ckpt_metrics:
        if extra not in ordered_names:
            ordered_names.append(extra)

    md_lines = [
        f"# Wave 4 Step 4.1 Arm A Scaled Multi-Speaker Summary (`{decision['verdict']}`)",
        "",
        f"- **Top-1 Checkpoint:** `{decision['top1_checkpoint']}`",
        f"- **Runner-Up Checkpoint:** `{decision['runner_up_checkpoint']}`",
        f"- **Verdict Summary:** {decision['summary']}",
        "",
        "| Checkpoint | Accent (Asante-24) | Griot ATR ɛ/ɔ Conf | Diphthong (Bark) | nPVI-V | Asante-24 BAcc | Unit r | Griot CER% | CF-40 Flip | CF-40 ΔF0 (st) | HNR (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ordered_names:
        m = ckpt_metrics[name]
        tag = f"`{name}`" + (" **(Top-1)**" if name == decision["top1_checkpoint"] else (" *(Runner-up)*" if name == decision["runner_up_checkpoint"] else ""))
        md_lines.append(
            f"| {tag} | {_fmt(m.get('native_accent_score'), '.3f')} | "
            f"{_fmt(m.get('griot_atr_eo_conf_rate'), '.3f')} | "
            f"{_fmt(m.get('vowel_diphthong_bark'), '.3f')} | {_fmt(m.get('rhythm_npvi_v'), '.1f')} | "
            f"{_fmt(m.get('asante_24_tone_bacc_2class'), '.4f')} | {_fmt(m.get('unit_r'), '.4f')} | "
            f"{_fmt(m.get('cer_pct'), '.2f')} | {_fmt(m.get('cf40_flip_accuracy'), '.3f')} | "
            f"{_fmt(m.get('cf40_signed_delta_f0_st'), '+.2f')} | {_fmt(m.get('hnr_db'), '.2f')} |"
        )

    deltas = decision["deltas_top1_vs_s400"]
    if any(v is not None for v in deltas.values()):
        md_lines.extend(
            [
                "",
                f"## Top-1 (`{decision['top1_checkpoint']}`) Deltas vs Step 4.0 `{baseline_key}`",
                "",
                f"- Accent Score: `{_fmt(deltas.get('native_accent_score'), '+.4f')}`",
                f"- Griot ATR ɛ/ɔ Confusion: `{_fmt(deltas.get('griot_atr_eo_conf_rate'), '+.4f')}`",
                f"- Asante-24 Tone BAcc: `{_fmt(deltas.get('asante_24_tone_bacc_2class'), '+.4f')}`",
                f"- Griot CER (%): `{_fmt(deltas.get('cer_pct'), '+.2f')}`",
                f"- CF-40 Flip Accuracy: `{_fmt(deltas.get('cf40_flip_accuracy'), '+.4f')}`",
                f"- CF-40 ΔF0 (st): `{_fmt(deltas.get('cf40_signed_delta_f0_st'), '+.2f')}`",
            ]
        )

    W4P.write_text_atomic(out_p / "step41_summary.md", "\n".join(md_lines) + "\n")
    return summary


# ---------------------------------------------------------------------------
# 5. CLI Subcommands
# ---------------------------------------------------------------------------
def cmd_prepare_jw_shard(args: argparse.Namespace) -> int:
    sdir = Path(args.shard_out_dir)
    if not args.force and is_shard_done(sdir):
        print(json.dumps({"status": "skipped_done", "shard_idx": args.shard_idx, "shard_dir": str(sdir)}, indent=2))
        return 0

    pq_path: Path
    if args.parquet_file:
        pq_path = Path(args.parquet_file)
    else:
        from huggingface_hub import hf_hub_download

        rel = jw_shard_relpath(args.shard_idx, args.total_shards)
        pq_path = Path(hf_hub_download(W4P.JW_TWI_REPO, rel, repo_type="dataset"))

    excl = W4P.build_wave4_exclusion_index(
        waxal_test_file=args.waxal_aka_test_file,
        eval_30_path=args.eval30_json,
        eval_220_path=args.eval220_tsv,
        cf40_path=args.cf40_json,
        load_waxal_test=not bool(args.no_exclude_waxal_test),
    )
    stats = prepare_single_jw_shard(
        parquet_path=pq_path,
        shard_idx=args.shard_idx,
        out_shard_dir=sdir,
        excl=excl,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        max_workers=args.max_workers,
        limit=args.limit,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_build_shard_atomic_input(args: argparse.Namespace) -> int:
    res = build_shard_atomic_jsonl(
        args.v3_tagged_jsonl,
        args.out_atomic_jsonl,
        language_id=args.language_id,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_finalize_jw_shard(args: argparse.Namespace) -> int:
    marker = finalize_shard_done_marker(
        args.shard_dir,
        shard_idx=args.shard_idx,
        source=args.source,
        cleanup_flac_dir=args.cleanup_flac_dir,
        rebuild_lst=bool(args.rebuild_lst),
    )
    print(json.dumps(marker, indent=2))
    return 0


def cmd_import_step40_shards(args: argparse.Namespace) -> int:
    if not args.force and is_shard_done(args.dst_shard_dir):
        print(json.dumps({"status": "skipped_done", "shard_dir": str(args.dst_shard_dir)}, indent=2))
        return 0
    marker = import_step40_reused_shards(args.step40_jw_tokens_dir, args.dst_shard_dir)
    print(json.dumps(marker, indent=2))
    return 0


def cmd_combine_jw_shards(args: argparse.Namespace) -> int:
    res = combine_shard_manifests(args.shard_dirs, args.out_lst)
    if args.out_stats_json:
        W4P.write_json_atomic(args.out_stats_json, res)
    print(json.dumps(res, indent=2))
    return 0


def cmd_build_step41_config(args: argparse.Namespace) -> int:
    train_cfg, data_cfg = build_step41_arm_a_configs(
        init_checkpoint_dir=args.init_ckpt,
        output_dir=args.train_out_dir,
        waxal_train_lst=args.waxal_train_lst,
        jw_train_lst=args.jw_train_lst,
        dev_lst=args.dev_lst,
        steps=args.steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        keep_last_n_checkpoints=args.keep_last_n_checkpoints,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        batch_tokens=args.batch_tokens,
        gradient_accumulation_steps=args.grad_accum,
        seed=args.seed,
        waxal_repeat=args.waxal_repeat,
        jw_repeat=args.jw_repeat,
        jw_dataset_name=args.jw_dataset_name,
        resume_from_checkpoint=args.resume_from,
    )
    out_p = Path(args.config_out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tc_p = W4P.write_json_atomic(out_p / "train_config.json", train_cfg)
    dc_p = W4P.write_json_atomic(out_p / "data_config.json", data_cfg)
    print(json.dumps({"status": "ok", "train_config": str(tc_p), "data_config": str(dc_p)}, indent=2))
    return 0


def cmd_select_stage3b_cf40(args: argparse.Namespace) -> int:
    ckpt_metrics: dict[str, dict[str, Any]] = {}
    for step in STEP41_CHECKPOINT_LADDER:
        ev_p = getattr(args, f"s{step}_eval", None)
        ac_p = getattr(args, f"s{step}_accent", None)
        if ev_p or ac_p:
            ckpt_metrics[f"arm_a_s{step}"] = _extract_ckpt_metrics({"eval_json": ev_p, "accent_json": ac_p})
    if not ckpt_metrics:
        raise SystemExit("error: provide at least one checkpoint's --s*-eval / --s*-accent path")
    plan = select_stage3b_cf40_plan(
        ckpt_metrics,
        cer_gate_pct=args.cer_gate_pct,
        always_include=args.always_include,
        top_k_mandatory=args.top_k,
    )
    if args.out_json:
        W4P.write_json_atomic(args.out_json, plan)
    print(json.dumps(plan, indent=2))
    return 0


def cmd_summarize_step41(args: argparse.Namespace) -> int:
    ckpt_inputs: dict[str, dict[str, str | None]] = {}
    for step in (400, *STEP41_CHECKPOINT_LADDER):
        key = f"arm_a_s{step}"
        ev = getattr(args, f"s{step}_eval", None)
        cf = getattr(args, f"s{step}_cf40", None)
        ac = getattr(args, f"s{step}_accent", None)
        wd = getattr(args, f"s{step}_wav_dir", None)
        if any(x is not None for x in (ev, cf, ac, wd)):
            ckpt_inputs[key] = {
                "eval_json": ev,
                "cf40_json": cf,
                "accent_json": ac,
                "eval_wav_dir": wd,
            }
    if not ckpt_inputs:
        raise SystemExit("error: provide at least one checkpoint's eval/cf40/accent inputs")
    summary = summarize_step41(
        ckpt_inputs=ckpt_inputs,
        out_dir=args.out_dir,
        ear_out_dir=args.ear_out_dir,
        baseline_key=STEP41_BASELINE_NAME,
        require_all_7=not bool(args.allow_partial_ear_check),
    )
    print(json.dumps(summary["decision"], indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("prepare-jw-shard", help="Filter & parallel-decode one jw_twi parquet shard (resume-safe)")
    ps.add_argument("--shard-idx", type=int, required=True)
    ps.add_argument("--total-shards", type=int, default=STEP41_JW_TOTAL_SHARDS)
    ps.add_argument("--parquet-file", default=None)
    ps.add_argument("--shard-out-dir", required=True)
    ps.add_argument("--waxal-aka-test-file", default=None)
    ps.add_argument("--eval30-json", default=str(W4P.DEFAULT_EVAL30_PATH))
    ps.add_argument("--eval220-tsv", default=str(W4P.DEFAULT_EVAL220_PATH))
    ps.add_argument("--cf40-json", default=str(W4P.DEFAULT_CF40_PATH))
    ps.add_argument("--no-exclude-waxal-test", action="store_true")
    ps.add_argument("--min-sec", type=float, default=1.0)
    ps.add_argument("--max-sec", type=float, default=20.0)
    ps.add_argument("--max-workers", type=int, default=4)
    ps.add_argument("--limit", type=int, default=0)
    ps.add_argument("--force", action="store_true")

    pa = sub.add_parser("build-shard-atomic-input", help="Convert V3-tagged shard JSONL to OmniVoice atomic input JSONL")
    pa.add_argument("--v3-tagged-jsonl", required=True)
    pa.add_argument("--out-atomic-jsonl", required=True)
    pa.add_argument("--language-id", default=W2.OMNIVOICE_LANG_ID)

    pf = sub.add_parser("finalize-jw-shard", help="Validate extracted shard tars/jsonls, clean temp FLACs & write _DONE.json")
    pf.add_argument("--shard-dir", required=True)
    pf.add_argument("--shard-idx", required=True)
    pf.add_argument("--source", default="step41_extracted")
    pf.add_argument("--cleanup-flac-dir", default=None)
    pf.add_argument("--rebuild-lst", action="store_true", help="Force rebuilding data_v3_2cl_atomic.lst instead of reusing an existing one")

    pi = sub.add_parser("import-step40-shards", help="Import & relocate Step 4.0 shards 0..3 read-only with _DONE.json")
    pi.add_argument("--step40-jw-tokens-dir", required=True)
    pi.add_argument("--dst-shard-dir", required=True)
    pi.add_argument("--force", action="store_true")

    pc = sub.add_parser("combine-jw-shards", help="Combine completed per-shard .lst files into local-SSD combined .lst")
    pc.add_argument("--shard-dirs", nargs="+", required=True)
    pc.add_argument("--out-lst", required=True)
    pc.add_argument("--out-stats-json", default=None)

    pbc = sub.add_parser("build-step41-config", help="Write Step 4.1 Arm A Full-SFT train_config.json & balanced data_config.json")
    pbc.add_argument("--init-ckpt", required=True)
    pbc.add_argument("--train-out-dir", required=True)
    pbc.add_argument("--waxal-train-lst", required=True)
    pbc.add_argument("--jw-train-lst", required=True)
    pbc.add_argument("--dev-lst", default=None)
    pbc.add_argument("--config-out-dir", required=True)
    pbc.add_argument("--steps", type=int, default=STEP41_TRAIN_STEPS)
    pbc.add_argument("--save-steps", type=int, default=STEP41_SAVE_STEPS)
    pbc.add_argument("--eval-steps", type=int, default=STEP41_EVAL_STEPS)
    pbc.add_argument("--keep-last-n-checkpoints", type=int, default=STEP41_KEEP_LAST_N_CHECKPOINTS)
    pbc.add_argument("--lr", type=float, default=STEP41_LR)
    pbc.add_argument("--warmup-ratio", type=float, default=STEP41_WARMUP_RATIO)
    pbc.add_argument("--batch-tokens", type=int, default=STEP41_BATCH_TOKENS)
    pbc.add_argument("--grad-accum", type=int, default=STEP41_GRAD_ACCUM)
    pbc.add_argument("--seed", type=int, default=STEP41_SEED)
    pbc.add_argument("--waxal-repeat", type=int, default=STEP41_WAXAL_REPEAT)
    pbc.add_argument("--jw-repeat", type=int, default=STEP41_JW_REPEAT)
    pbc.add_argument("--jw-dataset-name", default=STEP41_JW_DATASET_NAME)
    pbc.add_argument("--resume-from", default=None)

    p3b = sub.add_parser("select-stage3b-cf40", help="Rank Stage-3A checkpoints and emit Stage-3B CF-40 execution plan")
    p3b.add_argument("--cer-gate-pct", type=float, default=STEP41_CF40_CER_GATE_PCT)
    p3b.add_argument("--always-include", default="arm_a_s2000")
    p3b.add_argument("--top-k", type=int, default=2)
    p3b.add_argument("--out-json", default=None)
    for step in STEP41_CHECKPOINT_LADDER:
        p3b.add_argument(f"--s{step}-eval", dest=f"s{step}_eval", default=None)
        p3b.add_argument(f"--s{step}-accent", dest=f"s{step}_accent", default=None)

    psum = sub.add_parser("summarize-step41", help="Unified Step 4.1 summary (s400 vs s500..s2000) + Top-2 7-clip WAV export")
    psum.add_argument("--out-dir", required=True)
    psum.add_argument("--ear-out-dir", default=None)
    psum.add_argument("--allow-partial-ear-check", action="store_true")
    for step in (400, *STEP41_CHECKPOINT_LADDER):
        psum.add_argument(f"--s{step}-eval", dest=f"s{step}_eval", default=None)
        psum.add_argument(f"--s{step}-cf40", dest=f"s{step}_cf40", default=None)
        psum.add_argument(f"--s{step}-accent", dest=f"s{step}_accent", default=None)
        psum.add_argument(f"--s{step}-wav-dir", dest=f"s{step}_wav_dir", default=None)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dispatch = {
        "prepare-jw-shard": cmd_prepare_jw_shard,
        "build-shard-atomic-input": cmd_build_shard_atomic_input,
        "finalize-jw-shard": cmd_finalize_jw_shard,
        "import-step40-shards": cmd_import_step40_shards,
        "combine-jw-shards": cmd_combine_jw_shards,
        "build-step41-config": cmd_build_step41_config,
        "select-stage3b-cf40": cmd_select_stage3b_cf40,
        "summarize-step41": cmd_summarize_step41,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
