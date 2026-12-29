"""Comprehensive CPU unit tests for Stage 3.2a Contrastive VRPO Pair Pipeline & Step 3.2 Summary.

Covers all 6 domains with pure synthetic fixtures (zero GPU, zero Drive, zero heavy ML imports):
  1. Import purity (zero torch/transformers/librosa/pandas/parselmouth at top level) & constants.
  2. `build-pair-prompt-pool`: 4-layer anti-leakage (Eval-30, CF-40 both sides, WAXAL val,
     `--exclude-prompts-jsonl`), pure 2-class Unicode (zero `↓` and zero `ꜜ`), determinism.
  3. `build-pair-rollout-manifest`: `N=400 × K=6 = 2,400` jobs across `8` chunks of `50`,
     `base_seed=32000`, `save_tokens=True`, `denoise=False`, `chunk_XXX_manifest.json`.
  4. `mine-contrastive-pairs`: strict token hygiene on BOTH winner & loser (calibrated defaults
     `6.0 / 0.55 / 25.0 / 0.16 / 0.35 / T>=12`), winner gates, strict same-`(prompt_id, ref_id,
     toned_text)` pairing, Tier 1–4 priority & weights, Amos `--ear-pairs-jsonl` (`human_ear_ab`,
     weight `2.00`), `--max-pairs-per-prompt` (1 & 2), and `paired_token_files.json`.
  5. `pack-vrpo-pairs` & `verify-vrpo-pairs`: `--tokens-dir` remapping, bit-exact deterministic
     `.tar` shards, 3 members/pair, exact JSON schema (`language="tw"`), SHA-256 verification,
     tamper checks, and 4-layer anti-leakage rejection (non-zero exit).
  6. `summarize-step32` & `format_step32_summary_md`: reuses `wave3_score_batch` promotion gates,
     computes `fante_6` & per-clip Tier-4 breakdown from per-clip CSVs when omitted from `slices`,
     verifies real `raft_s200` forensic CSV if present, and tests `PROMOTE`, `PARTIAL_IMPROVEMENT`,
     and `HOLD_RAFT_S200`.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_toned_tts as W2  # noqa: E402
import wave3_vrpo_pairs as W3V  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic Fixtures & Helpers
# ---------------------------------------------------------------------------
_TONED_WORDS: tuple[str, ...] = (
    "pápá",
    "kòfí",
    "àdùàné",
    "fíé",
    "ǹsúó",
    "àfúòm",
    "mààmé",
    "ǹnípá",
    "kùkùó",
    "kyìnííɛ́",
    "bɔ́rɔ́dèɛ̀",
    "àbòrɔ́fó",
    "àbìbífó",
    "ǹtàmá",
    "àkwàǹtùó",
    "sìká",
    "àdwùmà",
    "kàsá",
    "àhòmà",
    "ǹkùrɔ́fó",
    "àdàǹfó",
    "àkwàdáá",
    "ɔ̀hɛ́né",
    "àkòkɔ́",
    "ǹtɔ̀súó",
    "bààkó",
    "ǹnán",
    "gyìnà",
    "kùtà",
    "àdéɛ̀",
    "ǹsám",
    "àhyìá",
)


def _make_toned_sentence(seed_idx: int, n_words: int = 12) -> str:
    """Create a unique, pure 2-class Unicode Asante sentence with exact `n_words` words."""
    rng = np.random.default_rng(32000 + seed_idx * 131 + n_words)
    idxs = rng.choice(len(_TONED_WORDS), size=n_words, replace=n_words > len(_TONED_WORDS))
    words = [_TONED_WORDS[int(i)] for i in idxs]
    syls = ("bá", "dà", "fá", "gà", "ká", "mà", "ná", "pá", "sá", "tà")
    a = syls[(seed_idx // 100) % len(syls)]
    b = syls[(seed_idx // 10) % len(syls)]
    c = syls[seed_idx % len(syls)]
    words[-1] = f"{a}{b}{c}"
    return " ".join(words) + "."


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _make_candidate_and_telemetry(
    tmp_path: Path,
    cand_id: str,
    prompt_id: str,
    *,
    seed: int = 1,
    n_frames: int = 100,
    ref_id: str = "waxal_s4_twi_968",
    text: str = "Pápá yɛ́ àdùàné wɔ̀ fíé.",
    slot: int = 0,
    chunk_idx: int = 0,
    tokens_subdir: str = "tokens",
    token_shape: tuple[int, ...] | None = None,
    token_dtype: Any = np.int16,
    token_set_val: int | None = None,
    fixed_array: np.ndarray | None = None,
    cand_overrides: dict[str, Any] | None = None,
    tel_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    if fixed_array is not None:
        arr = np.array(fixed_array, copy=True)
    else:
        rng = np.random.default_rng(seed)
        shape = token_shape if token_shape is not None else (8, n_frames)
        arr = rng.integers(0, 1024, size=shape).astype(token_dtype)
        if token_set_val is not None:
            arr[0, 0] = token_set_val

    tok_dir = tmp_path / tokens_subdir
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_p = tok_dir / f"{cand_id}.npy"
    np.save(tok_p, arr)

    eff_frames = int(arr.shape[1]) if arr.ndim == 2 else n_frames
    raw_dur = round(float(eff_frames) / 25.0, 4)
    trim_dur = round(max(0.1, raw_dur - 0.20), 4)

    cand: dict[str, Any] = {
        "job_id": cand_id,
        "prompt_id": prompt_id,
        "slot": slot,
        "chunk_idx": chunk_idx,
        "ref_id": ref_id,
        "text": text,
        "untoned_text": W2.strip_surface_tones(text),
        "wav_path": str(tmp_path / "wavs" / f"{cand_id}.wav"),
        "token_path": str(tok_p),
        "error": "",
        "cer_pct": 5.0,
        "pitch_glitch_rate": 0.0015,
        "octave_jump_count": 0,
        "hnr_db": 16.5,
        "tier4_pass_count": 6,
        "cmd_tone_bacc_2class": 0.82,
        "cmd_hl_delta_st": 3.1,
        "bo8_composite_score": 0.85,
        "tail_char_cer_18": 8.0,
        "max_bigram_repeat_excess": 0,
        "is_hard_tail_cliff": False,
    }
    if cand_overrides:
        cand.update(cand_overrides)

    tel: dict[str, Any] = {
        "job_id": cand_id,
        "prompt_id": prompt_id,
        "ref_id": ref_id,
        "chunk_idx": chunk_idx,
        "status": "ok",
        "wav_path": cand["wav_path"],
        "token_path": str(tok_p),
        "token_capture_ok": True,
        "token_chunks": 1,
        "token_meta": {"token_chunks": 1, "stripped_prompt_frames": 0},
        "raw_duration_s": raw_dur,
        "trimmed_duration_s": trim_dur,
        "trim_removed_s": round(raw_dur - trim_dur, 4),
        "trim_kept_ratio": round(trim_dur / max(raw_dur, 1e-6), 4),
        "raw_tail_max_20ms_drop_db": 11.0,
        "raw_is_hard_tail_cliff": False,
        "tail_max_20ms_drop_db": 11.0,
        "is_hard_tail_cliff": False,
    }
    if tel_overrides:
        tel.update(tel_overrides)

    return cand, tel, arr


def _make_synthetic_per_clip_csv(
    path: Path,
    *,
    fante_bacc: float = 0.68,
    asante_bacc: float = 0.74,
    glitch_pass_n: int = 24,
    octave_jumps_per_clip: dict[int, int] | None = None,
) -> Path:
    """Create a 30-row Eval-30 per-clip CSV matching `eval30_single_take_per_clip.csv` schema."""
    locked_ks = (
        1, 11, 24, 27, 41, 45, 58, 61, 86, 96,
        100, 102, 106, 116, 124, 125, 137, 138, 153, 159,
        171, 172, 173, 177, 182, 183, 185, 189, 194, 211,
    )
    oct_map = octave_jumps_per_clip or {}
    rows: list[dict[str, Any]] = []
    for idx, k in enumerate(locked_ks):
        is_fante = k in W3V.FANTE_6_KS
        is_clean_ear = k in W3V.CLEAN_EAR_6_KS
        p_gl = idx < glitch_pass_n
        t4_cnt = 6 if p_gl else 5
        rows.append(
            {
                "set": "step30_single_take",
                "k": k,
                "id": f"k{k:03d}",
                "tone_bacc_2class": fante_bacc if is_fante else asante_bacc,
                "octave_jump_count": int(oct_map.get(k, 0)),
                "pass_artic_rate": True,
                "pass_rf_range_st": True,
                "pass_rf_resid_sd": True,
                "pass_hnr_db": True,
                "pass_pitch_glitch_rate": p_gl,
                "pass_spectral_slope": True,
                "tier4_pass_count": t4_cnt,
                "tier4_total_checks": 6,
                "tier4_all_pass": bool(t4_cnt == 6),
                "is_fante": is_fante,
                "is_clean_ear_test": is_clean_ear,
                "error": "",
            }
        )
    return _write_csv(path, rows)


# ===========================================================================
# 1. Import Purity & Forensic Constants
# ===========================================================================
def test_top_level_import_purity_and_constants():
    # 1. Static AST audit: scripts/wave3_vrpo_pairs.py itself imports ONLY stdlib + numpy + soundfile + repo helpers
    tree = ast.parse((SCRIPTS_DIR / "wave3_vrpo_pairs.py").read_text(encoding="utf-8"))
    forbidden_ml = {
        "torch",
        "torchaudio",
        "transformers",
        "peft",
        "omnivoice",
        "datasets",
        "accelerate",
        "huggingface_hub",
        "pyarrow",
        "librosa",
        "pandas",
        "parselmouth",
    }
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert not (imported_roots & forbidden_ml), f"Forbidden direct imports in wave3_vrpo_pairs.py: {imported_roots & forbidden_ml}"

    # 2. Subprocess check ensures top-level `import wave3_vrpo_pairs` loads ZERO heavy ML packages
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import wave3_vrpo_pairs; "
        "forbidden = ['torch', 'torchaudio', 'transformers', 'peft', 'omnivoice', 'datasets', 'accelerate']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy ML imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import purity failed: {proc.stderr}"

    assert W3V.RAFT_S200_SHA256 == "a8d507944d30aa53947eae5ecd7c62bdf884a8ec2640b5f767db72c2e8fd1a60"
    assert W3V.DEFAULT_MAX_TRIM_REMOVED_S == 6.0
    assert W3V.DEFAULT_MIN_TRIM_KEPT_RATIO == 0.55
    assert W3V.DEFAULT_MAX_RAW_TAIL_DROP_DB == 25.0
    assert W3V.DEFAULT_MAX_DUR_DIFF_S == 0.16
    assert W3V.DEFAULT_MAX_LENGTH_RATIO_DIFF == 0.35
    assert W3V.DEFAULT_MIN_TOKEN_FRAMES == 12
    assert W3V.PAIR_CATEGORY_WEIGHTS == {
        "human_ear_ab": 2.00,
        "octave_jump": 1.35,
        "pitch_glitch": 1.25,
        "prosody_tier4": 1.00,
        "tone_cer": 1.00,
    }


# ===========================================================================
# 2. build-pair-prompt-pool (4-Layer Anti-Leakage + Exclude Prompts + Zero ↓/ꜜ)
# ===========================================================================
def test_build_pair_prompt_pool_4layer_anti_leakage_and_zero_downstep(tmp_path: Path):
    txts_dir = tmp_path / "waxal_txts"
    txts_dir.mkdir()

    # Build clean pool + injected leaks of every type
    rows: list[dict[str, Any]] = []
    idx = 0
    for wc in (6, 14, 26):
        for _ in range(30):
            idx += 1
            rows.append({"id": f"waxal_{idx:04d}", "text": _make_toned_sentence(idx, wc), "language_id": "twi-asante"})

    eval30_leak = _make_toned_sentence(901, 14)
    cf40_orig_leak = _make_toned_sentence(902, 12)
    cf40_cf_leak = _make_toned_sentence(903, 12)
    val_leak_text = _make_toned_sentence(904, 14)
    prev_raft_text = _make_toned_sentence(905, 14)
    downstep_arrow = "Pápá yɛ́ ↓ àdùàné kɛ̀sɛ́ɛ́ wɔ̀ fíé."
    downstep_mod = "Pápá yɛ́ ꜜàdùàné kɛ̀sɛ́ɛ́ wɔ̀ fíé."
    fante_text = "Mèpɛ́ dɛ́ mèkɔ́ Cape Coast ǹnɛ́ ànɔ̀pá."

    rows.extend(
        [
            {"id": "leak_eval30", "text": eval30_leak},
            {"id": "leak_cf40_orig", "text": cf40_orig_leak},
            {"id": "leak_cf40_cf", "text": cf40_cf_leak},
            {"id": "leak_val_txt", "text": val_leak_text},
            {"id": "val_id_only", "text": _make_toned_sentence(906, 14)},
            {"id": "leak_prev_raft_txt", "text": prev_raft_text},
            {"id": "prev_raft_orig_id", "text": _make_toned_sentence(907, 14)},
            {"id": "bad_arrow_downstep", "text": downstep_arrow},
            {"id": "bad_mod_downstep", "text": downstep_mod},
            {"id": "bad_fante", "text": fante_text, "dialect": "fante"},
        ]
    )
    W2.write_jsonl_atomic(txts_dir / "shard-000000.jsonl", rows)

    eval30_p = tmp_path / "eval30.json"
    eval30_p.write_text(json.dumps([{"k": 100, "text": W2.strip_surface_tones(eval30_leak)}]), encoding="utf-8")

    cf40_p = tmp_path / "cf40.json"
    cf40_p.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "id": "mp01",
                        "original_text": W2.strip_surface_tones(cf40_orig_leak),
                        "counterfactual_text": W2.strip_surface_tones(cf40_cf_leak),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    val_p = W2.write_jsonl_atomic(
        tmp_path / "waxal_val.jsonl",
        [
            {"id": "val_id_only", "text": _make_toned_sentence(950, 14)},
            {"id": "val_other_id", "text": val_leak_text},
        ],
    )
    prev_p = W2.write_jsonl_atomic(
        tmp_path / "raft_prompts_500.jsonl",
        [
            {"prompt_id": "raft_p0001", "orig_id": "prev_raft_orig_id", "text": _make_toned_sentence(951, 14)},
            {"prompt_id": "raft_p0002", "orig_id": "other_999", "text": prev_raft_text},
        ],
    )

    out1 = tmp_path / "pool1.jsonl"
    stats1 = tmp_path / "stats1.json"
    rc1 = W3V.main(
        [
            "build-pair-prompt-pool",
            "--waxal-train-txts-dir", str(txts_dir),
            "--eval30-json", str(eval30_p),
            "--cf40-json", str(cf40_p),
            "--val-jsonl", str(val_p),
            "--exclude-prompts-jsonl", str(prev_p),
            "--n-prompts", "40",
            "--waxal-ratio", "0.75",
            "--seed", "20261232",
            "--out-jsonl", str(out1),
            "--stats-json", str(stats1),
        ]
    )
    assert rc1 == 0
    pool1 = W2.load_jsonl(out1)
    assert len(pool1) == 40

    forbidden_orig_ids = {
        "leak_eval30",
        "leak_cf40_orig",
        "leak_cf40_cf",
        "leak_val_txt",
        "val_id_only",
        "leak_prev_raft_txt",
        "prev_raft_orig_id",
        "bad_arrow_downstep",
        "bad_mod_downstep",
        "bad_fante",
    }
    for row in pool1:
        assert row["prompt_id"].startswith("vrpo_p")
        assert "." not in row["prompt_id"]
        assert row["orig_id"] not in forbidden_orig_ids
        assert "\u2193" not in row["text"]
        assert "\ua71c" not in row["text"]
        assert row["language"] == "tw"

    # Determinism check
    out2 = tmp_path / "pool2.jsonl"
    rc2 = W3V.main(
        [
            "build-pair-prompt-pool",
            "--waxal-train-txts-dir", str(txts_dir),
            "--eval30-json", str(eval30_p),
            "--cf40-json", str(cf40_p),
            "--val-jsonl", str(val_p),
            "--exclude-prompts-jsonl", str(prev_p),
            "--n-prompts", "40",
            "--seed", "20261232",
            "--out-jsonl", str(out2),
        ]
    )
    assert rc2 == 0
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    sdoc = json.loads(stats1.read_text(encoding="utf-8"))
    assert sdoc["n_downstep_arrow_ids_excluded"] >= 2


# ===========================================================================
# 3. build-pair-rollout-manifest (400 × 6 = 2,400 Jobs, 8 Chunks of 50)
# ===========================================================================
def test_build_pair_rollout_manifest_400x6_8_chunks(tmp_path: Path):
    prompts = [
        {
            "prompt_id": f"vrpo_p{i:04d}",
            "id": f"vrpo_p{i:04d}",
            "orig_id": f"waxal_{i:04d}",
            "source": "waxal_train",
            "text": _make_toned_sentence(i, 12),
            "untoned_text": W2.strip_surface_tones(_make_toned_sentence(i, 12)),
            "word_count": 12,
        }
        for i in range(1, 401)
    ]
    prompts_p = W2.write_jsonl_atomic(tmp_path / "pair_prompts_400.jsonl", prompts)

    refs_p = tmp_path / "staged_refs.json"
    refs_p.write_text(
        json.dumps(
            {
                "refs": {
                    "waxal_s4_twi_968": {"ref_wav": "/tmp/ref968.wav", "ref_text": "Kòfí bà fíé."},
                    "waxal_s4_twi_925": {"ref_wav": "/tmp/ref925.wav", "ref_text": "Mààmé yɛ́ àdùàné."},
                }
            }
        ),
        encoding="utf-8",
    )

    out_manifest = tmp_path / "rollout" / "rollout_manifest.json"
    chunk_dir = tmp_path / "rollout" / "chunks"
    rc = W3V.main(
        [
            "build-pair-rollout-manifest",
            "--prompts-jsonl", str(prompts_p),
            "--staged-refs-manifest", str(refs_p),
            "--out-manifest", str(out_manifest),
            "--wav-dir", str(tmp_path / "wavs"),
            "--token-dir", str(tmp_path / "tokens"),
            "--k-rollouts", "6",
            "--chunk-size", "50",
            "--chunk-dir", str(chunk_dir),
            "--base-seed", "32000",
        ]
    )
    assert rc == 0
    assert out_manifest.is_file()
    man = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert man["n_prompts"] == 400
    assert man["n_jobs"] == 2400
    assert man["n_chunks"] == 8
    assert man["base_seed"] == 32000
    assert man["source_checkpoint_sha256"] == W3V.RAFT_S200_SHA256
    assert all(j["save_tokens"] is True and j["denoise"] is False for j in man["jobs"])
    assert all(j["phase"] == "stage32_vrpo_rollout" for j in man["jobs"])
    assert man["jobs"][0]["seed"] == 32000
    assert man["jobs"][1]["seed"] == 32017

    chunk_files = sorted(chunk_dir.glob("chunk_*_manifest.json"))
    assert len(chunk_files) == 8
    assert [cf.name for cf in chunk_files] == [f"chunk_{i:03d}_manifest.json" for i in range(8)]
    for idx, cf in enumerate(chunk_files):
        cdoc = json.loads(cf.read_text(encoding="utf-8"))
        assert cdoc["chunk_idx"] == idx
        assert cdoc["n_prompts"] == 50
        assert cdoc["n_jobs"] == 300
        assert set(cdoc["refs"].keys()) == {"waxal_s4_twi_968", "waxal_s4_twi_925"}
        assert all(j["save_tokens"] is True and j["denoise"] is False for j in cdoc["jobs"])


# ===========================================================================
# 4. mine-contrastive-pairs: Tiers 1–4, Ear A/B, Winner Gates, Same-Ref & Max Pairs
# ===========================================================================
def test_mine_contrastive_pairs_tiers_ear_ab_same_ref_and_max_pairs(tmp_path: Path):
    cands: list[dict[str, Any]] = []
    tels: list[dict[str, Any]] = []

    def _add(c: dict[str, Any], t: dict[str, Any], _a: np.ndarray) -> None:
        cands.append(c)
        tels.append(t)

    # Prompt 1: Tier 1 (octave_jump) beats Tier 2; prefers highest octave jumps, then highest glitch
    t1 = _make_toned_sentence(1, 10)
    _add(*_make_candidate_and_telemetry(tmp_path, "vrpo_p0001_s0", "vrpo_p0001", seed=10, text=t1, slot=0, chunk_idx=0))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s1", "vrpo_p0001", seed=11, text=t1, slot=1, chunk_idx=0,
        cand_overrides={"octave_jump_count": 2, "pitch_glitch_rate": 0.0040},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s2", "vrpo_p0001", seed=12, text=t1, slot=2, chunk_idx=0,
        cand_overrides={"octave_jump_count": 2, "pitch_glitch_rate": 0.0075},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s3", "vrpo_p0001", seed=13, text=t1, slot=3, chunk_idx=0,
        cand_overrides={"octave_jump_count": 0, "pitch_glitch_rate": 0.0080},
    ))
    # Cross-ref candidate with 9 octave jumps MUST NEVER be paired with waxal_s4_twi_968 winner!
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s5", "vrpo_p0001", seed=15, text=t1, slot=5, chunk_idx=0,
        ref_id="waxal_s4_twi_925",
        cand_overrides={"octave_jump_count": 9, "pitch_glitch_rate": 0.020},
    ))

    # Prompt 2: Tier 2 (pitch_glitch >= 0.0045 AND delta_glitch >= 0.0015)
    t2 = _make_toned_sentence(2, 10)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0002_s0", "vrpo_p0002", seed=20, text=t2, slot=0, chunk_idx=0,
        cand_overrides={"pitch_glitch_rate": 0.0033},
    ))
    # Fails Tier 2 because delta_glitch = 0.0046 - 0.0033 = 0.0013 < 0.0015 (and no Tier 3/4 gap)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0002_s1", "vrpo_p0002", seed=21, text=t2, slot=1, chunk_idx=0,
        cand_overrides={"pitch_glitch_rate": 0.0046},
    ))
    # Passes Tier 2: 0.0052 >= 0.0045 and delta = 0.0019 >= 0.0015
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0002_s2", "vrpo_p0002", seed=22, text=t2, slot=2, chunk_idx=0,
        cand_overrides={"pitch_glitch_rate": 0.0052},
    ))

    # Prompt 3: Tier 3 (prosody_tier4 via hnr_db <= w_hnr - 1.0)
    t3 = _make_toned_sentence(3, 10)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0003_s0", "vrpo_p0003", seed=30, text=t3, slot=0, chunk_idx=1,
        cand_overrides={"hnr_db": 16.2, "tier4_pass_count": 6},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0003_s1", "vrpo_p0003", seed=31, text=t3, slot=1, chunk_idx=1,
        cand_overrides={"hnr_db": 15.0, "tier4_pass_count": 6},
    ))

    # Prompt 4: Tier 4 (tone_cer via delta_cer >= 3.0)
    t4 = _make_toned_sentence(4, 10)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0004_s0", "vrpo_p0004", seed=40, text=t4, slot=0, chunk_idx=1,
        cand_overrides={"cer_pct": 4.0},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0004_s1", "vrpo_p0004", seed=41, text=t4, slot=1, chunk_idx=1,
        cand_overrides={"cer_pct": 8.0},
    ))

    # Prompt 5: Length-ratio violation (0.45 > 0.35) & identical tokens must NOT mine a pair
    t5 = _make_toned_sentence(5, 10)
    c5w, t5w, arr5w = _make_candidate_and_telemetry(
        tmp_path, "vrpo_p0005_s0", "vrpo_p0005", seed=50, n_frames=100, text=t5, slot=0, chunk_idx=1,
    )
    _add(c5w, t5w, arr5w)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0005_s1", "vrpo_p0005", seed=51, n_frames=55, text=t5, slot=1, chunk_idx=1,
        cand_overrides={"octave_jump_count": 4},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0005_s2", "vrpo_p0005", fixed_array=arr5w, text=t5, slot=2, chunk_idx=1,
        cand_overrides={"octave_jump_count": 4},
    ))

    # Prompt 6: Amos blind ear A/B pair (weight 2.00) — overrides automated winner HNR gate while keeping token hygiene
    t6 = _make_toned_sentence(6, 10)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0006_s0", "vrpo_p0006", seed=60, text=t6, slot=0, chunk_idx=1,
        cand_overrides={"hnr_db": 13.8},  # would fail automated winner HNR >= 14.5, but Amos chose it!
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0006_s1", "vrpo_p0006", seed=61, text=t6, slot=1, chunk_idx=1,
        cand_overrides={"hnr_db": 13.5},
    ))

    # Prompt 7: Fails winner gates (all candidates have high CER or low HNR or tail CER > 45 or bigram > 1)
    t7 = _make_toned_sentence(7, 10)
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0007_s0", "vrpo_p0007", seed=70, text=t7, slot=0, chunk_idx=1,
        cand_overrides={"cer_pct": 12.5},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0007_s1", "vrpo_p0007", seed=71, text=t7, slot=1, chunk_idx=1,
        cand_overrides={"tail_char_cer_18": 48.0},
    ))
    _add(*_make_candidate_and_telemetry(
        tmp_path, "vrpo_p0007_s2", "vrpo_p0007", seed=72, text=t7, slot=2, chunk_idx=1,
        cand_overrides={"max_bigram_repeat_excess": 2},
    ))

    cand_csv = _write_csv(tmp_path / "raft_all_candidates.csv", cands)
    tel_jsonl = W2.write_jsonl_atomic(tmp_path / "worker_telemetry.jsonl", tels)
    ear_jsonl = W2.write_jsonl_atomic(
        tmp_path / "ear_pairs.jsonl",
        [
            {"cand_a": "vrpo_p0006_s1", "cand_b": "vrpo_p0006_s0", "choice": "B", "rater": "amos"},
            # Cross-ref ear pair must be rejected!
            {"winner_cand_id": "vrpo_p0001_s0", "loser_cand_id": "vrpo_p0001_s5", "rater": "amos"},
        ],
    )

    out_m1 = tmp_path / "mined_max1"
    rc = W3V.main(
        [
            "mine-contrastive-pairs",
            "--candidates-csv", str(cand_csv),
            "--telemetry-jsonl", str(tel_jsonl),
            "--ear-pairs-jsonl", str(ear_jsonl),
            "--out-dir", str(out_m1),
            "--max-pairs-per-prompt", "1",
        ]
    )
    assert rc == 0

    pairs = W2.load_jsonl(out_m1 / "mined_pairs.jsonl")
    by_pid = {p["prompt_id"]: p for p in pairs}
    assert set(by_pid.keys()) == {"vrpo_p0001", "vrpo_p0002", "vrpo_p0003", "vrpo_p0004", "vrpo_p0006"}

    assert by_pid["vrpo_p0001"]["pair_category"] == "octave_jump"
    assert by_pid["vrpo_p0001"]["pair_weight"] == 1.35
    assert by_pid["vrpo_p0001"]["loser_cand_id"] == "vrpo_p0001_s2"  # tied 2 jumps, higher glitch (0.0075 > 0.0040)
    assert by_pid["vrpo_p0001"]["ref_id"] == "waxal_s4_twi_968"

    assert by_pid["vrpo_p0002"]["pair_category"] == "pitch_glitch"
    assert by_pid["vrpo_p0002"]["pair_weight"] == 1.25
    assert by_pid["vrpo_p0002"]["loser_cand_id"] == "vrpo_p0002_s2"  # s1 skipped (delta < 0.0015)

    assert by_pid["vrpo_p0003"]["pair_category"] == "prosody_tier4"
    assert by_pid["vrpo_p0003"]["pair_weight"] == 1.00

    assert by_pid["vrpo_p0004"]["pair_category"] == "tone_cer"
    assert by_pid["vrpo_p0004"]["pair_weight"] == 1.00

    assert by_pid["vrpo_p0006"]["pair_category"] == "human_ear_ab"
    assert by_pid["vrpo_p0006"]["pair_weight"] == 2.00
    assert by_pid["vrpo_p0006"]["winner_cand_id"] == "vrpo_p0006_s0"
    assert by_pid["vrpo_p0006"]["loser_cand_id"] == "vrpo_p0006_s1"

    summary = json.loads((out_m1 / "pair_mining_summary.json").read_text(encoding="utf-8"))
    assert summary["n_pairs_mined"] == 5
    assert summary["category_counts"] == {
        "human_ear_ab": 1,
        "octave_jump": 1,
        "pitch_glitch": 1,
        "prosody_tier4": 1,
        "tone_cer": 1,
    }
    assert summary["loser_rejection_reasons"]["length_ratio_exceeded"] == 1
    assert summary["loser_rejection_reasons"]["identical_tokens"] == 1
    assert summary["ear_pair_rejection_reasons"]["prompt_ref_text_mismatch"] == 1

    ptf = json.loads((out_m1 / "paired_token_files.json").read_text(encoding="utf-8"))
    assert ptf["n_pairs"] == 5
    assert ptf["n_unique_token_files"] == 10
    assert set(ptf["by_chunk"].keys()) == {"chunk_000", "chunk_001"}
    assert len(ptf["by_chunk"]["chunk_000"]) == 4  # p0001 + p0002 (2 files each)
    assert len(ptf["by_chunk"]["chunk_001"]) == 6  # p0003 + p0004 + p0006 (2 files each)

    # max_pairs_per_prompt = 2 should yield 2 distinct losers for vrpo_p0001 (s2 and s1, both Tier 1!)
    out_m2 = tmp_path / "mined_max2"
    res2 = W3V.mine_contrastive_pairs(
        candidates_csv=cand_csv,
        telemetry_jsonl=tel_jsonl,
        ear_pairs_jsonl=ear_jsonl,
        out_dir=out_m2,
        max_pairs_per_prompt=2,
    )
    pairs2 = W2.load_jsonl(out_m2 / "mined_pairs.jsonl")
    p1_pairs = [p for p in pairs2 if p["prompt_id"] == "vrpo_p0001"]
    assert len(p1_pairs) == 2
    assert [p["loser_cand_id"] for p in p1_pairs] == ["vrpo_p0001_s2", "vrpo_p0001_s1"]
    assert res2["n_pairs_mined"] == 6

    with pytest.raises(ValueError, match="max_pairs_per_prompt"):
        W3V.mine_contrastive_pairs(
            candidates_csv=cand_csv,
            telemetry_jsonl=tel_jsonl,
            out_dir=tmp_path / "bad_max",
            max_pairs_per_prompt=3,
        )


# ===========================================================================
# 5. Strict Token Hygiene Rejections on BOTH Winner & Loser + Calibrated Bounds
# ===========================================================================
@pytest.mark.parametrize(
    "case_name,kwargs,expected_reason",
    [
        ("mask_token_1024", {"token_set_val": 1024}, "token_value_out_of_range"),
        ("neg_token", {"token_set_val": -1}, "token_value_out_of_range"),
        ("bad_dtype", {"token_dtype": np.int32}, "invalid_token_shape_or_dtype"),
        ("bad_shape", {"token_shape": (7, 80)}, "invalid_token_shape_or_dtype"),
        ("too_short_T11", {"n_frames": 11}, "token_length_out_of_range"),
        ("token_chunks_2", {"tel_overrides": {"token_chunks": 2, "token_meta": {"token_chunks": 2, "stripped_prompt_frames": 0}}}, "token_chunks_ne_1"),
        ("stripped_frames", {"tel_overrides": {"token_meta": {"token_chunks": 1, "stripped_prompt_frames": 4}}}, "stripped_prompt_frames_nonzero"),
        ("raw_tail_cliff", {"tel_overrides": {"raw_is_hard_tail_cliff": True}}, "raw_hard_tail_cliff"),
        ("post_tail_cliff", {"tel_overrides": {"is_hard_tail_cliff": True}}, "hard_tail_cliff"),
        ("raw_drop_26db", {"tel_overrides": {"raw_tail_max_20ms_drop_db": 26.5}}, "excess_raw_tail_drop_db"),
        ("excess_trim_6p5s", {"tel_overrides": {"trim_removed_s": 6.5}}, "excess_trim_removed"),
        ("low_kept_0p50", {"n_frames": 100, "tel_overrides": {"raw_duration_s": 4.0, "trimmed_duration_s": 1.9, "trim_removed_s": 2.1}}, "low_trim_kept_ratio"),
        ("dur_mismatch_0p25", {"n_frames": 100, "tel_overrides": {"raw_duration_s": 4.25, "trimmed_duration_s": 4.0, "trim_removed_s": 0.25}}, "token_raw_duration_mismatch"),
        ("downstep_arrow", {"text": "Pápá yɛ́ ↓ àdùàné wɔ̀ fíé."}, "downstep_present"),
    ],
)
def test_strict_hygiene_rejects_bad_loser(
    tmp_path: Path, case_name: str, kwargs: dict[str, Any], expected_reason: str
):
    text = kwargs.get("text", "Pápá yɛ́ àdùàné wɔ̀ fíé.")
    w_cand, w_tel, _ = _make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s0", "vrpo_p0001", seed=101, text="Pápá yɛ́ àdùàné wɔ̀ fíé.", slot=0
    )
    l_kwargs = dict(kwargs)
    l_kwargs.setdefault("cand_overrides", {})
    l_kwargs["cand_overrides"] = {**l_kwargs["cand_overrides"], "octave_jump_count": 3}
    l_cand, l_tel, _ = _make_candidate_and_telemetry(
        tmp_path, f"vrpo_p0001_s1_{case_name}", "vrpo_p0001", seed=102, slot=1, **l_kwargs
    )

    cand_csv = _write_csv(tmp_path / f"cands_{case_name}.csv", [w_cand, l_cand])
    tel_jsonl = W2.write_jsonl_atomic(tmp_path / f"tel_{case_name}.jsonl", [w_tel, l_tel])
    summary = W3V.mine_contrastive_pairs(
        candidates_csv=cand_csv,
        telemetry_jsonl=tel_jsonl,
        out_dir=tmp_path / f"out_{case_name}",
    )
    assert summary["n_pairs_mined"] == 0, f"Case {case_name} should have been rejected"
    assert summary["hygiene_rejection_reasons"].get(expected_reason, 0) >= 1


def test_calibrated_hygiene_bounds_admit_relaxed_trim_and_T12(tmp_path: Path):
    # Stage 3.2 calibrated bounds: trim_removed_s=4.5 <= 6.0, kept_ratio=0.60 >= 0.55, T=12 >= 12
    w_cand, w_tel, _ = _make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s0", "vrpo_p0001", seed=201, n_frames=300, slot=0,
        tel_overrides={"raw_duration_s": 12.0, "trimmed_duration_s": 7.2, "trim_removed_s": 4.8},
    )
    l_cand, l_tel, _ = _make_candidate_and_telemetry(
        tmp_path, "vrpo_p0001_s1", "vrpo_p0001", seed=202, n_frames=280, slot=1,
        cand_overrides={"octave_jump_count": 2},
        tel_overrides={"raw_duration_s": 11.2, "trimmed_duration_s": 6.6, "trim_removed_s": 4.6},
    )
    # Also a short T=12 pair
    w_short, wt_short, _ = _make_candidate_and_telemetry(
        tmp_path, "vrpo_p0002_s0", "vrpo_p0002", seed=203, n_frames=12, slot=0,
        tel_overrides={"raw_duration_s": 0.48, "trimmed_duration_s": 0.40, "trim_removed_s": 0.08},
    )
    l_short, lt_short, _ = _make_candidate_and_telemetry(
        tmp_path, "vrpo_p0002_s1", "vrpo_p0002", seed=204, n_frames=14, slot=1,
        cand_overrides={"octave_jump_count": 1},
        tel_overrides={"raw_duration_s": 0.56, "trimmed_duration_s": 0.46, "trim_removed_s": 0.10},
    )
    cand_csv = _write_csv(tmp_path / "cal_cands.csv", [w_cand, l_cand, w_short, l_short])
    tel_jsonl = W2.write_jsonl_atomic(tmp_path / "cal_tel.jsonl", [w_tel, l_tel, wt_short, lt_short])
    summary = W3V.mine_contrastive_pairs(
        candidates_csv=cand_csv,
        telemetry_jsonl=tel_jsonl,
        out_dir=tmp_path / "cal_out",
    )
    assert summary["n_pairs_mined"] == 2
    assert summary["n_candidates_hygiene_rejected"] == 0


# ===========================================================================
# 6. pack-vrpo-pairs & verify-vrpo-pairs (Determinism, Remapping, Tamper & Anti-Leakage)
# ===========================================================================
def test_pack_and_verify_vrpo_pairs_determinism_remapping_and_tamper_checks(tmp_path: Path):
    cands: list[dict[str, Any]] = []
    tels: list[dict[str, Any]] = []
    orig_w: dict[str, np.ndarray] = {}
    orig_l: dict[str, np.ndarray] = {}

    for i in range(1, 9):
        pid = f"vrpo_p{i:04d}"
        txt = _make_toned_sentence(500 + i, 12)
        wc, wt, wa = _make_candidate_and_telemetry(
            tmp_path, f"{pid}_s0", pid, seed=1000 + i * 2, n_frames=80 + i * 4, text=txt, slot=0, chunk_idx=i % 2
        )
        lc, lt, la = _make_candidate_and_telemetry(
            tmp_path, f"{pid}_s1", pid, seed=1000 + i * 2 + 1, n_frames=84 + i * 4, text=txt, slot=1, chunk_idx=i % 2,
            cand_overrides={"octave_jump_count": 2 if i % 2 == 1 else 0, "pitch_glitch_rate": 0.0065},
        )
        cands.extend([wc, lc])
        tels.extend([wt, lt])
        orig_w[f"{pid}_pair0"] = wa
        orig_l[f"{pid}_pair0"] = la

    cand_csv = _write_csv(tmp_path / "pack_cands.csv", cands)
    tel_jsonl = W2.write_jsonl_atomic(tmp_path / "pack_tel.jsonl", tels)
    mine_dir = tmp_path / "mined"
    W3V.mine_contrastive_pairs(candidates_csv=cand_csv, telemetry_jsonl=tel_jsonl, out_dir=mine_dir)

    # Relocate tokens to a brand-new dir so original paths in mined_pairs.jsonl no longer exist (proves --tokens-dir remap!)
    remapped_tokens = tmp_path / "relocated_tokens"
    shutil.move(str(tmp_path / "tokens"), str(remapped_tokens))
    assert not (tmp_path / "tokens").exists()

    refs_p = tmp_path / "refs.json"
    refs_p.write_text(
        json.dumps({"refs": {"waxal_s4_twi_968": {"ref_wav": "/tmp/r.wav", "ref_text": "Kòfí bà fíé."}}}),
        encoding="utf-8",
    )

    pack_dir_a = tmp_path / "pack_a"
    pack_dir_b = tmp_path / "pack_b"
    for pdir in (pack_dir_a, pack_dir_b):
        rc = W3V.main(
            [
                "pack-vrpo-pairs",
                "--mined-pairs-jsonl", str(mine_dir / "mined_pairs.jsonl"),
                "--tokens-dir", str(remapped_tokens),
                "--staged-refs-manifest", str(refs_p),
                "--out-dir", str(pdir),
                "--num-shards", "4",
            ]
        )
        assert rc == 0

    sum_a = json.loads((pack_dir_a / "vrpo_pack_summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((pack_dir_b / "vrpo_pack_summary.json").read_text(encoding="utf-8"))
    assert sum_a["n_pairs_packed"] == 8
    assert sum_a["num_shards"] == 4
    # Byte-exact deterministic shard SHA-256 across repeated runs!
    assert [s["sha256"] for s in sum_a["shards"]] == [s["sha256"] for s in sum_b["shards"]]
    assert [s["n_pairs"] for s in sum_a["shards"]] == [2, 2, 2, 2]

    # Inspect tar members & exact JSON schema
    for sh in sum_a["shards"]:
        with tarfile.open(sh["tar_path"], "r") as tf:
            names = tf.getnames()
            assert len(names) == 6  # 2 pairs × 3 members
            for pid in sorted({n.split(".")[0] for n in names}):
                assert f"{pid}.json" in names
                assert f"{pid}.w.npy" in names
                assert f"{pid}.l.npy" in names
                meta = json.loads(tf.extractfile(f"{pid}.json").read().decode("utf-8"))
                for req_k in W3V.VRPO_PAIR_REQUIRED_JSON_KEYS:
                    assert req_k in meta
                assert meta["language"] == "tw"
                assert meta["language_id"] == "twi-asante"
                assert meta["ref_text"] == "Kòfí bà fíé."
                w_arr = np.load(io.BytesIO(tf.extractfile(f"{pid}.w.npy").read()), allow_pickle=False)
                l_arr = np.load(io.BytesIO(tf.extractfile(f"{pid}.l.npy").read()), allow_pickle=False)
                assert np.array_equal(w_arr, orig_w[pid])
                assert np.array_equal(l_arr, orig_l[pid])

    # Clean verify-vrpo-pairs CLI -> exit 0
    eval30_clean = tmp_path / "eval30_clean.json"
    eval30_clean.write_text(json.dumps([{"text": "Àdùàné fòfòrɔ́ bí wɔ̀ kùróm."}]), encoding="utf-8")
    cf40_clean = tmp_path / "cf40_clean.json"
    cf40_clean.write_text(json.dumps({"pairs": [{"original_text": "Àkòkɔ́ kɔ̀kɔ̀ɔ́ bí.", "counterfactual_text": "Àkòkɔ́ tùǹtùm bí."}]}), encoding="utf-8")
    val_clean = W2.write_jsonl_atomic(tmp_path / "val_clean.jsonl", [{"id": "val_999", "text": "Kùkùó fòfòrɔ́ bí wɔ̀ àfúòm."}])
    ver_out = tmp_path / "verify_ok.json"
    rc_ok = W3V.main(
        [
            "verify-vrpo-pairs",
            "--pack-dir", str(pack_dir_a),
            "--eval30-json", str(eval30_clean),
            "--cf40-json", str(cf40_clean),
            "--val-jsonl", str(val_clean),
            "--out-json", str(ver_out),
        ]
    )
    assert rc_ok == 0
    ver_doc = json.loads(ver_out.read_text(encoding="utf-8"))
    assert ver_doc["ok"] is True
    assert ver_doc["n_pairs_verified"] == 8

    # Anti-leakage violation: inject one packed pair's text into CF-40 counterfactual_text -> MUST exit 1
    leaked_txt = W2.load_jsonl(pack_dir_a / "pairs_manifest.jsonl")[0]["untoned_text"]
    cf40_leak = tmp_path / "cf40_leak.json"
    cf40_leak.write_text(
        json.dumps({"pairs": [{"id": "mp_leak", "original_text": "Kofi ko fie.", "counterfactual_text": leaked_txt}]}),
        encoding="utf-8",
    )
    rc_leak = W3V.main(["verify-vrpo-pairs", "--pack-dir", str(pack_dir_a), "--cf40-json", str(cf40_leak)])
    assert rc_leak == 1

    # Tamper 1: corrupt shard bytes -> SHA-256 mismatch -> MUST exit 1
    tamper_sha_dir = tmp_path / "tamper_sha"
    shutil.copytree(pack_dir_a, tamper_sha_dir)
    tar0 = tamper_sha_dir / "vrpo_pairs_0000.tar"
    with open(tar0, "ab") as fh:
        fh.write(b"\x00" * 16)
    assert W3V.main(["verify-vrpo-pairs", "--pack-dir", str(tamper_sha_dir)]) == 1

    # Tamper 2: rebuild shard with valid SHA-256 in summary, but mask token 1024 + w==l + missing member -> MUST exit 1
    tamper_tok_dir = tmp_path / "tamper_tok"
    shutil.copytree(pack_dir_a, tamper_tok_dir)
    t_tar = tamper_tok_dir / "vrpo_pairs_0000.tar"
    t_sum_p = tamper_tok_dir / "vrpo_pack_summary.json"
    t_sum = json.loads(t_sum_p.read_text(encoding="utf-8"))
    with tarfile.open(t_tar, "r") as src_tf:
        extracted = {m.name: src_tf.extractfile(m).read() for m in src_tf.getmembers() if m.isfile()}
    pids_in_0 = sorted({n.split(".")[0] for n in extracted})
    bad_pid = pids_in_0[0]
    w_bad = np.load(io.BytesIO(extracted[f"{bad_pid}.w.npy"]), allow_pickle=False)
    w_bad[0, 0] = 1024  # forbidden mask token!
    extracted[f"{bad_pid}.w.npy"] = W3V._encode_npy_bytes(w_bad)
    extracted[f"{bad_pid}.l.npy"] = W3V._encode_npy_bytes(w_bad)  # also identical!
    with tarfile.open(t_tar, "w") as dst_tf:
        for mname, payload in extracted.items():
            W3V._add_deterministic_tar_member(dst_tf, mname, payload)
    t_sum["shards"][0]["sha256"] = W3V.W3R._sha256_file(t_tar)
    t_sum["shards"][0]["tar_path"] = str(t_tar)
    t_sum_p.write_text(json.dumps(t_sum), encoding="utf-8")

    rep_bad = W3V.verify_vrpo_pairs(pack_dir=tamper_tok_dir)
    assert rep_bad["ok"] is False
    assert any("token_value_out_of_range" in e for e in rep_bad["errors"])

    # Tamper 3: missing .l.npy + downstep `↓` in JSON + length-ratio violation on second pair -> MUST exit 1
    tamper_struct_dir = tmp_path / "tamper_struct"
    shutil.copytree(pack_dir_a, tamper_struct_dir)
    s_tar = tamper_struct_dir / "vrpo_pairs_0000.tar"
    s_sum_p = tamper_struct_dir / "vrpo_pack_summary.json"
    s_sum = json.loads(s_sum_p.read_text(encoding="utf-8"))
    with tarfile.open(s_tar, "r") as src_tf:
        ext = {m.name: src_tf.extractfile(m).read() for m in src_tf.getmembers() if m.isfile()}
    pids_s = sorted({n.split(".")[0] for n in ext})
    # Drop .l.npy from pair 0
    del ext[f"{pids_s[0]}.l.npy"]
    # Inject downstep `↓` and length-ratio violation on pair 1
    meta1 = json.loads(ext[f"{pids_s[1]}.json"].decode("utf-8"))
    meta1["text"] = "Pápá yɛ́ ↓ àdùàné."
    meta1["l_frames"] = 25
    ext[f"{pids_s[1]}.json"] = json.dumps(meta1).encode("utf-8")
    l_short_arr = np.full((8, 25), 42, dtype=np.int16)
    ext[f"{pids_s[1]}.l.npy"] = W3V._encode_npy_bytes(l_short_arr)
    with tarfile.open(s_tar, "w") as dst_tf:
        for mname, payload in ext.items():
            W3V._add_deterministic_tar_member(dst_tf, mname, payload)
    s_sum["shards"][0]["sha256"] = W3V.W3R._sha256_file(s_tar)
    s_sum["shards"][0]["tar_path"] = str(s_tar)
    s_sum_p.write_text(json.dumps(s_sum), encoding="utf-8")

    rep_struct = W3V.verify_vrpo_pairs(pack_dir=tamper_struct_dir)
    assert rep_struct["ok"] is False
    assert any("missing required tar member" in e for e in rep_struct["errors"])
    assert any("downstep_present" in e for e in rep_struct["errors"])
    assert any("length_ratio_diff" in e for e in rep_struct["errors"])
    assert W3V.main(["verify-vrpo-pairs", "--pack-dir", str(tamper_struct_dir)]) == 1


# ===========================================================================
# 7. summarize-step32 & format_step32_summary_md (fante_6 CSV + Tier-4 + All Verdicts)
# ===========================================================================
def test_summarize_step32_fante6_from_csv_tier4_breakdown_and_all_verdicts(tmp_path: Path):
    # 1. Verify compute_per_clip_csv_diagnostics on real Stage 3.1b raft_s200 CSV if present in worktree
    real_s200_csv = (
        WORKTREE_ROOT / "results" / "step31_verifier_raft" / "eval" / "raft_s200" / "eval30" / "eval30_single_take_per_clip.csv"
    )
    if real_s200_csv.is_file():
        diag = W3V.compute_per_clip_csv_diagnostics(real_s200_csv)
        assert diag["n_clips_ok"] == 30
        assert diag["fante_6_tone_bacc_2class"] == pytest.approx(0.6584, abs=1e-4)
        assert diag["tier4_axis_pass"]["pass_pitch_glitch_rate"]["passed"] == 14
        assert diag["octave_jump_total"] == 32
        assert diag["octave_jump_clips_affected"] == 16

    # 2. CLI summarize-step32: eval JSON omits fante_6 from slices -> auto-discovers sibling per-clip CSV!
    arm_dir = tmp_path / "vrpo_s200_eval"
    arm_dir.mkdir()
    _make_synthetic_per_clip_csv(
        arm_dir / "eval30_single_take_per_clip.csv",
        fante_bacc=0.6912,
        asante_bacc=0.7385,
        glitch_pass_n=27,
        octave_jumps_per_clip={1: 1, 24: 1},
    )
    vrpo_s200_eval = {
        "support_gate": {
            "single_take": {
                "tone_bacc_2class": 0.7290,
                "unit_r": 0.4950,
                "cer_pct": 7.80,
                "tier4_on_means_pass": 6,
                "tier4_clip_all_pass_rate": 0.5667,
                "pitch_glitch_rate": 0.00265,
                "hnr_db": 16.05,
                "octave_jump_total": 2,
                "slices": {
                    # Intentionally omit `fante_6` to prove CSV backfill works!
                    "asante_24": {"tone_bacc_2class": 0.7385},
                    "clean_ear_6": {"tone_bacc_2class": 0.8120},
                },
            }
        }
    }
    vrpo_s200_cf40 = {"flip_accuracy": 0.875, "no_voiced_f0_count": 0, "n_pairs_valid": 40, "n_pairs_total": 40}
    ev_p = arm_dir / "step30_summary.json"
    cf_p = arm_dir / "cf40_single_summary.json"
    ev_p.write_text(json.dumps(vrpo_s200_eval), encoding="utf-8")
    cf_p.write_text(json.dumps(vrpo_s200_cf40), encoding="utf-8")

    # Stronger soup arm also clearing 11/11
    soup_dir = tmp_path / "vrpo_soup_raft_eval"
    soup_dir.mkdir()
    _make_synthetic_per_clip_csv(
        soup_dir / "eval30_single_take_per_clip.csv",
        fante_bacc=0.7010,
        asante_bacc=0.7440,
        glitch_pass_n=29,
        octave_jumps_per_clip={1: 1},
    )
    vrpo_soup_eval = {
        "support_gate": {
            "single_take": {
                **vrpo_s200_eval["support_gate"]["single_take"],
                "tone_bacc_2class": 0.7355,
                "unit_r": 0.5040,
                "cer_pct": 7.45,
                "pitch_glitch_rate": 0.00230,
                "hnr_db": 16.25,
                "octave_jump_total": 1,
                "slices": {"asante_24": {"tone_bacc_2class": 0.7440}},
            }
        }
    }
    soup_ev_p = soup_dir / "step30_summary.json"
    soup_cf_p = soup_dir / "cf40_single_summary.json"
    soup_ev_p.write_text(json.dumps(vrpo_soup_eval), encoding="utf-8")
    soup_cf_p.write_text(json.dumps(vrpo_s200_cf40), encoding="utf-8")

    out_s32 = tmp_path / "step32_promote"
    rc = W3V.main(
        [
            "summarize-step32",
            "--out-dir", str(out_s32),
            "--vrpo-s200-eval", str(ev_p),
            "--vrpo-s200-cf40", str(cf_p),
            "--vrpo-soup-raft-eval", str(soup_ev_p),
            "--vrpo-soup-raft-cf40", str(soup_cf_p),
        ]
    )
    assert rc == 0
    s32_json = json.loads((out_s32 / "step32_summary.json").read_text(encoding="utf-8"))
    s32_md = (out_s32 / "step32_summary.md").read_text(encoding="utf-8")

    assert s32_json["verdict"] == "PROMOTE"
    assert s32_json["promoted_arm"] == "vrpo_soup_raft"
    assert s32_json["gate_evaluations"]["vrpo_soup_raft"]["n_passed"] == 11
    assert s32_json["gate_evaluations"]["vrpo_s200"]["n_passed"] == 11
    assert s32_json["arms"]["vrpo_s200"]["fante_6_tone_bacc_2class"] == pytest.approx(0.6912, abs=1e-4)
    assert s32_json["arms"]["vrpo_soup_raft"]["fante_6_tone_bacc_2class"] == pytest.approx(0.7010, abs=1e-4)
    assert s32_json["per_clip_tier4_breakdown"]["vrpo_s200"]["tier4_axis_pass"]["pass_pitch_glitch_rate"]["passed"] == 27
    assert s32_json["per_clip_tier4_breakdown"]["vrpo_s200"]["octave_jump_clips_affected"] == 2
    assert s32_json["deltas_vs_raft_s200"]["vrpo_soup_raft"]["delta_octave_jump_total"] == -31
    assert "`raft_s200`" in s32_md
    assert "`raft_soup`" in s32_md
    assert "`vrpo_soup_raft`" in s32_md
    assert "Per-Clip Tier-4 & Octave-Jump Breakdown" in s32_md
    assert "27/30" in s32_md

    # 3. PARTIAL_IMPROVEMENT verdict (cuts octave jumps & glitch cleanly vs raft_s200, misses unit_r)
    partial_arm = {
        **vrpo_s200_eval["support_gate"]["single_take"],
        "tone_bacc_2class": 0.7160,
        "unit_r": 0.4600,
        "cer_pct": 8.40,
        "pitch_glitch_rate": 0.00290,
        "octave_jump_total": 4,
        "cf40_flip_accuracy": 0.85,
        "cf40_no_voiced_f0": 0,
    }
    s_part = W3V.summarize_step32_results(vrpo_s100=partial_arm)
    assert s_part["verdict"] == "PARTIAL_IMPROVEMENT"
    assert s_part["promoted_arm"] is None
    assert s_part["best_candidate_arm"] == "vrpo_s100"

    # 4. HOLD_RAFT_S200 verdict (regresses vs raft_s200 AND empty-candidate case)
    hold_arm = {
        **vrpo_s200_eval["support_gate"]["single_take"],
        "tone_bacc_2class": 0.6950,
        "asante_24_tone_bacc_2class": 0.7050,
        "unit_r": 0.4200,
        "cer_pct": 11.2,
        "tier4_on_means_pass": 4,
        "tier4_clip_all_pass_rate": 0.1333,
        "pitch_glitch_rate": 0.0068,
        "hnr_db": 14.8,
        "octave_jump_total": 41,
        "cf40_flip_accuracy": 0.75,
        "cf40_no_voiced_f0": 1,
    }
    s_hold = W3V.summarize_step32_results(vrpo_s300=hold_arm)
    assert s_hold["verdict"] == "HOLD_RAFT_S200"
    assert s_hold["promoted_arm"] is None

    s_empty = W3V.summarize_step32_results()
    assert s_empty["verdict"] == "HOLD_RAFT_S200"
    assert s_empty["best_candidate_arm"] is None


def test_summarize_step32_step30_ref_free_bo8_fante6_backfill_and_csv(tmp_path: Path):
    # 1. Step 3.0 summary lacking fante_6 + Step 3.1 summary containing step30_ref_free_bo8.fante_6 = 0.6480
    #    Verify backfill without clobbering non-null Step 3.0 values.
    s30_dir_a = tmp_path / "s30_no_csv"
    s30_dir_a.mkdir()
    s30_doc = {
        "support_gate": {
            "ref_free_bo8": {
                "set_name": "step30_ref_free_bo8",
                "tone_bacc_2class": 0.7110,
                "unit_r": 0.4684,
                "cer_pct": 7.33,
                "tier4_on_means_pass": 6,
                "tier4_clip_all_pass_rate": 0.50,
                "pitch_glitch_rate": 0.002724,
                "hnr_db": 15.8708,
                "octave_jump_total": 2,
                "slices": {
                    "asante_24": {"tone_bacc_2class": 0.7268},
                    "clean_ear_6": {"tone_bacc_2class": 0.8076},
                    # Intentionally omit fante_6
                },
            }
        }
    }
    s30_p_a = s30_dir_a / "step30_summary.json"
    s30_p_a.write_text(json.dumps(s30_doc), encoding="utf-8")

    s31_doc = {
        "arms": {
            "step30_ref_free_bo8": {
                "label": "Step 3.0 Ref-Free Bo8",
                "tone_bacc_2class": 0.9999,  # sentinel: MUST NOT clobber non-null Step 3.0 value (0.7110)
                "fante_6_tone_bacc_2class": 0.6480,
                "cf40_flip_accuracy": 0.80,
                "cf40_no_voiced_f0": 0,
            }
        }
    }
    s31_p = tmp_path / "step31_summary.json"
    s31_p.write_text(json.dumps(s31_doc), encoding="utf-8")

    out_a = tmp_path / "out_backfill"
    rc_a = W3V.main(
        [
            "summarize-step32",
            "--out-dir", str(out_a),
            "--step30-summary", str(s30_p_a),
            "--step31-summary", str(s31_p),
        ]
    )
    assert rc_a == 0
    res_a = json.loads((out_a / "step32_summary.json").read_text(encoding="utf-8"))
    s30_arm_a = res_a["arms"]["step30_ref_free_bo8"]
    assert s30_arm_a["fante_6_tone_bacc_2class"] == pytest.approx(0.6480, abs=1e-4)
    assert s30_arm_a["tone_bacc_2class"] == pytest.approx(0.7110, abs=1e-4)
    assert s30_arm_a["cf40_flip_accuracy"] == pytest.approx(0.80, abs=1e-4)
    assert s30_arm_a["cf40_no_voiced_f0"] == 0

    # 2. Sibling eval30_ref_free_bo8_per_clip.csv auto-discovery (with single_take decoy present)
    s30_dir_b = tmp_path / "s30_with_csv"
    s30_dir_b.mkdir()
    s30_p_b = s30_dir_b / "step30_summary.json"
    s30_p_b.write_text(json.dumps(s30_doc), encoding="utf-8")
    _make_synthetic_per_clip_csv(
        s30_dir_b / "eval30_single_take_per_clip.csv",
        fante_bacc=0.5111,  # decoy: MUST NOT be picked for step30_ref_free_bo8!
    )
    _make_synthetic_per_clip_csv(
        s30_dir_b / "eval30_ref_free_bo8_per_clip.csv",
        fante_bacc=0.6480,
        asante_bacc=0.7268,
        glitch_pass_n=28,
        octave_jumps_per_clip={1: 1, 11: 1},
    )

    out_b = tmp_path / "out_csv"
    rc_b = W3V.main(
        [
            "summarize-step32",
            "--out-dir", str(out_b),
            "--step30-summary", str(s30_p_b),
        ]
    )
    assert rc_b == 0
    res_b = json.loads((out_b / "step32_summary.json").read_text(encoding="utf-8"))
    assert res_b["arms"]["step30_ref_free_bo8"]["fante_6_tone_bacc_2class"] == pytest.approx(0.6480, abs=1e-4)
    assert "step30_ref_free_bo8" in res_b["per_clip_tier4_breakdown"]
    assert res_b["per_clip_tier4_breakdown"]["step30_ref_free_bo8"]["tier4_axis_pass"]["pass_pitch_glitch_rate"]["passed"] == 28

    # 3. Verify on real results/step30_bo8_gate/step30_summary.json + results/step31_verifier_raft/step31_summary.json if present
    real_s30 = WORKTREE_ROOT / "results" / "step30_bo8_gate" / "step30_summary.json"
    real_s31 = WORKTREE_ROOT / "results" / "step31_verifier_raft" / "step31_summary.json"
    if real_s30.is_file() and real_s31.is_file():
        out_real = tmp_path / "out_real"
        rc_real = W3V.main(
            [
                "summarize-step32",
                "--out-dir", str(out_real),
                "--step30-summary", str(real_s30),
                "--step31-summary", str(real_s31),
            ]
        )
        assert rc_real == 0
        res_real = json.loads((out_real / "step32_summary.json").read_text(encoding="utf-8"))
        s30_real_arm = res_real["arms"]["step30_ref_free_bo8"]
        assert s30_real_arm["fante_6_tone_bacc_2class"] == pytest.approx(0.6480, abs=1e-4)
        assert s30_real_arm["cf40_flip_accuracy"] == pytest.approx(0.80, abs=1e-4)
        assert "step30_ref_free_bo8" in res_real["per_clip_tier4_breakdown"]
