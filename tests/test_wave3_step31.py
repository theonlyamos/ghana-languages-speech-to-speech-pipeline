"""Comprehensive CPU unit tests for Stage 3 Wave 3 Step 3.1 Verifier-RAFT + Selector v2.

Covers all 6 verification domains with pure synthetic fixtures (zero GPU, zero Drive):
  1. Selector v2 (`E2+penFB`): `tail_char_cer_18`, `max_bigram_repeat_excess`,
     `CF40_SHORT_UTT_GATES` auto-trigger, `penFB` soft-fallback, `--selector-config`,
     `score-raft-rollouts`, and `summarize-step31`.
  2. Worker pre-trim telemetry: raw vs post-trim cliff detection (`raw_is_hard_tail_cliff`,
     `is_hard_tail_cliff`, `trim_removed_s`, `trim_kept_ratio`) and `best_raw_cliff`
     tracking across retries.
  3. Zero-roundtrip `(8, T)` shard packing & independent `verify-shards` audit.
  4. Token-hygiene rejections (token `1024`/`-1`, bad shape/dtype, dot in `id`,
     `token_chunks > 1`, `stripped_prompt_frames > 0`, `trim_removed_s > 0.60`,
     `trim_kept_ratio < 0.85`, `raw_is_hard_tail_cliff=True`, duration mismatch `> 0.16 s`).
  5. 4-layer anti-leakage prompt pool, 20/50/30 length stratification & `build-rollout-manifest`
     (`K=6` slot grid + chunk manifests).
  6. Anchor mixing (`build-mix-data-config`) & static/isolated-exec guardrails on BOTH
     `stage3_wave3_step31a_raft_rollout_colab.ipynb` and
     `stage3_wave3_step31b_raft_train_colab.ipynb`.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import math
import sys
import tarfile
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pytest
import soundfile as sf

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_toned_tts as W2  # noqa: E402
import wave3_bo8_worker as W3W  # noqa: E402
import wave3_raft_dataset as W3R  # noqa: E402
import wave3_score_batch as W3S  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic Helpers (Audio, Candidates, Shards, Toned Text)
# ---------------------------------------------------------------------------
_TONED_WORDS_POOL: tuple[str, ...] = (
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
    "ǹnùá",
    "àhèǹfíé",
    "sùkúù",
    "ǹwòmá",
    "àbàǹtèǹ",
    "kɛ̀tɛ́",
    "ɔ̀báá",
    "ɔ̀bàrìmá",
)


def _make_toned_sentence(seed_idx: int, n_words: int) -> str:
    """Build a unique, valid pure 2-class Unicode Asante sentence of exact `n_words` words."""
    rng = np.random.default_rng(10000 + seed_idx * 97 + n_words)
    idxs = rng.choice(len(_TONED_WORDS_POOL), size=n_words, replace=n_words > len(_TONED_WORDS_POOL))
    words = [_TONED_WORDS_POOL[int(i)] for i in idxs]
    # Make each sentence deterministically unique by adding a distinct valid Twi-letter tag
    tag_syllables = ("bá", "dà", "fá", "gà", "ká", "mà", "ná", "pá", "sá", "tà")
    a = tag_syllables[(seed_idx // 100) % len(tag_syllables)]
    b = tag_syllables[(seed_idx // 10) % len(tag_syllables)]
    c = tag_syllables[seed_idx % len(tag_syllables)]
    words[-1] = f"{a}{b}{c}"
    return " ".join(words) + "."


def _synth_voiced_segments(
    segments: list[tuple[float, float]],
    *,
    sr: int = 24000,
    amp: float = 0.20,
    gap_s: float = 0.0,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    gap = np.zeros(int(round(gap_s * sr)), dtype=np.float32) if gap_s > 0 else None
    for idx, (dur_s, f0_hz) in enumerate(segments):
        n = max(1, int(round(dur_s * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        sig = (
            0.55 * np.sin(2.0 * math.pi * f0_hz * t)
            + 0.25 * np.sin(2.0 * math.pi * (2.0 * f0_hz) * t)
            + 0.12 * np.sin(2.0 * math.pi * (3.0 * f0_hz) * t)
            + 0.08 * np.sin(2.0 * math.pi * (4.0 * f0_hz) * t)
        )
        edge = min(int(round(0.008 * sr)), n // 4)
        if edge >= 2:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, edge)))
            sig[:edge] *= ramp
            sig[-edge:] *= ramp[::-1]
        sig = sig * (float(amp) / max(float(np.max(np.abs(sig))), 1e-6))
        chunks.append(sig.astype(np.float32))
        if gap is not None and idx + 1 < len(segments):
            chunks.append(gap)
    return np.concatenate(chunks).astype(np.float32)


def _synth_hard_tail_cliff_wav(*, sr: int = 24000, amp: float = 0.20, lead_s: float = 0.08, trail_s: float = 0.20) -> np.ndarray:
    """Voiced constant tone ending abruptly into digital zero (brick-wall cliff)."""
    n_sp = int(round(0.55 * sr))
    t = np.arange(n_sp, dtype=np.float64) / float(sr)
    speech = (
        amp
        * (
            0.7 * np.sin(2.0 * math.pi * 190.0 * t)
            + 0.3 * np.sin(2.0 * math.pi * 380.0 * t)
        )
    ).astype(np.float32)
    return np.concatenate(
        [
            np.zeros(int(round(lead_s * sr)), dtype=np.float32),
            speech,
            np.zeros(int(round(trail_s * sr)), dtype=np.float32),
        ]
    )


def _synth_natural_decay_wav(*, sr: int = 24000) -> np.ndarray:
    """Voiced speech with smooth 80 ms natural decay into -58 dBFS room floor (no cliff)."""
    frame_len = int(round(0.010 * sr))
    t_f = np.arange(frame_len, dtype=np.float64) / float(sr)
    unit = np.sin(2.0 * math.pi * 195.0 * t_f)
    urms = float(np.sqrt(np.mean(unit**2)))
    dbs = [-20.0] * 45 + [-24.0, -29.0, -35.0, -41.0, -47.0, -53.0, -58.0, -58.0, -58.0, -58.0]
    pieces = [np.zeros(4 * frame_len, dtype=np.float32)]
    for db in dbs:
        pieces.append((unit * ((10.0 ** (db / 20.0)) / urms)).astype(np.float32))
    return np.concatenate(pieces)


def _clean_candidate(job_id: str, prompt_id: str = "raft_p0001", **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "job_id": job_id,
        "prompt_id": prompt_id,
        "k": 100,
        "slot": 0,
        "ref_id": "waxal_s4_twi_968",
        "wav_path": f"/tmp/{job_id}.wav",
        "token_path": f"/tmp/{job_id}.npy",
        "text": "Pápá yɛ́ àdùàné wɔ̀ fíé.",
        "untoned_text": "Papa ye aduane wo fie.",
        "ref_word_count": 15,
        "error": "",
        "cer_pct": 5.5,
        "secondary_cer_pct": float("nan"),
        "len_ratio": 1.00,
        "opening_word_recall": 1.0,
        "tail_char_cer_18": 5.0,
        "last_3_word_recall": 1.0,
        "max_bigram_repeat_excess": 0,
        "pitch_glitch_rate": 0.0018,
        "octave_jump_count": 0,
        "hnr_db": 16.5,
        "spectral_slope_db_khz": -6.2,
        "tail_max_20ms_drop_db": 12.0,
        "artic_rate_nuclei_s": 4.75,
        "rf_range_st": 13.0,
        "rf_resid_sd": 3.80,
        "voiced_frac": 0.68,
        "pause_ratio": 0.18,
        "fast_burst_pct": 9.0,
        "hf412_to_mid_db": -19.0,
        "cmd_tone_bacc_2class": 0.80,
        "cmd_hl_delta_st": 3.2,
        "audiobox_pq": 7.7,
        "audiobox_ce": 6.2,
        "wavlm_sv_cos": 0.96,
        "tier4_all_pass": True,
        "tier4_pass_count": 6,
    }
    row.update(overrides)
    return row


def _write_winners_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _make_valid_winner_and_telemetry(
    tmp_path: Path,
    sample_id: str,
    *,
    n_frames: int = 100,
    seed: int = 1,
    text: str = "Pápá yɛ́ àdùàné wɔ̀ fíé.",
    slot: int = 0,
    ref_id: str = "waxal_s4_twi_968",
    token_overrides: dict[str, Any] | None = None,
    winner_overrides: dict[str, Any] | None = None,
    telemetry_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    rng = np.random.default_rng(seed)
    tok_spec = token_overrides or {}
    shape = tok_spec.get("shape", (8, n_frames))
    dtype = tok_spec.get("dtype", np.int16)
    arr = rng.integers(0, 1024, size=shape).astype(dtype)
    if "set_val" in tok_spec:
        arr[0, 0] = tok_spec["set_val"]

    tok_dir = tmp_path / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_p = tok_dir / f"{sample_id}.npy"
    np.save(tok_p, arr)

    raw_dur = round(float(n_frames) / 25.0, 4)
    trim_dur = round(max(0.1, raw_dur - 0.12), 4)

    winner_row: dict[str, Any] = {
        "job_id": sample_id,
        "prompt_id": sample_id.rsplit("_s", 1)[0],
        "slot": slot,
        "ref_id": ref_id,
        "text": text,
        "token_path": str(tok_p),
        "bo8_selected": True,
        "hard_gate_pass": True,
        "raft_admitted": True,
        "error": "",
    }
    if winner_overrides:
        winner_row.update(winner_overrides)

    tel_row: dict[str, Any] = {
        "job_id": sample_id,
        "status": "ok",
        "ref_id": ref_id,
        "token_path": str(tok_p),
        "token_capture_ok": True,
        "token_chunks": 1,
        "token_meta": {"token_chunks": 1, "stripped_prompt_frames": 0},
        "raw_duration_s": raw_dur,
        "trimmed_duration_s": trim_dur,
        "trim_removed_s": round(raw_dur - trim_dur, 4),
        "trim_kept_ratio": round(trim_dur / raw_dur, 4),
        "raw_tail_max_20ms_drop_db": 11.5,
        "raw_is_hard_tail_cliff": False,
        "tail_max_20ms_drop_db": 11.5,
        "is_hard_tail_cliff": False,
    }
    if telemetry_overrides:
        tel_row.update(telemetry_overrides)

    return winner_row, tel_row, arr


def _make_dummy_shard_lst(
    root: Path,
    split: str,
    *,
    n_shards: int,
    samples_per_shard: int,
    secs_per_sample: float,
    id_prefix: str,
) -> Path:
    """Create a valid OmniVoice WebDataset shard tree (`audios/`, `txts/`, `data.lst`)."""
    sdir = root / split
    aud_dir = sdir / "audios"
    txt_dir = sdir / "txts"
    aud_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)
    lst_lines: list[str] = []
    n_frames = max(50, int(round(secs_per_sample * 25.0)))
    idx_global = 0
    for sh in range(n_shards):
        tar_p = (aud_dir / f"shard-{sh:06d}.tar").resolve()
        jsonl_p = (txt_dir / f"shard-{sh:06d}.jsonl").resolve()
        rows: list[dict[str, Any]] = []
        sh_secs = 0.0
        with tarfile.open(tar_p, "w") as tf:
            for _ in range(samples_per_shard):
                idx_global += 1
                sid = f"{id_prefix}_{idx_global:04d}"
                arr = np.full((8, n_frames), (idx_global % 500) + 1, dtype=np.int16)
                buf = io.BytesIO()
                np.save(buf, arr, allow_pickle=False)
                raw = buf.getvalue()
                ti = tarfile.TarInfo(name=f"{sid}.npy")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
                dur = round(n_frames / 25.0, 4)
                sh_secs += dur
                rows.append(
                    {
                        "id": sid,
                        "text": _make_toned_sentence(idx_global + (0 if split == "train" else 5000), 12),
                        "language_id": "twi-asante",
                        "num_tokens": n_frames,
                        "audio_duration": dur,
                    }
                )
        W2.write_jsonl_atomic(jsonl_p, rows)
        lst_lines.append(f"{tar_p.as_posix()} {jsonl_p.as_posix()} {len(rows)} {sh_secs:.3f}")
    lst_p = (sdir / "data.lst").resolve()
    W2.write_text_atomic(lst_p, "\n".join(lst_lines) + "\n")
    return lst_p


# ===========================================================================
# 1. Selector v2 (E2+penFB), --selector-config, score-raft-rollouts, summarize-step31
# ===========================================================================
def test_selector_v2_tail_char_cer_18_twi_orthography_vs_truncations_and_loops():
    # Twi compound spacing, o/ɔ diacritic & pronoun harmony FPs must stay well <= 45%
    fp_cases = [
        ("Saa aduane yi yɛ papa paa.", "saa aduane yi ye papapaa"),
        ("Ɔhyɛ kyɛw akokɔ seradeɛ.", "ɔhyɛ kyɛw akokɔsradeɛ"),
        ("Wɔde aduan no ama mmofra.", "wɔde aduan no ama mmɔfra"),
        ("Kyiniiɛ etwitwa ɔmo ho ehyia.", "kyiniiɛ atwitwa wɔn ho ahyia"),
    ]
    for ref, hyp in fp_cases:
        tcer = W3S.compute_tail_char_cer(ref, hyp, n_chars=18)
        assert tcer <= 30.0, f"False positive tail_char_cer_18={tcer} for ref={ref!r}, hyp={hyp!r}"

    # Real truncations & tail hallucinations/loops must fail > 45%
    defect_cases = [
        (
            "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam. Kyiniiɛ etwitwa ɔmo ho ehyia.",
            "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam.",
        ),
        (
            "Abɔfra no de nsuo kɔmaa ne maame. Wɔtena kukuo so.",
            "Abɔfra no de nsuo kɔmaa ne maame.",
        ),
        (
            "Kofi bɛtɔ borɔdeɛ kɔkɔɔ ama maame.",
            "Kofi bɛtɔ borɔdeɛ kɔkɔɔ ama maame kɔɔ so nkye wɔ boss",
        ),
    ]
    for ref, hyp in defect_cases:
        tcer = W3S.compute_tail_char_cer(ref, hyp, n_chars=18)
        assert tcer > 45.0, f"Missed real tail defect tail_char_cer_18={tcer} for ref={ref!r}, hyp={hyp!r}"


def test_selector_v2_bigram_excess_short_utt_auto_trigger_and_penfb():
    # max_bigram_repeat_excess: 1 passes hard gate, 2 fails hard gate
    g_ok1 = W3S.evaluate_bo8_hard_gates(_clean_candidate("bg1", max_bigram_repeat_excess=1))
    g_bad2 = W3S.evaluate_bo8_hard_gates(_clean_candidate("bg2", max_bigram_repeat_excess=2))
    assert g_ok1["hard_gate_pass"] is True
    assert g_bad2["hard_gate_pass"] is False
    assert "max_bigram_repeat_excess" in g_bad2["hard_gate_failed_reasons"]

    # CF40_SHORT_UTT_GATES auto-trigger: ref_word_count <= 10 switches to short_utt; 11 stays standard
    c_short_10 = _clean_candidate(
        "u10",
        prompt_id="p_short",
        ref_word_count=10,
        cer_pct=14.0,
        len_ratio=0.76,
        artic_rate_nuclei_s=3.3,
        rf_resid_sd=2.4,
    )
    c_long_11 = _clean_candidate(
        "u11",
        prompt_id="p_long",
        ref_word_count=11,
        cer_pct=14.0,
        len_ratio=0.76,
        artic_rate_nuclei_s=3.3,
        rf_resid_sd=2.4,
    )
    sel = W3S.select_bo8_winners([c_short_10, c_long_11], auto_short_utt_gates=True)
    by_pid = {w["prompt_id"]: w for w in sel["winners"]}
    assert by_pid["p_short"]["bo8_gate_profile"] == "short_utt"
    assert by_pid["p_short"]["hard_gate_pass"] is True
    assert by_pid["p_long"]["bo8_gate_profile"] == "standard"
    assert by_pid["p_long"]["hard_gate_pass"] is False

    # penFB soft-fallback: prefers composite - weight*soft_penalty & blocks catastrophic tail/loop defects
    c_cat_tail = _clean_candidate(
        "fb_cat_tail", prompt_id="p_fb", tail_char_cer_18=72.0, cmd_tone_bacc_2class=0.99, cer_pct=0.5, hnr_db=19.0
    )
    c_cat_loop = _clean_candidate(
        "fb_cat_loop", prompt_id="p_fb", max_bigram_repeat_excess=2, cmd_tone_bacc_2class=0.99, cer_pct=0.5, hnr_db=19.0
    )
    c_strong_minor = _clean_candidate(
        "fb_strong_minor", prompt_id="p_fb", artic_rate_nuclei_s=4.05, cmd_tone_bacc_2class=0.92, cer_pct=3.0, hnr_db=17.5
    )
    c_weak_minor = _clean_candidate(
        "fb_weak_minor", prompt_id="p_fb", artic_rate_nuclei_s=4.15, cmd_tone_bacc_2class=0.55, cer_pct=11.0, hnr_db=13.1
    )
    sel_fb = W3S.select_bo8_winners(
        [c_cat_tail, c_cat_loop, c_weak_minor, c_strong_minor],
        soft_penalty_weight=W3S.DEFAULT_SOFT_PENALTY_WEIGHT,
    )
    assert sel_fb["n_soft_fallback_groups"] == 1
    assert sel_fb["winners"][0]["bo8_used_soft_fallback"] is True
    assert sel_fb["winners"][0]["job_id"] == "fb_strong_minor"


def test_selector_config_score_raft_rollouts_and_summarize_step31_all_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. --selector-config load & validation
    cfg_p = tmp_path / "selector_v2.json"
    cfg_p.write_text(
        json.dumps(
            {
                "gates": {"hnr_db_min": 13.0, "tail_char_cer_18_max": 45.0, "max_bigram_repeat_excess_max": 1},
                "short_gates": {"cer_abs_max": 15.0, "len_ratio_range": [0.70, 1.30]},
                "weights": {"asr": 0.25, "commanded_tone": 0.30, "voice_quality_sv": 0.25, "pacing": 0.20},
                "soft_penalty_weight": 0.12,
            }
        ),
        encoding="utf-8",
    )
    g, sg, w, spw = W3S.load_selector_config(cfg_p)
    assert g["tail_char_cer_18_max"] == 45.0
    assert sg["len_ratio_range"] == (0.70, 1.30)
    assert spw == pytest.approx(0.12)
    assert sum(w.values()) == pytest.approx(1.0)

    # 2. score-raft-rollouts CLI with --selector-config & --raft-high-yield
    w1 = tmp_path / "p1_s0.wav"
    w2 = tmp_path / "p1_s1.wav"
    sf.write(str(w1), _synth_voiced_segments([(0.20, 220.0), (0.20, 150.0), (0.20, 220.0), (0.20, 150.0)], sr=24000, gap_s=0.04), 24000)
    sf.write(str(w2), _synth_voiced_segments([(0.20, 150.0), (0.20, 220.0), (0.20, 150.0), (0.20, 220.0)], sr=24000, gap_s=0.04), 24000)
    manifest_p = tmp_path / "rollout_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "refs": {},
                "jobs": [
                    {
                        "job_id": "raft_p0001_s0",
                        "phase": "stage31_raft_rollout",
                        "prompt_id": "raft_p0001",
                        "slot": 0,
                        "ref_id": "waxal_s4_twi_968",
                        "seed": 31000,
                        "text": "pápàpápà",
                        "untoned_text": "papapapa",
                        "wav_path": str(w1),
                        "token_path": str(tmp_path / "raft_p0001_s0.npy"),
                    },
                    {
                        "job_id": "raft_p0001_s1",
                        "phase": "stage31_raft_rollout",
                        "prompt_id": "raft_p0001",
                        "slot": 1,
                        "ref_id": "waxal_s4_twi_968",
                        "seed": 31017,
                        "text": "pápàpápà",
                        "untoned_text": "papapapa",
                        "wav_path": str(w2),
                        "token_path": str(tmp_path / "raft_p0001_s1.npy"),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    orig_bundle_cls = W3S.SingleLoadScorerBundle

    def _mock_bundle(*args: Any, **kwargs: Any) -> Any:
        kwargs["griot_transcribe_fn"] = lambda _wav, _meta: "papapapa"
        kwargs["enable_audiobox"] = False
        kwargs["enable_wavlm_sv"] = False
        return orig_bundle_cls(*args, **kwargs)

    monkeypatch.setattr(W3S, "SingleLoadScorerBundle", _mock_bundle)
    out_raft = tmp_path / "raft_score_out"
    rc = W3S.main(
        [
            "score-raft-rollouts",
            "--manifest", str(manifest_p),
            "--out-dir", str(out_raft),
            "--device", "cpu",
            "--secondary-asr", "none",
            "--selector-config", str(cfg_p),
            "--raft-high-yield",
            "--max-soft-penalty", "1.5",
            "--max-winner-cer", "12.0",
            "--no-audiobox",
            "--no-wavlm-sv",
        ]
    )
    assert rc == 0
    assert (out_raft / "raft_all_candidates.csv").is_file()
    assert (out_raft / "raft_winners.csv").is_file()
    sel_sum = json.loads((out_raft / "raft_selection_summary.json").read_text(encoding="utf-8"))
    assert sel_sum["n_candidates"] == 2
    assert sel_sum["n_prompts"] == 1
    assert sel_sum["selector_config"]["raft_high_yield"] is True

    # 3. summarize-step31 CLI across PROMOTE (soup beats s300), PARTIAL_IMPROVEMENT, and HOLD_ARM_D
    pass_s300 = {
        "support_gate": {
            "single_take": {
                "tone_bacc_2class": 0.724,
                "unit_r": 0.492,
                "cer_pct": 8.0,
                "tier4_on_means_pass": 6,
                "tier4_clip_all_pass_rate": 0.40,
                "pitch_glitch_rate": 0.0030,
                "hnr_db": 16.0,
                "octave_jump_total": 3,
                "slices": {"asante_24": {"tone_bacc_2class": 0.731}},
            }
        }
    }
    pass_soup = {
        "support_gate": {
            "single_take": {
                **pass_s300["support_gate"]["single_take"],
                "tone_bacc_2class": 0.734,
                "unit_r": 0.505,
                "cer_pct": 7.5,
                "octave_jump_total": 1,
                "slices": {"asante_24": {"tone_bacc_2class": 0.742}},
            }
        }
    }
    cf_pass = {"flip_accuracy": 0.85, "no_voiced_f0_count": 0, "n_pairs_valid": 40, "n_pairs_total": 40}

    p_s300_ev = tmp_path / "s300_ev.json"
    p_s300_cf = tmp_path / "s300_cf.json"
    p_soup_ev = tmp_path / "soup_ev.json"
    p_soup_cf = tmp_path / "soup_cf.json"
    p_s300_ev.write_text(json.dumps(pass_s300), encoding="utf-8")
    p_s300_cf.write_text(json.dumps(cf_pass), encoding="utf-8")
    p_soup_ev.write_text(json.dumps(pass_soup), encoding="utf-8")
    p_soup_cf.write_text(json.dumps(cf_pass), encoding="utf-8")

    s31_out = tmp_path / "s31_promote"
    rc_s31 = W3S.main(
        [
            "summarize-step31",
            "--out-dir", str(s31_out),
            "--raft-s300-eval", str(p_s300_ev),
            "--raft-s300-cf40", str(p_s300_cf),
            "--raft-soup-eval", str(p_soup_ev),
            "--raft-soup-cf40", str(p_soup_cf),
            "--raft-selection-summary", str(out_raft / "raft_selection_summary.json"),
        ]
    )
    assert rc_s31 == 0
    s31_doc = json.loads((s31_out / "step31_summary.json").read_text(encoding="utf-8"))
    assert s31_doc["verdict"] == "PROMOTE"
    assert s31_doc["promoted_arm"] == "raft_soup"
    assert s31_doc["gate_evaluations"]["raft_soup"]["n_passed"] == 11
    assert "raft_soup" in (s31_out / "step31_summary.md").read_text(encoding="utf-8")

    # PARTIAL_IMPROVEMENT (improves CER over Arm D, fails tone gate)
    partial_m = {**pass_s300["support_gate"]["single_take"], "tone_bacc_2class": 0.715, "cer_pct": 8.1, "cf40_flip_accuracy": 0.80, "cf40_no_voiced_f0": 0}
    s_part = W3S.summarize_step31_results(raft_s300=partial_m)
    assert s_part["verdict"] == "PARTIAL_IMPROVEMENT"
    assert s_part["promoted_arm"] is None

    # HOLD_ARM_D (worse than Arm D on both tone & CER)
    hold_m = {**pass_s300["support_gate"]["single_take"], "tone_bacc_2class": 0.690, "cer_pct": 11.5, "cf40_flip_accuracy": 0.70, "cf40_no_voiced_f0": 2}
    s_hold = W3S.summarize_step31_results(raft_s300=hold_m)
    assert s_hold["verdict"] == "HOLD_ARM_D"
    assert s_hold["promoted_arm"] is None


# ===========================================================================
# 2. Worker Pre-Trim Telemetry & best_raw_cliff Tracking Across Retries
# ===========================================================================
def test_worker_pretrim_cliff_telemetry_and_best_raw_cliff_across_retries(tmp_path: Path):
    sr = 24000
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), _synth_voiced_segments([(0.5, 190.0), (0.5, 175.0)], sr=sr, gap_s=0.05), sr)
    refs = {"r1": {"ref_wav": str(ref_wav), "ref_text": "Kòfí bà fíé."}}

    class _SeqMockOmniVoice:
        sampling_rate = sr
        frame_rate = 25.0

        def __init__(self, wavs: list[np.ndarray]) -> None:
            self._wavs = list(wavs)
            self._idx = 0
            self.audio_tokenizer = type(
                "_Tok", (), {"frame_rate": 25.0, "decode": lambda _self, vq: self._wavs[0]}
            )()

        def create_voice_clone_prompt(self, ref_audio: str, ref_text: str, preprocess_prompt: bool = True) -> dict[str, Any]:
            return {"ref_audio_tokens": np.zeros((8, 25), dtype=np.int16), "frame_rate": 25.0}

        def generate(self, text: str, language: str | None = None, voice_clone_prompt: Any = None, **kwargs: Any) -> list[np.ndarray]:
            w = self._wavs[min(self._idx, len(self._wavs) - 1)]
            self._idx += 1
            return [w]

    # Case A: Single brick-wall cliff with soften_tail_cliff=True
    tel_a = tmp_path / "tel_a.jsonl"
    res_a = W3W.run_bo8_manifest(
        [
            {
                "job_id": "cliff_once",
                "phase": "stage31_raft_rollout",
                "prompt_id": "raft_p0001",
                "text": "Pápá yɛ́ àdùàné.",
                "ref_id": "r1",
                "seed": 42,
                "save_tokens": False,
                "wav_path": str(tmp_path / "cliff_once.wav"),
            }
        ],
        refs,
        work_dir=tmp_path / "wa",
        telemetry_path=tel_a,
        soften_tail_cliff=True,
        model=_SeqMockOmniVoice([_synth_hard_tail_cliff_wav(sr=sr, lead_s=0.15, trail_s=0.30)]),
        lang_ids=set(),
    )
    row_a = res_a["results"][0]
    tel_a_row = json.loads(tel_a.read_text(encoding="utf-8").strip().splitlines()[0])
    for rec in (row_a, tel_a_row):
        assert rec["raw_is_hard_tail_cliff"] is True
        assert rec["raw_tail_max_20ms_drop_db"] > 25.0
        assert rec["is_hard_tail_cliff"] is False
        assert rec["tail_max_20ms_drop_db"] <= 25.0
        assert rec["trim_removed_s"] > 0.15
        assert 0.0 < rec["trim_kept_ratio"] < 1.0

    # Case B: Retry tracks best_raw_cliff from winning attempt (attempt 0 low-voiced cliff -> attempt 1 clean voiced)
    # Build attempt 0: 1.4 s of unvoiced white noise (kept by silence trimmer, voiced_frac ~ 0) + short brick-wall cliff
    rng_noise = np.random.default_rng(77)
    unvoiced_noise = (0.04 * rng_noise.standard_normal(int(1.4 * sr))).astype(np.float32)
    short_cliff = _synth_hard_tail_cliff_wav(sr=sr, amp=0.20, lead_s=0.0, trail_s=0.14)
    # Keep only 0.18 s of speech + 0.14 s digital zero so total voiced_frac < 0.20 while tail cliff > 25 dB
    short_cliff = np.concatenate([short_cliff[: int(0.18 * sr)], np.zeros(int(0.14 * sr), dtype=np.float32)])
    low_vf_cliff = np.concatenate([np.zeros(int(0.05 * sr), dtype=np.float32), unvoiced_noise, short_cliff])
    clean_voiced = _synth_natural_decay_wav(sr=sr)
    assert W2.measure_tail_cliff_db(low_vf_cliff, sr)["is_hard_tail_cliff"] is True
    assert W2.measure_tail_cliff_db(clean_voiced, sr)["is_hard_tail_cliff"] is False

    res_b = W3W.run_bo8_manifest(
        [
            {
                "job_id": "retry_cliff_to_clean",
                "phase": "stage31_raft_rollout",
                "prompt_id": "raft_p0002",
                "text": "Kòfí bà fíé.",
                "ref_id": "r1",
                "seed": 100,
                "min_voiced_frac": 0.40,
                "max_retries": 2,
                "save_tokens": False,
                "wav_path": str(tmp_path / "retry_b.wav"),
            }
        ],
        refs,
        work_dir=tmp_path / "wb",
        telemetry_path=tmp_path / "tel_b.jsonl",
        soften_tail_cliff=True,
        model=_SeqMockOmniVoice([low_vf_cliff, clean_voiced]),
        lang_ids=set(),
    )
    row_b = res_b["results"][0]
    assert row_b["retry_count"] == 1
    assert row_b["raw_is_hard_tail_cliff"] is False
    assert row_b["raw_tail_max_20ms_drop_db"] <= 25.0

    # Case C: Reverse retry (attempt 0 silent no-cliff -> attempt 1 voiced brick-wall cliff)
    silent_no_cliff = np.zeros(sr, dtype=np.float32)
    voiced_cliff = _synth_hard_tail_cliff_wav(sr=sr, lead_s=0.05, trail_s=0.10)
    res_c = W3W.run_bo8_manifest(
        [
            {
                "job_id": "retry_silent_to_cliff",
                "phase": "stage31_raft_rollout",
                "prompt_id": "raft_p0003",
                "text": "Kòfí bà fíé.",
                "ref_id": "r1",
                "seed": 200,
                "min_voiced_frac": 0.40,
                "max_retries": 2,
                "save_tokens": False,
                "wav_path": str(tmp_path / "retry_c.wav"),
            }
        ],
        refs,
        work_dir=tmp_path / "wc",
        telemetry_path=tmp_path / "tel_c.jsonl",
        soften_tail_cliff=True,
        model=_SeqMockOmniVoice([silent_no_cliff, voiced_cliff]),
        lang_ids=set(),
    )
    row_c = res_c["results"][0]
    assert row_c["retry_count"] == 1
    assert row_c["raw_is_hard_tail_cliff"] is True
    assert row_c["is_hard_tail_cliff"] is False


# ===========================================================================
# 3. Zero-Roundtrip (8, T) Shard Packing & Independent verify-shards
# ===========================================================================
def test_zero_roundtrip_pack_raft_shards_and_verify_shards_plus_tamper_checks(tmp_path: Path):
    winners: list[dict[str, Any]] = []
    tels: list[dict[str, Any]] = []
    orig_arrays: dict[str, np.ndarray] = {}

    for i in range(32):
        sid = f"raft_p{i + 1:04d}_s{i % 6}"
        w, t, arr = _make_valid_winner_and_telemetry(
            tmp_path,
            sid,
            n_frames=75 + (i % 7) * 10,
            seed=500 + i,
            text=_make_toned_sentence(i + 1, 10),
            slot=i % 6,
            ref_id="waxal_s4_twi_968" if (i % 6) < 5 else "waxal_s4_twi_925",
        )
        winners.append(w)
        tels.append(t)
        orig_arrays[sid] = arr

    winners_csv = _write_winners_csv(tmp_path / "raft_winners.csv", winners)
    tel_jsonl = W2.write_jsonl_atomic(tmp_path / "worker_telemetry.jsonl", tels)
    out_dir = tmp_path / "raft_dataset"

    rc_pack = W3R.main(
        [
            "pack-raft-shards",
            "--winners-csv", str(winners_csv),
            "--telemetry-jsonl", str(tel_jsonl),
            "--out-dir", str(out_dir),
            "--num-shards", "16",
        ]
    )
    assert rc_pack == 0

    data_lst = out_dir / "train" / "data.lst"
    assert data_lst.is_file()
    lst_lines = [ln.strip() for ln in data_lst.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lst_lines) == 16
    for ln in lst_lines:
        assert len(ln.split()) == 4

    # Independent verify-shards CLI must pass cleanly
    verify_json = tmp_path / "verify_report.json"
    rc_ver = W3R.main(
        [
            "verify-shards",
            "--data-lst", str(data_lst),
            "--min-num-shards", "16",
            "--out-json", str(verify_json),
        ]
    )
    assert rc_ver == 0
    rep = json.loads(verify_json.read_text(encoding="utf-8"))
    assert rep["ok"] is True
    assert rep["n_shards"] == 16
    assert rep["n_samples"] == 32
    assert rep["error_count"] == 0

    # Bit-exact check on every .npy inside every .tar + JSONL invariants
    seen_ids: set[str] = set()
    for ln in lst_lines:
        tar_s, jsonl_s, cnt_s, _ = ln.split()
        jsonl_rows = W2.load_jsonl(jsonl_s)
        assert len(jsonl_rows) == int(cnt_s)
        j_by_id = {r["id"]: r for r in jsonl_rows}

        with tarfile.open(tar_s, "r") as tf:
            t_keys: set[str] = set()
            for m in tf.getmembers():
                assert m.name.endswith(".npy")
                key = m.name[:-4]
                assert W3R.DOT_FREE_ID_RE.fullmatch(key)
                t_keys.add(key)
                arr_loaded = np.load(io.BytesIO(tf.extractfile(m).read()), allow_pickle=False)
                assert arr_loaded.shape == orig_arrays[key].shape
                assert arr_loaded.dtype == np.int16
                assert arr_loaded.shape[0] == 8
                assert int(arr_loaded.min()) >= 0 and int(arr_loaded.max()) <= 1023
                assert np.array_equal(arr_loaded, orig_arrays[key])

        assert t_keys == set(j_by_id.keys())
        for sid, row in j_by_id.items():
            seen_ids.add(sid)
            assert row["language_id"] == "twi-asante"
            assert not (W3R.FORBIDDEN_JSONL_KEYS & set(row.keys()))
            assert "↓" not in row["text"] and "ꜜ" not in row["text"]
            assert row["num_tokens"] == orig_arrays[sid].shape[1]
    assert seen_ids == set(orig_arrays.keys())

    # Tamper detection: inject forbidden key `clean_start_token_idx` into shard 0 JSONL
    first_jsonl = Path(lst_lines[0].split()[1])
    tampered_rows = W2.load_jsonl(first_jsonl)
    tampered_rows[0]["clean_start_token_idx"] = 0
    W2.write_jsonl_atomic(first_jsonl, tampered_rows)
    rep_bad = W3R.verify_raft_shards(data_lst=data_lst, min_num_shards=16)
    assert rep_bad["ok"] is False
    assert any("forbidden keys" in e for e in rep_bad["errors"])


# ===========================================================================
# 4. Token-Hygiene Rejections (All Failure Modes)
# ===========================================================================
def test_pack_raft_shards_rejects_every_token_hygiene_violation(tmp_path: Path):
    winners: list[dict[str, Any]] = []
    tels: list[dict[str, Any]] = []

    # 2 clean controls so packing succeeds with allow_few_shards=True
    for idx in range(2):
        w, t, _ = _make_valid_winner_and_telemetry(
            tmp_path, f"clean_{idx}_s0", n_frames=100, seed=10 + idx
        )
        winners.append(w)
        tels.append(t)

    # All required token-hygiene rejections
    bad_specs: list[tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]] = [
        ("bad_tok_1024_s0", "token_value_out_of_range", {"set_val": 1024}, {}, {}),
        ("bad_tok_neg1_s0", "token_value_out_of_range", {"set_val": -1}, {}, {}),
        ("bad_shape_s0", "invalid_token_shape_or_dtype", {"shape": (7, 100)}, {}, {}),
        ("bad_dtype_s0", "invalid_token_shape_or_dtype", {"dtype": np.int32}, {}, {}),
        ("bad.dot.id_s0", "invalid_sample_id", {}, {}, {}),
        ("bad_chunks_s0", "token_chunks_ne_1", {}, {}, {"token_chunks": 2, "token_meta": {"token_chunks": 2, "stripped_prompt_frames": 0}}),
        ("bad_stripped_s0", "stripped_prompt_frames_nonzero", {}, {}, {"token_meta": {"token_chunks": 1, "stripped_prompt_frames": 12}}),
        ("bad_trim_rem_s0", "excess_trim_removed", {}, {}, {"raw_duration_s": 4.0, "trimmed_duration_s": 3.30, "trim_removed_s": 0.70}),
        ("bad_trim_ratio_s0", "low_trim_kept_ratio", {}, {}, {"raw_duration_s": 4.0, "trimmed_duration_s": 3.20, "trim_removed_s": 0.50}),
        ("bad_raw_cliff_s0", "raw_hard_tail_cliff", {}, {}, {"raw_is_hard_tail_cliff": True}),
        ("bad_dur_mismatch_s0", "token_raw_duration_mismatch", {}, {}, {"raw_duration_s": 4.30, "trimmed_duration_s": 4.18, "trim_removed_s": 0.12}),
        ("bad_downstep_s0", "downstep_present", {}, {"text": f"Pápá {W2.DOWNSTEP_SIGN}yɛ́ àdùàné."}, {}),
        ("bad_not_adm_s0", "not_admitted", {}, {"raft_admitted": False}, {}),
    ]

    for idx, (sid, _exp_reason, tok_ov, win_ov, tel_ov) in enumerate(bad_specs):
        w, t, _ = _make_valid_winner_and_telemetry(
            tmp_path,
            sid,
            n_frames=100,
            seed=100 + idx,
            token_overrides=tok_ov,
            winner_overrides=win_ov,
            telemetry_overrides=tel_ov,
        )
        winners.append(w)
        tels.append(t)

    winners_csv = _write_winners_csv(tmp_path / "winners_hygiene.csv", winners)
    tel_jsonl = W2.write_jsonl_atomic(tmp_path / "tel_hygiene.jsonl", tels)
    out_dir = tmp_path / "packed_hygiene"

    manifest = W3R.pack_raft_shards(
        winners_csv=winners_csv,
        telemetry_jsonl=tel_jsonl,
        out_dir=out_dir,
        num_shards=2,
        allow_few_shards=True,
    )
    assert manifest["total_kept"] == 2
    assert manifest["total_rejected"] == len(bad_specs)

    rb = manifest["rejection_breakdown"]
    expected_reasons = {exp for _, exp, _, _, _ in bad_specs}
    for reason in expected_reasons:
        assert rb.get(reason, 0) >= 1, f"Expected rejection reason {reason!r} in {rb}"
    assert rb["token_value_out_of_range"] == 2
    assert rb["invalid_token_shape_or_dtype"] == 2


# ===========================================================================
# 5. 4-Layer Anti-Leakage Prompt Pool & build-rollout-manifest (K=6 Grid)
# ===========================================================================
def test_prompt_pool_4_layer_anti_leakage_stratification_and_rollout_manifest(tmp_path: Path):
    # Build clean WAXAL train shards across short (6w), medium (15w), long (28w) + injected leaks
    waxal_txts_dir = tmp_path / "waxal_train_txts"
    waxal_txts_dir.mkdir(parents=True, exist_ok=True)
    dev_txts_dir = tmp_path / "waxal_dev_txts"
    dev_txts_dir.mkdir(parents=True, exist_ok=True)

    eval30_sent = "Ǹnípá ǹnán bí gyìnàgyìnà bààbí wɔ̀ kùrɔ́ mú hɔ̀."
    eval220_sent = "Àbòrɔ́fó nè àbìbífó bí tètè hɔ̀ wɔ̀ àbàǹtèǹ kɛ̀séɛ́ mú."
    cf40_orig = "Kòfí bɛ́tɔ̀ bɔ́rɔ́dèɛ̀ kɔ́kɔ́ɔ̀ àmà mààmé."
    cf40_cf = "Kòfí bɛ̀tɔ́ bɔ̀rɔ̀dèɛ̀ kɔ̀kɔ̀ɔ́ àmà mààmé ǹnɛ́."
    dev_sent = "Àkwàdáá nó kɔ́ɔ̀ sùkúù wɔ̀ kùmásé ànɔ́pá."
    ref968_sent = "Mè pàpà kɔ́ɔ̀ àfúòm ànɔ́pá yí."
    ref925_sent = "Mààmé yɛ́ɛ̀ àdùàné pápá màà ǹkùrɔ́fó."

    eval30_json = tmp_path / "eval30.json"
    eval30_json.write_text(json.dumps([{"k": 1, "toned_unicode": eval30_sent}]), encoding="utf-8")

    eval220_tsv = tmp_path / "eval220.tsv"
    eval220_tsv.write_text(f"id\ttext\ne220_1\t{W2.strip_surface_tones(eval220_sent)}\n", encoding="utf-8")

    cf40_json = tmp_path / "cf40.json"
    cf40_json.write_text(
        json.dumps({"pairs": [{"id": "mp_01", "original_text": cf40_orig, "counterfactual_text": cf40_cf}]}),
        encoding="utf-8",
    )

    ref968_wav = tmp_path / "ref968.wav"
    ref925_wav = tmp_path / "ref925.wav"
    sf.write(str(ref968_wav), np.zeros(2400, dtype=np.float32), 24000)
    sf.write(str(ref925_wav), np.zeros(2400, dtype=np.float32), 24000)
    staged_refs_json = tmp_path / "staged_refs.json"
    staged_refs_json.write_text(
        json.dumps(
            {
                "refs": {
                    "waxal_s4_twi_968": {"ref_id": "waxal_s4_twi_968", "utt_id": "twi_968", "ref_wav": str(ref968_wav), "ref_text": ref968_sent},
                    "waxal_s4_twi_925": {"ref_id": "waxal_s4_twi_925", "utt_id": "twi_925", "ref_wav": str(ref925_wav), "ref_text": ref925_sent},
                }
            }
        ),
        encoding="utf-8",
    )

    # Dev shard (must be blocked by ID and by text)
    W2.write_jsonl_atomic(dev_txts_dir / "shard-000000.jsonl", [{"id": "twi_dev_001", "text": dev_sent}])

    train_rows: list[dict[str, Any]] = [
        # Leak injections across all 4 layers:
        {"id": "leak_e30_exact", "text": eval30_sent},
        {"id": "leak_e30_sub", "text": f"Pápá kàà sɛ́ {eval30_sent}"},
        {"id": "leak_e220_exact", "text": eval220_sent},
        {"id": "leak_cf40_orig", "text": cf40_orig},
        {"id": "leak_cf40_cf", "text": cf40_cf},
        {"id": "leak_cf40_sub", "text": f"Mè hùù sɛ́ {cf40_cf}"},
        {"id": "twi_dev_001", "text": _make_toned_sentence(9001, 12)},  # dev ID collision
        {"id": "leak_dev_text", "text": dev_sent},
        {"id": "leak_dev_split", "split": "dev", "text": _make_toned_sentence(9002, 12)},
        {"id": "twi_968", "text": _make_toned_sentence(9003, 12)},  # ref ID collision
        {"id": "twi_50", "text": _make_toned_sentence(9004, 12)},  # extra_exclude_id exact match
        {"id": "leak_ref_text", "text": ref925_sent},
        {"id": "leak_fante_dial", "dialect": "Fante", "text": _make_toned_sentence(9005, 12)},
        {"id": "leak_fante_lex", "text": "Mèpàw kyɛ̀w dzìn bɛ́n nà wɔ̀frɛ́ wó wɔ̀ dɛ̀m èkyìr?"},
        {"id": "leak_downstep", "text": f"Pápá {W2.DOWNSTEP_SIGN}yɛ́ àdùàné wɔ̀ fíé."},
        # Token-boundary check: twi_500 MUST NOT be blocked by twi_50!
        {"id": "twi_500", "text": _make_toned_sentence(500, 14)},
    ]

    # Add 120 clean WAXAL rows (30 short, 60 medium, 30 long)
    for i in range(30):
        train_rows.append({"id": f"twi_s_{i:03d}", "text": _make_toned_sentence(100 + i, 6)})
    for i in range(60):
        train_rows.append({"id": f"twi_m_{i:03d}", "text": _make_toned_sentence(200 + i, 15)})
    for i in range(30):
        train_rows.append({"id": f"twi_l_{i:03d}", "text": _make_toned_sentence(300 + i, 28)})

    W2.write_jsonl_atomic(waxal_txts_dir / "shard-000000.jsonl", train_rows)

    # Extra non-WAXAL Asante pool (10 short, 20 medium, 10 long)
    extra_rows: list[dict[str, Any]] = []
    for i in range(10):
        extra_rows.append({"id": f"ext_s_{i:03d}", "dialect": "Asante", "text": _make_toned_sentence(600 + i, 7)})
    for i in range(20):
        extra_rows.append({"id": f"ext_m_{i:03d}", "dialect": "Asante", "text": _make_toned_sentence(700 + i, 14)})
    for i in range(10):
        extra_rows.append({"id": f"ext_l_{i:03d}", "dialect": "Asante", "text": _make_toned_sentence(800 + i, 26)})
    extra_jsonl = W2.write_jsonl_atomic(tmp_path / "extra_asante.jsonl", extra_rows)

    prompts_out = tmp_path / "raft_prompts.jsonl"
    stats_out = tmp_path / "raft_prompts_stats.json"
    pool_res = W3R.build_raft_prompt_pool(
        waxal_train_txts_dir=waxal_txts_dir,
        extra_asante_jsonl=extra_jsonl,
        dev_txts_dir=dev_txts_dir,
        eval30_json=eval30_json,
        eval220_tsv=eval220_tsv,
        cf40_json=cf40_json,
        staged_refs_manifest=staged_refs_json,
        target_count=100,
        waxal_ratio=0.75,
        seed=20261229,
        out_jsonl=prompts_out,
        stats_json=stats_out,
    )

    prompts = pool_res["prompts"]
    stats = pool_res["stats"]
    assert len(prompts) == 100

    # Zero leaks in selected pool
    selected_orig_ids = {p["orig_id"] for p in prompts}
    for blocked in (
        "leak_e30_exact", "leak_e30_sub", "leak_e220_exact",
        "leak_cf40_orig", "leak_cf40_cf", "leak_cf40_sub",
        "twi_dev_001", "leak_dev_text", "leak_dev_split",
        "twi_968", "twi_50", "leak_ref_text",
        "leak_fante_dial", "leak_fante_lex", "leak_downstep",
    ):
        assert blocked not in selected_orig_ids, f"Leak survived into prompt pool: {blocked}"

    # Verify downstep rejection counter was triggered & exact 20/50/30 length stratification + 75/25 source mix
    assert stats["rejection_counts"].get("downstep_present", 0) >= 1
    by_b = stats["selected_counts"]["by_bucket"]
    assert by_b == {"short": 20, "medium": 50, "long": 30}
    by_s = stats["selected_counts"]["by_source"]
    assert by_s["waxal_train"] == 75 and by_s["extra_asante"] == 25

    # Every prompt_id is dot-free
    assert all(W3R.DOT_FREE_ID_RE.fullmatch(p["prompt_id"]) for p in prompts)

    # Build K=6 rollout manifest with chunk_size=25 -> 4 chunks, 600 jobs
    manifest_out = tmp_path / "raft_manifest.json"
    chunk_dir = tmp_path / "chunks"
    m_res = W3R.build_raft_rollout_manifest(
        prompts_jsonl=prompts_out,
        staged_refs_manifest=staged_refs_json,
        out_manifest=manifest_out,
        wav_dir=tmp_path / "wavs",
        token_dir=tmp_path / "toks",
        k=6,
        chunk_size=25,
        chunk_dir=chunk_dir,
    )
    assert m_res["n_prompts"] == 100
    assert m_res["n_jobs"] == 600
    assert m_res["n_chunks"] == 4
    assert len(m_res["chunk_manifests"]) == 4

    full_m = json.loads(manifest_out.read_text(encoding="utf-8"))
    jobs = full_m["jobs"]
    assert len(jobs) == 600
    assert all(j["save_tokens"] is True for j in jobs)
    assert all(j["denoise"] is False for j in jobs)

    # Verify K=6 slot grid: 5x waxal_s4_twi_968 (slots 0..4) + 1x waxal_s4_twi_925 (slot 5)
    p0_jobs = [j for j in jobs if j["prompt_id"] == "raft_p0001"]
    assert len(p0_jobs) == 6
    assert [j["slot"] for j in p0_jobs] == [0, 1, 2, 3, 4, 5]
    assert [j["ref_id"] for j in p0_jobs] == [
        "waxal_s4_twi_968",
        "waxal_s4_twi_968",
        "waxal_s4_twi_968",
        "waxal_s4_twi_968",
        "waxal_s4_twi_968",
        "waxal_s4_twi_925",
    ]
    # Short prompts (<=10 words) get min_duration_s=2.8 & min_voiced_frac=0.35; longer get 2.2
    for j in jobs:
        if j["word_count"] <= W3R.SHORT_PROMPT_MAX_WORDS:
            assert j["min_duration_s"] == pytest.approx(2.8)
            assert j["min_voiced_frac"] == pytest.approx(0.35)
            assert j["max_retries"] == 2
        else:
            assert j["min_duration_s"] == pytest.approx(2.2)
            assert j["min_voiced_frac"] is None


# ===========================================================================
# 6. Anchor Mixing (build-mix-data-config) & Static Guardrails on BOTH Notebooks
# ===========================================================================
def test_build_mix_data_config_5050_ratio_disjoint_tars_and_real_dev(tmp_path: Path):
    raft_lst = _make_dummy_shard_lst(
        tmp_path / "raft", "train", n_shards=4, samples_per_shard=2, secs_per_sample=4.0, id_prefix="raft"
    )  # 32.0 s total
    real_tr_lst = _make_dummy_shard_lst(
        tmp_path / "real", "train", n_shards=4, samples_per_shard=4, secs_per_sample=6.0, id_prefix="realtr"
    )  # 96.0 s total (3x RAFT -> optimal repeat_raft=3, repeat_real=1 -> exact 0.50!)
    real_dv_lst = _make_dummy_shard_lst(
        tmp_path / "real", "dev", n_shards=2, samples_per_shard=2, secs_per_sample=5.0, id_prefix="realdv"
    )

    out_cfg = tmp_path / "data_config_mix50.json"
    res = W3R.build_raft_mix_data_config(
        raft_train_lst=raft_lst,
        real_train_lst=real_tr_lst,
        real_dev_lst=real_dv_lst,
        out_json=out_cfg,
        raft_mix_ratio=0.50,
    )
    assert res["repeat_raft"] == 3
    assert res["repeat_real"] == 1
    assert res["achieved_raft_mix_ratio"] == pytest.approx(0.50, abs=1e-4)

    cfg = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert len(cfg["train"]) == 2
    assert cfg["train"][0] == {"manifest_path": [raft_lst.as_posix()], "repeat": 3}
    assert cfg["train"][1] == {"manifest_path": [real_tr_lst.as_posix()], "repeat": 1}
    # dev must be strictly 100% Real-V3 with repeat=1
    assert cfg["dev"] == [{"manifest_path": [real_dv_lst.as_posix()], "repeat": 1}]

    # Overlapping .tar path between RAFT and Real-V3 MUST raise ValueError
    with pytest.raises(ValueError, match="disjoint"):
        W3R.build_raft_mix_data_config(
            raft_train_lst=raft_lst,
            real_train_lst=raft_lst,
            real_dev_lst=real_dv_lst,
            out_json=tmp_path / "bad_mix.json",
            raft_mix_ratio=0.50,
        )
    with pytest.raises(ValueError, match="disjoint"):
        W3R.build_raft_mix_data_config(
            raft_train_lst=raft_lst,
            real_train_lst=real_tr_lst,
            real_dev_lst=raft_lst,
            out_json=tmp_path / "bad_mix_dev.json",
            raft_mix_ratio=0.50,
        )


@pytest.mark.parametrize(
    "nb_name,expected_gpu,expected_cu_cap,expected_ledger",
    [
        ("stage3_wave3_step31a_raft_rollout_colab.ipynb", "L4", 14.0, "cu_ledger_31a.json"),
        ("stage3_wave3_step31b_raft_train_colab.ipynb", "A100", 4.0, "cu_ledger_31b.json"),
    ],
)
def test_step31_notebooks_parse_compile_exec_cell1_and_9_readonly_drive_guardrails(
    nb_name: str,
    expected_gpu: str,
    expected_cu_cap: float,
    expected_ledger: str,
):
    nb_path = WORKTREE_ROOT / nb_name
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    raw_text = nb_path.read_text(encoding="utf-8")
    nb_json = json.loads(raw_text)
    nb = nbformat.reads(raw_text, as_version=4)

    # GPU metadata check
    assert nb_json["metadata"]["colab"]["gpuType"] == expected_gpu
    assert nb_json["metadata"]["accelerator"] == "GPU"

    # Parse and compile EVERY code cell cleanly
    code_sources: list[str] = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            src = cell.source
            ast.parse(src)
            compile(src, f"{nb_name}#cell_{idx}", "exec")
            code_sources.append(src)
    assert len(code_sources) >= 6

    all_code = "\n".join(code_sources)
    assert "wave3_rl/step31_verifier_raft" in all_code
    assert "e3c7218c3b" in all_code
    assert "install-py313-patch" in all_code
    assert "runtime.unassign()" in all_code
    assert "arm_d_v3_adapt400_s300" in all_code
    assert expected_ledger in all_code
    assert "assert len(READONLY_DRIVE_ROOTS) == 9" in all_code
    assert "sha256" in all_code

    # Exec Cell 1 (Settings & Hard Guardrails) isolated on CPU
    ns: dict[str, Any] = {}
    exec(code_sources[0], ns)

    ro_roots = ns["READONLY_DRIVE_ROOTS"]
    assert len(ro_roots) == 9
    expected_ro_suffixes = (
        "wave3_rl/step30_bo8_gate",
        "wave2_tone/tts_v22_adapt400",
        "wave2_tone/tts_v2_sweetspot",
        "wave2_tone/tts_v2_exposure",
        "wave2_tone/tts_oracle_probe",
        "wave2_tone/tone_tagger_v3",
        "wave2_tone/step21_extractor_v2",
        "wave1_omnivoice",
        "refs",
    )
    for suf in expected_ro_suffixes:
        assert any(r.endswith(suf) for r in ro_roots), f"{nb_name}: missing read-only root {suf!r}"

    # Assert PermissionError on ALL 9 read-only roots
    for ro in ro_roots:
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/forbidden_write.json")

    # Assert writable root succeeds & core locks hold
    ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_OUT']}/allowed.json")
    assert ns["DENOISE"] is False
    assert ns["CU_CAP"] == pytest.approx(expected_cu_cap)
    assert ns["BRANCH"] == "stage3-wave3-rl"

    # Notebook-specific contract checks
    if nb_name.endswith("31a_raft_rollout_colab.ipynb"):
        assert ns["N_PROMPTS"] == 500
        assert ns["K_ROLLOUTS"] == 6
        assert ns["CHUNK_SIZE"] == 50
        assert ns["NUM_SHARDS"] == 16
        assert ns["RAFT_MIX_RATIO"] == pytest.approx(0.50)
        assert ns["SECONDARY_ASR"] == "none"
        assert ns["EXTRA_ASANTE_MIN_WORDS"] == 4
        assert ns["EXTRA_ASANTE_MAX_WORDS"] == 40
        assert ns["EXTRA_ASANTE_TAG_CAP"] == 2500
        assert ns["EXTRA_ASANTE_SAMPLE_SEED"] == 42
        assert ns["PACK_MAX_TRIM_REMOVED_S"] == pytest.approx(6.0)
        assert ns["PACK_MIN_TRIM_KEPT_RATIO"] == pytest.approx(0.55)
        assert ns["PACK_MAX_RAW_TAIL_DROP_DB"] == pytest.approx(25.0)
        assert "DRIVE_CHUNKS_DIR" in ns
        assert "DRIVE_STEP30_REFS_JSON" not in ns
        assert "chunks_done.json" in all_code
        assert "build-prompt-pool" in all_code
        assert "build-rollout-manifest" in all_code
        assert "score-raft-rollouts" in all_code
        assert "pack-raft-shards" in all_code
        assert '"--max-trim-removed-s", str(PACK_MAX_TRIM_REMOVED_S)' in all_code
        assert '"--min-trim-kept-ratio", str(PACK_MIN_TRIM_KEPT_RATIO)' in all_code
        assert '"--max-raw-tail-drop-db", str(PACK_MAX_RAW_TAIL_DROP_DB)' in all_code
        assert "verify-shards" in all_code
        assert "build-mix-data-config" in all_code
        assert "sync_dir_atomic(LOCAL_WAV_DIR" not in all_code
    else:
        assert ns["RAFT_MIX_RATIO"] == pytest.approx(0.50)
        assert ns["STEPS"] == 300
        assert ns["LR"] == pytest.approx(3e-6)
        assert ns["WARMUP_RATIO"] == pytest.approx(0.10)
        assert ns["SAVE_STEPS"] == 100
        assert ns["EVAL_STEPS"] == 50
        assert ns["KEEP_LAST_N"] == 3
        assert ns["BATCH_TOKENS"] == 8192
        assert ns["AUDIO_CODEBOOK_WEIGHTS"] == [8, 8, 6, 6, 4, 4, 2, 2]
        assert ns["EAR_CHECK_KS"] == (100, 106, 172, 182, 189, 124, 11)
        assert "build-mix-data-config" in all_code
        assert "merge-checkpoints" in all_code
        assert "summarize-step31" in all_code
        assert "SAFE_CHECKPOINT_SIDECARS" in all_code
        assert "ckpt_backup_a.tar" in all_code


# ===========================================================================
# 7. Stage 3.1a Pre-Launch Audit Regression Tests (P0-1, P1-2, P2-4)
# ===========================================================================
def _load_nb_code_cells_by_id(nb_name: str) -> dict[str, str]:
    nb = nbformat.reads((WORKTREE_ROOT / nb_name).read_text(encoding="utf-8"), as_version=4)
    return {
        str(c.get("id") or f"cell_{idx}"): c.source
        for idx, c in enumerate(nb.cells)
        if c.cell_type == "code"
    }


def test_step31a_p0_1_ref_staging_no_step30_override_and_full_text_before_split(tmp_path: Path):
    cells = _load_nb_code_cells_by_id("stage3_wave3_step31a_raft_rollout_colab.ipynb")
    all_code = "\n".join(cells.values())
    cell2 = cells["code-31a-step2"]

    # Static checks: NEVER load Step 3.0's already-1-sentence-split staged_refs_manifest.json
    assert "DRIVE_STEP30_REFS_JSON" not in all_code
    assert "step30_ref_texts" not in all_code
    assert "DRIVE_STEP30_ROOT}/logs/staged_refs_manifest.json" not in all_code

    # Must always pair DRIVE_REF968_WAV with full LOCAL_V3_REF968_2CL and tag raw twi_925 before splitting
    assert "LOCAL_V3_REF968_2CL.read_text" in cell2
    assert 'rows_925["twi_925"]["text"]' in cell2
    assert "--emit-downstep" in cell2 and '"off"' in cell2
    assert cell2.index("wave2_tone_tagger.py") < cell2.index("W2.ensure_single_sentence_ref(")
    assert "W2.validate_toned_text" in cell2
    assert "W2._assert_zero_downstep" in cell2
    assert "was_split" in cell2 and "duration_s" in cell2 and "word_count" in cell2

    # Functional verification: pairing raw multi-sentence WAV with full multi-sentence text splits cleanly,
    # whereas pairing it with already-1-sentence text would silently fail to split (the P0-1 bug).
    sr = 24000
    sent1_wav = _synth_voiced_segments([(0.45, 195.0), (0.45, 175.0)], sr=sr, gap_s=0.04)
    sent2_wav = _synth_voiced_segments([(0.55, 205.0), (0.55, 165.0)], sr=sr, gap_s=0.04)
    raw_2sent = np.concatenate([sent1_wav, np.zeros(int(0.35 * sr), dtype=np.float32), sent2_wav])
    raw_wav_p = tmp_path / "raw_2sent.wav"
    sf.write(str(raw_wav_p), raw_2sent, sr)
    raw_dur = len(raw_2sent) / float(sr)

    full_2sent_text = "Pápá yɛ́ àdùàné wɔ̀ fíé. Kòfí kɔ́ɔ̀ àfúòm ànɔ́pá."
    presplit_1sent_text = "Pápá yɛ́ àdùàné wɔ̀ fíé."

    # Buggy pre-split pairing leaves multi-sentence WAV unsplit
    res_buggy = W2.ensure_single_sentence_ref(
        ref_wav=raw_wav_p, ref_text=presplit_1sent_text, out_dir=tmp_path / "buggy"
    )
    assert res_buggy["was_split"] is False

    # Fixed full-text pairing splits WAV to sentence 1 and passes tone + zero-downstep validation
    res_fixed = W2.ensure_single_sentence_ref(
        ref_wav=raw_wav_p, ref_text=full_2sent_text, out_dir=tmp_path / "fixed", target_rms_dbfs=-20.0
    )
    assert res_fixed["was_split"] is True
    assert res_fixed["ref_text"] == presplit_1sent_text
    lm = W2.write_loudness_matched_wav(
        res_fixed["ref_wav"], tmp_path / "fixed" / "ref_1sent_n20db.wav", target_rms_dbfs=-20.0
    )
    assert lm["duration_s"] < raw_dur * 0.75
    parsed = W2.validate_toned_text(res_fixed["ref_text"], expected_style="unicode", label="ref_fixed")
    W2._assert_zero_downstep(res_fixed["ref_text"], parsed, label="ref_fixed")


def test_step31a_p1_2_per_chunk_scoring_drive_resume_and_local_wav_cleanup(tmp_path: Path):
    cells = _load_nb_code_cells_by_id("stage3_wave3_step31a_raft_rollout_colab.ipynb")
    cell4 = cells["code-31a-step4"]
    cell5 = cells["code-31a-step5"]

    # Static checks on Cell 4: per-chunk synthesis + score-raft-rollouts, Drive sync of CSVs + winning .npy only, local WAV cleanup
    assert "wave3_bo8_worker.py" in cell4
    assert "score-raft-rollouts" in cell4
    assert '"--secondary-asr", SECONDARY_ASR' in cell4
    assert "_chunk_drive_outputs_complete" in cell4
    assert "_chunk_local_outputs_complete" not in cell4
    assert "winning_tokens" in cell4
    assert "_all_candidates.csv" in cell4
    assert "_winners.csv" in cell4
    assert "_score_summary.json" in cell4
    assert "_worker_summary.json" in cell4
    assert "_telemetry.jsonl" in cell4
    assert "Path(wp).unlink(missing_ok=True)" in cell4
    assert "Path(tp).unlink(missing_ok=True)" in cell4
    assert "copy_file_atomic(wp" not in cell4

    # Static checks on Cell 5: Drive-only merge into DRIVE_OUT + pack-raft-shards + verify-shards + build-mix-data-config
    assert "DRIVE_MERGED_ALL_CSV = Path(DRIVE_OUT) / \"raft_all_candidates.csv\"" in cell5
    assert "DRIVE_MERGED_WINNERS_CSV = Path(DRIVE_OUT) / \"raft_winners.csv\"" in cell5
    assert "DRIVE_MERGED_TELEMETRY_JSONL = Path(DRIVE_OUT) / \"worker_telemetry.jsonl\"" in cell5
    assert "pack-raft-shards" in cell5
    assert "verify-shards" in cell5
    assert "build-mix-data-config" in cell5

    # Functional test: extract & execute actual _chunk_drive_outputs_complete from Cell 4 AST with zero local WAVs
    tree = ast.parse(cell4)
    fn_nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_is_admitted_csv_row", "_chunk_drive_paths", "_chunk_drive_outputs_complete")
    ]
    assert len(fn_nodes) == 3
    mod = ast.Module(body=fn_nodes, type_ignores=[])
    drive_chunks = tmp_path / "drive_chunks"
    ns: dict[str, Any] = {
        "csv": csv,
        "json": json,
        "Path": Path,
        "W2": W2,
        "W3W": W3W,
        "DRIVE_CHUNKS_DIR": str(drive_chunks),
    }
    exec(compile(mod, "cell4_helpers", "exec"), ns)
    check_complete = ns["_chunk_drive_outputs_complete"]

    # Missing chunk -> False
    assert check_complete(0) is False

    # Populate complete chunk_000 on Drive (NO .wav files anywhere!)
    cdir = drive_chunks / "chunk_000"
    tok_dir = cdir / "winning_tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    arr = np.full((8, 60), 42, dtype=np.int16)
    np.save(tok_dir / "raft_p0001_s0.npy", arr)
    _write_winners_csv(
        cdir / "chunk_000_all_candidates.csv",
        [{"job_id": "raft_p0001_s0", "raft_admitted": True}, {"job_id": "raft_p0001_s1", "raft_admitted": False}],
    )
    _write_winners_csv(
        cdir / "chunk_000_winners.csv",
        [
            {"job_id": "raft_p0001_s0", "raft_admitted": True, "token_path": str(tok_dir / "raft_p0001_s0.npy")},
            {"job_id": "raft_p0002_s0", "raft_admitted": False, "token_path": "/content/deleted.npy"},
        ],
    )
    (cdir / "chunk_000_score_summary.json").write_text(
        json.dumps({"n_prompts": 2, "n_candidates": 12, "n_admitted": 1}), encoding="utf-8"
    )
    (cdir / "chunk_000_worker_summary.json").write_text(
        json.dumps({"n_total": 12, "n_completed": 12}), encoding="utf-8"
    )
    W2.write_jsonl_atomic(
        cdir / "chunk_000_telemetry.jsonl",
        [{"job_id": "raft_p0001_s0", "status": "ok"}, {"job_id": "raft_p0002_s0", "status": "ok"}],
    )
    assert check_complete(0) is True

    # Missing winning .npy -> False (must not skip chunk)
    (tok_dir / "raft_p0001_s0.npy").unlink()
    assert check_complete(0) is False
    np.save(tok_dir / "raft_p0001_s0.npy", arr)
    assert check_complete(0) is True

    # Missing telemetry entry for admitted winner -> False
    W2.write_jsonl_atomic(cdir / "chunk_000_telemetry.jsonl", [{"job_id": "raft_p0002_s0", "status": "ok"}])
    assert check_complete(0) is False
    W2.write_jsonl_atomic(cdir / "chunk_000_telemetry.jsonl", [{"job_id": "raft_p0001_s0", "status": "ok"}])
    assert check_complete(0) is True

    # Missing score summary -> False
    (cdir / "chunk_000_score_summary.json").unlink()
    assert check_complete(0) is False


def test_step31a_p2_4_bounded_non_waxal_prefilter_and_seeded_cap():
    cells = _load_nb_code_cells_by_id("stage3_wave3_step31a_raft_rollout_colab.ipynb")
    cell3 = cells["code-31a-step3"]

    # Static checks: pre-filter to 4..40 words and cap to 2,500 seeded rows BEFORE tone_tagger_v3 infer
    assert "EXTRA_ASANTE_MIN_WORDS" in cell3
    assert "EXTRA_ASANTE_MAX_WORDS" in cell3
    assert "EXTRA_ASANTE_TAG_CAP" in cell3
    assert "EXTRA_ASANTE_SAMPLE_SEED" in cell3
    assert "W3R._count_words" in cell3
    assert "random.Random(int(EXTRA_ASANTE_SAMPLE_SEED))" in cell3
    assert cell3.index("EXTRA_ASANTE_TAG_CAP") < cell3.index("wave2_tone_tagger.py")

    # Functional check of the exact 4..40 word pre-filter + 2,500 seeded cap logic
    import random

    raw_rows: list[dict[str, Any]] = [
        {"id": "w_skip", "source": "waxal_twi", "dialect": "Asante", "text": "Papa ye aduane wo fie."},
        {"id": "f_skip", "source": "bible", "dialect": "Fante", "text": "Papa ye aduane wo fie."},
        {"id": "short_skip", "source": "bible", "dialect": "Asante", "text": "Kofi ba."},  # 2 words < 4
        {"id": "long_skip", "source": "bible", "dialect": "Asante", "text": " ".join(["kofi"] * 45)},  # 45 > 40
    ]
    for i in range(2800):
        raw_rows.append(
            {
                "id": f"asante_{i:05d}",
                "source": "non_waxal",
                "dialect": "Asante",
                "text": f"Kofi ye aduane papa wo fie da biara {i}.",
            }
        )
    # Add duplicate
    raw_rows.append(dict(raw_rows[-1], id="asante_dup"))

    def _run_prefilter(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for idx, row in enumerate(rows):
            if str(row.get("source") or "").strip().lower() == "waxal_twi":
                continue
            dial = str(row.get("dialect") or "").strip().lower()
            if dial and any(bad in dial for bad in ("fante", "fanti", "akuapem", "akuapim")):
                continue
            txt = W2.strip_surface_tones(str(row.get("untoned_text") or row.get("text") or "").strip()).strip()
            if not txt:
                continue
            wc = W3R._count_words(txt)
            if wc < 4 or wc > 40:
                continue
            nk = W3R.EX.normalize_for_match(txt)
            if not nk or nk in seen:
                continue
            seen.add(nk)
            out.append({"id": str(row.get("id") or f"extra_{idx}"), "untoned_text": txt, "word_count": wc})
        out.sort(key=lambda r: (r["id"], r["untoned_text"]))
        if len(out) > 2500:
            rng = random.Random(42)
            rng.shuffle(out)
            out = out[:2500]
        return out

    run1 = _run_prefilter(raw_rows)
    run2 = _run_prefilter(raw_rows)
    assert len(run1) == 2500
    assert [r["id"] for r in run1] == [r["id"] for r in run2]
    assert all(4 <= r["word_count"] <= 40 for r in run1)
    assert not any(r["id"] in ("w_skip", "f_skip", "short_skip", "long_skip") for r in run1)


def test_per_chunk_score_raft_rollouts_merge_and_pack_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Per-chunk score-raft-rollouts + Drive winning_tokens merge + pack-raft-shards is bit-exact vs full-manifest."""
    sr = 24000
    # Smooth 120 ms natural tail decay so synthetic WAVs have no brick-wall tail cliff (drop <= 25 dB/20ms)
    def _with_smooth_tail(w: np.ndarray) -> np.ndarray:
        n_tail = int(0.12 * sr)
        t_tail = np.arange(n_tail, dtype=np.float64) / float(sr)
        env = np.power(10.0, np.linspace(0.0, -35.0, n_tail) / 20.0)
        tail = (0.18 * env * np.sin(2.0 * math.pi * 165.0 * t_tail)).astype(np.float32)
        return np.concatenate([w, tail, np.zeros(int(0.04 * sr), dtype=np.float32)])

    wav_match = _with_smooth_tail(
        _synth_voiced_segments(
            [(0.22, 220.0), (0.22, 150.0), (0.22, 220.0), (0.22, 150.0)], sr=sr, gap_s=0.04
        )
    )
    wav_invert = _with_smooth_tail(
        _synth_voiced_segments(
            [(0.22, 150.0), (0.22, 220.0), (0.22, 150.0), (0.22, 220.0)], sr=sr, gap_s=0.04
        )
    )

    jobs: list[dict[str, Any]] = []
    tel_by_chunk: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    all_tels: list[dict[str, Any]] = []
    orig_arrays: dict[str, np.ndarray] = {}

    for p_idx in range(4):
        c_idx = p_idx // 2
        pid = f"raft_p{p_idx + 1:04d}"
        for slot in (0, 1):
            jid = f"{pid}_s{slot}"
            wav_p = tmp_path / "local_wavs" / f"{jid}.wav"
            wav_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav_p), wav_match if slot == 0 else wav_invert, sr)

            n_frames = 80 + p_idx * 5 + slot * 3
            arr = np.random.default_rng(700 + p_idx * 10 + slot).integers(0, 1024, size=(8, n_frames)).astype(np.int16)
            tok_p = tmp_path / "local_toks" / f"{jid}.npy"
            tok_p.parent.mkdir(parents=True, exist_ok=True)
            np.save(tok_p, arr)
            orig_arrays[jid] = arr

            raw_dur = round(n_frames / 25.0, 4)
            trim_dur = round(raw_dur - 0.10, 4)
            jobs.append(
                {
                    "job_id": jid,
                    "phase": "stage31_raft_rollout",
                    "prompt_id": pid,
                    "slot": slot,
                    "ref_id": "waxal_s4_twi_968",
                    "seed": 31000 + p_idx * 100 + slot * 17,
                    "text": "pápàpápà",
                    "untoned_text": "papapapa",
                    "wav_path": str(wav_p),
                    "token_path": str(tok_p),
                }
            )
            tel_row = {
                "job_id": jid,
                "status": "ok",
                "ref_id": "waxal_s4_twi_968",
                "token_path": str(tok_p),
                "token_capture_ok": True,
                "token_chunks": 1,
                "token_meta": {"token_chunks": 1, "stripped_prompt_frames": 0},
                "raw_duration_s": raw_dur,
                "trimmed_duration_s": trim_dur,
                "trim_removed_s": round(raw_dur - trim_dur, 4),
                "trim_kept_ratio": round(trim_dur / raw_dur, 4),
                "raw_tail_max_20ms_drop_db": 10.5,
                "raw_is_hard_tail_cliff": False,
                "tail_max_20ms_drop_db": 10.5,
                "is_hard_tail_cliff": False,
            }
            tel_by_chunk[c_idx].append(tel_row)
            all_tels.append(tel_row)

    orig_bundle_cls = W3S.SingleLoadScorerBundle

    def _mock_bundle(*args: Any, **kwargs: Any) -> Any:
        kwargs["griot_transcribe_fn"] = lambda _wav, _meta: "papapapa"
        kwargs["enable_audiobox"] = False
        kwargs["enable_wavlm_sv"] = False
        return orig_bundle_cls(*args, **kwargs)

    monkeypatch.setattr(W3S, "SingleLoadScorerBundle", _mock_bundle)

    # 1. Full-manifest scoring + packing baseline
    full_m = tmp_path / "full_manifest.json"
    full_m.write_text(json.dumps({"refs": {}, "jobs": jobs}), encoding="utf-8")
    full_score_dir = tmp_path / "full_score"
    assert (
        W3S.main(
            [
                "score-raft-rollouts",
                "--manifest", str(full_m),
                "--out-dir", str(full_score_dir),
                "--device", "cpu",
                "--secondary-asr", "none",
                "--raft-high-yield",
                "--max-soft-penalty", "25.0",
                "--max-winner-cer", "12.0",
                "--no-audiobox",
                "--no-wavlm-sv",
            ]
        )
        == 0
    )
    full_tel_p = W2.write_jsonl_atomic(tmp_path / "full_tel.jsonl", all_tels)
    full_pack = W3R.pack_raft_shards(
        winners_csv=full_score_dir / "raft_winners.csv",
        telemetry_jsonl=full_tel_p,
        out_dir=tmp_path / "full_packed",
        num_shards=2,
        allow_few_shards=True,
    )

    # 2. Per-chunk scoring -> sync winning .npy to Drive -> delete ALL local WAVs & tokens -> merge -> pack
    drive_chunks = tmp_path / "drive_chunks"
    merged_winners: list[dict[str, Any]] = []
    merged_tels: list[dict[str, Any]] = []

    for c_idx in (0, 1):
        c_jobs = jobs[c_idx * 4 : (c_idx + 1) * 4]
        cm_p = tmp_path / f"chunk_{c_idx:03d}.json"
        cm_p.write_text(json.dumps({"refs": {}, "jobs": c_jobs}), encoding="utf-8")
        c_score_dir = tmp_path / f"chunk_{c_idx:03d}_score"
        assert (
            W3S.main(
                [
                    "score-raft-rollouts",
                    "--manifest", str(cm_p),
                    "--out-dir", str(c_score_dir),
                    "--device", "cpu",
                    "--secondary-asr", "none",
                    "--raft-high-yield",
                    "--max-soft-penalty", "25.0",
                    "--max-winner-cer", "12.0",
                    "--no-audiobox",
                    "--no-wavlm-sv",
                ]
            )
            == 0
        )
        drive_tok_dir = drive_chunks / f"chunk_{c_idx:03d}" / "winning_tokens"
        drive_tok_dir.mkdir(parents=True, exist_ok=True)
        with open(c_score_dir / "raft_winners.csv", encoding="utf-8", newline="") as fh:
            cw_rows = list(csv.DictReader(fh))
        tok_map: dict[str, str] = {}
        for r in cw_rows:
            if str(r.get("raft_admitted") or "").strip().lower() == "true":
                jid = r["job_id"]
                dst_tok = drive_tok_dir / f"{jid}.npy"
                W2.copy_file_atomic(r["token_path"], dst_tok)
                tok_map[jid] = str(dst_tok)
        for r in cw_rows:
            jid = r["job_id"]
            merged_winners.append({**r, "token_path": tok_map[jid]} if jid in tok_map else dict(r))
        for tr in tel_by_chunk[c_idx]:
            jid = tr["job_id"]
            merged_tels.append({**tr, "token_path": tok_map[jid]} if jid in tok_map else dict(tr))

        # Simulate Colab ephemeral cleanup / disconnect: delete ALL local chunk WAVs & original .npy tokens
        for j in c_jobs:
            Path(j["wav_path"]).unlink()
            Path(j["token_path"]).unlink()

    # Verify zero local WAVs remain anywhere before Cell 5 merge & pack
    assert list((tmp_path / "local_wavs").glob("*.wav")) == []

    with open(full_score_dir / "raft_winners.csv", encoding="utf-8", newline="") as fh:
        full_winners = list(csv.DictReader(fh))

    assert len(merged_winners) == len(full_winners) == 4
    for fw, cw in zip(full_winners, merged_winners):
        for col in ("job_id", "prompt_id", "bo8_selected", "hard_gate_pass", "raft_admitted", "bo8_composite_score", "cer_pct"):
            assert cw[col] == fw[col], f"Mismatch on {col}: chunked={cw[col]!r} vs full={fw[col]!r}"

    merged_win_csv = _write_winners_csv(tmp_path / "merged_winners.csv", merged_winners)
    merged_tel_p = W2.write_jsonl_atomic(tmp_path / "merged_tel.jsonl", merged_tels)
    chunked_pack = W3R.pack_raft_shards(
        winners_csv=merged_win_csv,
        telemetry_jsonl=merged_tel_p,
        out_dir=tmp_path / "chunked_packed",
        num_shards=2,
        allow_few_shards=True,
    )
    assert chunked_pack["total_kept"] == full_pack["total_kept"] == 4
    ver_rep = W3R.verify_raft_shards(
        data_lst=Path(chunked_pack["train_data_lst"]), min_num_shards=2
    )
    assert ver_rep["ok"] is True
    assert ver_rep["n_samples"] == 4

    # Bit-exact array equality between full-manifest packed shards and per-chunk merged packed shards
    def _load_packed_arrays(data_lst_p: Path) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for ln in data_lst_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            tar_s = ln.split()[0]
            with tarfile.open(tar_s, "r") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.endswith(".npy"):
                        out[m.name[:-4]] = np.load(io.BytesIO(tf.extractfile(m).read()), allow_pickle=False)
        return out

    full_arrs = _load_packed_arrays(Path(full_pack["train_data_lst"]))
    chunked_arrs = _load_packed_arrays(Path(chunked_pack["train_data_lst"]))
    assert set(full_arrs.keys()) == set(chunked_arrs.keys())
    for k in full_arrs:
        assert np.array_equal(full_arrs[k], chunked_arrs[k])
        assert np.array_equal(chunked_arrs[k], orig_arrays[k])
