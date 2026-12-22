"""CPU unit tests for Stage 3 Eval Suite v2 (`scripts/stage3_eval_v2.py`) and
Twi tonal minimal-pair test set (`results/stage3_eval_v2/minimal_pairs_40.json`).

Run:
  /home/cognitrix/.local/bin/uv run --no-project \
    --python /home/cognitrix/work/tonediag/.venv/bin/python \
    --with pytest pytest tests/test_stage3_eval_v2.py -v
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
import pytest
import soundfile as sf
from scipy.signal import butter, filtfilt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import stage3_eval_gate as G  # noqa: E402
import stage3_eval_v2 as V2  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------
def _synth_harmonic_segment(
    f0_hz: float | np.ndarray,
    dur_s: float,
    sr: int = 16000,
    amp: float = 0.25,
    rolloff_power: float = 1.0,
    formant_hz: float | None = None,
    subharmonic_ratio: float = 0.0,
) -> np.ndarray:
    """Synthesize a clean voiced harmonic signal with constant or time-varying F0."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    if np.ndim(f0_hz) == 0:
        f0_arr = np.full(n, float(f0_hz), dtype=np.float64)
    else:
        f0_arr = np.asarray(f0_hz, dtype=np.float64)
        assert len(f0_arr) == n
    phase = 2.0 * np.pi * np.cumsum(f0_arr) / sr
    sig = np.zeros(n, dtype=np.float64)
    f0_max = float(np.max(f0_arr))
    for h in range(1, 18):
        if f0_max * h >= sr / 2 - 200:
            break
        gain = 1.0 / (h ** rolloff_power)
        if formant_hz is not None:
            freq_med = float(np.median(f0_arr)) * h
            gain = 0.25 * gain + np.exp(-0.5 * ((freq_med - formant_hz) / 240.0) ** 2)
        sig += gain * np.sin(h * phase)
    if subharmonic_ratio > 0.0:
        # Inject strong subharmonic at 0.5 * f0 (mimics mobile ASR pitch halving)
        sub_phase = 0.5 * phase
        for h in (1, 3, 5):
            if 0.5 * f0_max * h < sr / 2 - 200:
                sig += (subharmonic_ratio / h) * np.sin(h * sub_phase)
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig /= peak
    return (amp * sig).astype(np.float32)


def _synth_tonal_utterance(
    f0_targets_hz: list[float],
    sr: int = 16000,
    syl_dur: float = 0.16,
    gap: float = 0.05,
    amp: float = 0.25,
) -> np.ndarray:
    """Create a multi-syllable voiced utterance with distinct per-syllable vowel
    formants (for clean MFCC DTW alignment) and controlled per-syllable F0."""
    formant_centers = [600.0, 1400.0, 2400.0, 900.0, 1900.0, 2900.0, 700.0, 1600.0, 2600.0]
    chunks = [np.zeros(int(0.05 * sr), dtype=np.float32)]
    for idx, f0 in enumerate(f0_targets_hz):
        fc = formant_centers[idx % len(formant_centers)]
        seg = _synth_harmonic_segment(f0, syl_dur, sr=sr, amp=amp, formant_hz=fc)
        env = np.sin(np.pi * np.linspace(0.0, 1.0, len(seg))) ** 1.5
        chunks.append((seg * env).astype(np.float32))
        chunks.append(np.zeros(int(gap * sr), dtype=np.float32))
    return np.concatenate(chunks)


# ---------------------------------------------------------------------------
# 1. Pitch extraction v2: p.xs()[0] timestamp shift fix & adaptive bounds
# ---------------------------------------------------------------------------
def test_f0_st_v2_fixes_praat_timestamp_offset():
    """Verify `f0_st_v2` shifts Praat's pitch track by `int(round(p.xs()[0]*SR/HOP))`
    so a sharp pitch transition aligns with its true sample timestamp, whereas
    legacy `stage3_eval_gate.f0_st` is shifted early by ~24-27 ms (2-3 frames)."""
    sr = V2.SR
    step_s = 0.40
    total_s = 0.80
    n = int(round(total_s * sr))
    step_idx = int(round(step_s * sr))
    f0_contour = np.empty(n, dtype=np.float64)
    f0_contour[:step_idx] = 140.0
    f0_contour[step_idx:] = 240.0
    y = _synth_harmonic_segment(f0_contour, total_s, sr=sr, amp=0.3)

    # Measure Praat's actual p.xs()[0] offset for pass 1
    p_raw = parselmouth.Sound(y.astype(np.float64), sr).to_pitch_ac(
        time_step=V2.HOP / sr, pitch_floor=65.0, pitch_ceiling=400.0
    )
    expected_t0 = int(round(float(p_raw.xs()[0]) * sr / V2.HOP))
    assert expected_t0 >= 2, f"Expected Praat t0 >= 2 frames (~25ms), got {expected_t0}"

    f_old = G.f0_st(y)
    f_v2_no_adapt = V2.f0_st_v2(y, adaptive=False)
    f_v2_adapt = V2.f0_st_v2(y, adaptive=True)

    assert len(f_v2_no_adapt) == len(f_old) == 1 + len(y) // V2.HOP
    # Leading frames [0:expected_t0] must be NaN after t0 shift, whereas legacy f0_st puts voiced values at index 0
    assert np.isfinite(f_old[0])
    assert np.all(np.isnan(f_v2_no_adapt[:expected_t0]))

    # Find the frame index where F0 crosses the midpoint (0 st) from low to high
    true_step_frame = int(round(step_s * sr / V2.HOP))  # frame 40
    old_cross = int(np.where(np.isfinite(f_old) & (f_old > 0.0))[0][0])
    v2_cross = int(np.where(np.isfinite(f_v2_no_adapt) & (f_v2_no_adapt > 0.0))[0][0])
    v2_adapt_cross = int(np.where(np.isfinite(f_v2_adapt) & (f_v2_adapt > 0.0))[0][0])

    # Legacy f0_st jumps early by expected_t0 frames; v2 aligns within <=1 frame of true_step_frame
    assert v2_cross - old_cross == expected_t0
    assert abs(v2_cross - true_step_frame) <= 1
    assert abs(v2_adapt_cross - true_step_frame) <= 1
    assert true_step_frame - old_cross >= 2


def test_f0_st_v2_adaptive_bounds_suppress_synthetic_octave_jump():
    """2-pass speaker-adaptive bounds `[max(65, 0.55*m), min(400, 2.0*m)]` suppress
    a synthetic pitch-halving (subharmonic) octave jump on a ~180 Hz speaker."""
    sr = V2.SR
    # 1.0s steady speaker around 180 Hz + 0.25s corrupted by a strong 90 Hz octave-down
    # subharmonic + 0.5s back at 180 Hz (overall median stays ~180 Hz -> pass2 floor = 99 Hz > 90 Hz)
    part1 = _synth_harmonic_segment(180.0, 0.90, sr=sr, amp=0.3)
    part_glitch = _synth_harmonic_segment(90.0, 0.24, sr=sr, amp=0.3)
    part2 = _synth_harmonic_segment(185.0, 0.70, sr=sr, amp=0.3)
    y = np.concatenate([part1, part_glitch, part2])

    hz_fixed = V2.f0_hz_v2(y, adaptive=False)
    hz_adapt = V2.f0_hz_v2(y, adaptive=True)
    st_fixed = V2.f0_st_v2(y, adaptive=False)
    st_adapt = V2.f0_st_v2(y, adaptive=True)

    # Pass-1 fixed [65, 400] tracks the 90 Hz octave drop (~ -12 st)
    fixed_valid = hz_fixed[np.isfinite(hz_fixed)]
    adapt_valid = hz_adapt[np.isfinite(hz_adapt)]
    assert np.min(fixed_valid) < 100.0
    assert np.min(st_fixed[np.isfinite(st_fixed)]) < -9.0

    # Pass-2 adaptive floor is ~0.55 * 180 = 99 Hz -> completely eliminates <95 Hz octave halving
    assert np.min(adapt_valid) >= 98.0
    fixed_range = float(np.percentile(st_fixed[np.isfinite(st_fixed)], 95) - np.percentile(st_fixed[np.isfinite(st_fixed)], 5))
    adapt_range = float(np.percentile(st_adapt[np.isfinite(st_adapt)], 95) - np.percentile(st_adapt[np.isfinite(st_adapt)], 5))
    assert fixed_range > 10.0
    assert adapt_range < 3.0


def test_f0_st_v2_handles_short_and_silent_audio():
    silent = np.zeros(16000, dtype=np.float32)
    short = np.zeros(100, dtype=np.float32)
    assert np.all(np.isnan(V2.f0_st_v2(silent)))
    assert np.all(np.isnan(V2.f0_st_v2(short)))
    t4 = V2.tier4_guardrail(silent)
    assert t4["tier4_pass_count"] == 0
    assert t4["tier4_all_pass"] is False


# ---------------------------------------------------------------------------
# 2. 2-class H/L, transition metrics, and paired scoring
# ---------------------------------------------------------------------------
def test_tone_bacc_2class_and_transition_metrics():
    gold = np.array([3.0, -2.5, 2.0, 0.2, -3.0, 2.5, -2.0], dtype=float)
    pred_exact = gold.copy()
    pred_inv = -gold.copy()
    pred_flat = np.zeros_like(gold)

    # 2-class H/L with 0.0 st threshold
    assert V2.tone_bacc_2class(gold, pred_exact, deadband_st=0.0) == 1.0
    assert V2.tone_bacc_2class(gold, pred_inv, deadband_st=0.0) == 0.0
    assert abs(V2.tone_bacc_2class(gold, pred_flat, deadband_st=0.0) - 0.5) < 1e-9

    # With 0.5 st deadband, the 0.2 st unit abstains; flipping it does not penalize score
    pred_flip_mid = gold.copy()
    pred_flip_mid[3] = -0.4
    assert V2.tone_bacc_2class(gold, pred_flip_mid, deadband_st=0.0) < 1.0
    assert V2.tone_bacc_2class(gold, pred_flip_mid, deadband_st=0.5) == 1.0

    # Transition metrics: ΔF0_i = F0_{i+1} - F0_i
    tm_exact = V2.transition_metrics(gold, pred_exact, big_step_st=1.5)
    assert tm_exact["n_transitions"] == len(gold) - 1
    assert tm_exact["n_big_transitions"] == 6
    assert abs(tm_exact["trans_r"] - 1.0) < 1e-9
    assert tm_exact["big_sign_acc"] == 1.0

    tm_inv = V2.transition_metrics(gold, pred_inv, big_step_st=1.5)
    assert abs(tm_inv["trans_r"] + 1.0) < 1e-9
    assert tm_inv["big_sign_acc"] == 0.0

    tm_flat = V2.transition_metrics(gold, pred_flat, big_step_st=1.5)
    assert math.isnan(tm_flat["trans_r"])
    assert tm_flat["big_sign_acc"] == 0.0

    # Handles NaN gaps cleanly over aligned valid units
    gold_nan = np.array([3.0, np.nan, -2.5, 2.5, -2.0], dtype=float)
    pred_nan = np.array([2.8, 0.0, -2.2, 2.2, -1.8], dtype=float)
    tm_nan = V2.transition_metrics(gold_nan, pred_nan, big_step_st=1.5)
    assert tm_nan["n_transitions"] == 3
    assert tm_nan["trans_r"] > 0.99
    assert tm_nan["big_sign_acc"] == 1.0


def test_score_pair_v2_matches_locked_and_separates_contours():
    pattern = [215.0, 130.0, 210.0, 128.0, 205.0, 125.0, 200.0, 122.0]
    inverted = [130.0, 215.0, 128.0, 210.0, 125.0, 205.0, 122.0, 200.0]
    flat = [160.0] * len(pattern)

    yr = G.load_audio(_synth_tonal_utterance(pattern), 16000)
    yc_same = G.load_audio(_synth_tonal_utterance(pattern), 16000)
    yc_inv = G.load_audio(_synth_tonal_utterance(inverted), 16000)
    yc_flat = G.load_audio(_synth_tonal_utterance(flat), 16000)

    s_same = V2.score_pair_v2(yr, yc_same)
    s_inv = V2.score_pair_v2(yr, yc_inv)
    s_flat = V2.score_pair_v2(yr, yc_flat)

    # Locked fields must match stage3_eval_gate.score_pair bit-for-bit
    locked_ref = G.score_pair(yr, yc_same)
    assert s_same["locked_tone_bacc"] == locked_ref["tone_bacc"]
    assert s_same["locked_unit_r"] == locked_ref["unit_r"]
    assert s_same["locked_frame_r"] == locked_ref["frame_r"]

    # Identical contour scores ~1.0 across all v2 metrics
    assert s_same["n_units"] >= 6
    assert s_same["tone_bacc_2class"] == 1.0
    assert s_same["v2_tone_bacc_3class"] == 1.0
    assert s_same["unit_r"] > 0.99
    assert s_same["frame_r"] > 0.99
    assert s_same["trans_r"] > 0.99
    assert s_same["big_sign_acc"] == 1.0

    # Inverted contour flips signs cleanly
    assert s_inv["tone_bacc_2class"] <= 0.1
    assert s_inv["unit_r"] < -0.7
    assert s_inv["trans_r"] < -0.7
    assert s_inv["big_sign_acc"] <= 0.1

    # Flat contour collapses 2-class accuracy toward 0.5 and drops unit_r/big_sign
    assert s_flat["tone_bacc_2class"] <= 0.6
    assert s_flat["big_sign_acc"] < 0.7 or math.isnan(s_flat["big_sign_acc"])


# ---------------------------------------------------------------------------
# 3. Tier-4 Reference-Free Voice & Prosody Guardrail
# ---------------------------------------------------------------------------
def test_tier4_guardrail_discriminates_all_five_axes():
    rng = np.random.default_rng(42)

    # Clean, well-modulated utterance (~5 nuclei/s, ~12 st range)
    pattern = [220.0, 145.0, 210.0, 140.0, 230.0, 135.0, 200.0, 145.0, 225.0, 138.0]
    y_clean = G.load_audio(_synth_tonal_utterance(pattern, syl_dur=0.14, gap=0.05), 16000)
    m_clean = V2.tier4_guardrail(y_clean)

    # Fast / rushed utterance (shorter syllables & gaps -> higher artic_rate_nuclei_s)
    y_fast = G.load_audio(_synth_tonal_utterance(pattern * 2, syl_dur=0.095, gap=0.025), 16000)
    m_fast = V2.tier4_guardrail(y_fast)
    assert m_fast["artic_rate_nuclei_s"] > m_clean["artic_rate_nuclei_s"] + 1.0

    # Noisy utterance -> much lower HNR than clean harmonic utterance
    noise = rng.normal(0.0, 0.06, size=len(y_clean)).astype(np.float32)
    y_noisy = y_clean + noise
    m_noisy = V2.tier4_guardrail(y_noisy)
    assert m_clean["hnr_db"] >= 13.0 and m_clean["pass_hnr_db"] is True
    assert m_noisy["hnr_db"] < m_clean["hnr_db"] - 5.0

    # Pitch-glitch utterance (rapid >5 st jumps every 20 ms) vs smooth utterance
    sr = V2.SR
    n = int(1.2 * sr)
    t_frames = np.arange(n) // int(0.03 * sr)
    f0_glitch = np.where(t_frames % 2 == 0, 150.0, 250.0)
    y_glitch = _synth_harmonic_segment(f0_glitch, 1.2, sr=sr, amp=0.25)
    y_smooth = _synth_harmonic_segment(180.0, 1.2, sr=sr, amp=0.25)
    m_glitch = V2.tier4_guardrail(y_glitch, adaptive=False)
    m_smooth = V2.tier4_guardrail(y_smooth, adaptive=False)
    assert m_smooth["pitch_glitch_rate"] <= 0.004
    assert m_smooth["pass_pitch_glitch_rate"] is True
    assert m_glitch["pitch_glitch_rate"] > 0.05
    assert m_glitch["pass_pitch_glitch_rate"] is False

    # Muffled (low-pass filtered) vs bright spectrum -> steeper negative spectral_slope_db_khz
    b_lp, a_lp = butter(4, 900.0 / (sr / 2.0), btype="low")
    y_muffled = filtfilt(b_lp, a_lp, y_clean.astype(np.float64)).astype(np.float32)
    m_muffled = V2.tier4_guardrail(y_muffled)
    assert m_muffled["spectral_slope_db_khz"] < m_clean["spectral_slope_db_khz"] - 3.0

    # Active RMS tracks loudness scaling accurately (~6 dB for 2x amplitude)
    m_half = V2.tier4_guardrail(0.5 * y_clean)
    assert abs((m_clean["active_rms_dbfs"] - m_half["active_rms_dbfs"]) - 6.02) < 0.3


def test_evaluate_tier4_flags_corridor_boundaries():
    all_good = {
        "artic_rate_nuclei_s": 4.9,
        "rf_range_st": 13.0,
        "rf_resid_sd": 3.8,
        "hnr_db": 14.5,
        "pitch_glitch_rate": 0.002,
        "spectral_slope_db_khz": -6.1,
    }
    res = V2.evaluate_tier4_flags(all_good)
    assert res["tier4_pass_count"] == 6
    assert res["tier4_total_checks"] == 6
    assert res["tier4_all_pass"] is True

    # Break each axis one by one
    bad_cases = [
        ("artic_rate_nuclei_s", 6.3, "pass_artic_rate"),
        ("rf_range_st", 8.5, "pass_rf_range_st"),
        ("rf_resid_sd", 5.2, "pass_rf_resid_sd"),
        ("hnr_db", 11.8, "pass_hnr_db"),
        ("pitch_glitch_rate", 0.009, "pass_pitch_glitch_rate"),
        ("spectral_slope_db_khz", -9.2, "pass_spectral_slope"),
        ("hnr_db", float("nan"), "pass_hnr_db"),
    ]
    for key, val, flag in bad_cases:
        cand = dict(all_good)
        cand[key] = val
        r = V2.evaluate_tier4_flags(cand)
        assert r[flag] is False
        assert r["tier4_pass_count"] == 5
        assert r["tier4_all_pass"] is False


# ---------------------------------------------------------------------------
# 4. Audited Eval-30 Slices & Aggregation
# ---------------------------------------------------------------------------
def test_audited_slices_and_aggregation():
    sents = G.load_sentences(V2.DEFAULT_SENTENCES)
    ks_from_json = tuple(sorted(int(s["k"]) for s in sents))

    assert V2.LOCKED_30_KS == ks_from_json
    assert len(V2.LOCKED_30_KS) == 30
    assert V2.FANTE_KS == frozenset({11, 27, 96, 137, 138, 159})
    assert V2.FLAT_SPEAKER_KS == frozenset({45, 58, 124, 153, 171, 211})
    assert len(V2.ASANTE_24_KS) == 24
    assert set(V2.ASANTE_24_KS).isdisjoint(V2.FANTE_KS)
    assert len(V2.ASANTE_CLEAN_18_KS) == 18
    assert set(V2.ASANTE_CLEAN_18_KS).isdisjoint(V2.FANTE_KS | V2.FLAT_SPEAKER_KS)
    assert len(V2.ASANTE_NORMAL_9_KS) == 9
    assert set(V2.ASANTE_NORMAL_9_KS).issubset(set(V2.ASANTE_CLEAN_18_KS))
    assert V2.STRICT_CLEAN_4_KS == (100, 102, 106, 182)
    assert set(V2.STRICT_CLEAN_4_KS).issubset(set(V2.ASANTE_NORMAL_9_KS))
    assert V2.CLEAN_EAR_TEST_KS == [100, 102, 106, 172, 182, 189]
    assert set(V2.CLEAN_EAR_TEST_KS).issubset(set(V2.ASANTE_CLEAN_18_KS))

    # Build a synthetic 30-row DataFrame with distinct per-subset metric values
    rows = []
    for k in V2.LOCKED_30_KS:
        if k in V2.FANTE_KS:
            b2, ur = 0.40, 0.10
        elif k in V2.FLAT_SPEAKER_KS:
            b2, ur = 0.50, 0.20
        elif k in V2.STRICT_CLEAN_4_KS:
            b2, ur = 0.90, 0.80
        elif k in V2.ASANTE_NORMAL_9_KS:
            b2, ur = 0.80, 0.70
        else:
            b2, ur = 0.70, 0.60
        rows.append(
            {
                "k": k,
                "error": "",
                "locked_tone_bacc": b2 - 0.1,
                "v2_tone_bacc_3class": b2 - 0.05,
                "tone_bacc_2class": b2,
                "unit_r": ur,
                "frame_r": ur,
                "coverage": 0.8,
                "trans_r": ur,
                "big_sign_acc": b2,
                "artic_rate_nuclei_s": 4.9,
                "rf_range_st": 13.0,
                "rf_resid_sd": 3.8,
                "hnr_db": 14.0,
                "pitch_glitch_rate": 0.002,
                "spectral_slope_db_khz": -6.0,
                "active_rms_dbfs": -22.0,
                "tier4_pass_count": 6,
                "tier4_all_pass": True,
            }
        )
    df = pd.DataFrame(rows)
    slices = V2.summarize_slices(df)

    assert slices["locked_30"]["n_ok"] == 30
    assert slices["asante_24"]["n_ok"] == 24
    assert slices["asante_clean_18"]["n_ok"] == 18
    assert slices["asante_normal_9"]["n_ok"] == 9
    assert slices["strict_clean_4"]["n_ok"] == 4
    assert slices["clean_ear_6"]["n_ok"] == 6

    # Monotonic rise as contaminated slices are removed
    assert slices["strict_clean_4"]["tone_bacc_2class_mean"] == pytest.approx(0.90)
    assert slices["asante_normal_9"]["tone_bacc_2class_mean"] == pytest.approx((4 * 0.90 + 5 * 0.80) / 9.0)
    assert slices["asante_clean_18"]["tone_bacc_2class_mean"] > slices["asante_24"]["tone_bacc_2class_mean"]
    assert slices["asante_24"]["tone_bacc_2class_mean"] > slices["locked_30"]["tone_bacc_2class_mean"]
    assert slices["strict_clean_4"]["tier4_on_means"]["tier4_all_pass"] is True


# ---------------------------------------------------------------------------
# 5. End-to-End CLI Tests (Paired Mode & Reference-Free-Only Mode)
# ---------------------------------------------------------------------------
def test_cli_paired_and_reference_free_modes():
    pattern = [215.0, 130.0, 210.0, 128.0, 205.0, 125.0, 200.0, 122.0]
    wav = _synth_tonal_utterance(pattern, sr=24000)

    # Use a 6-clip subset spanning Fante (137), flat (153), and clean ear clips (100, 102, 106, 172)
    sents = [
        {"k": 100, "row": 1, "id": "s_100", "text": "Clean 100."},
        {"k": 102, "row": 2, "id": "s_102", "text": "Clean 102."},
        {"k": 106, "row": 3, "id": "s_106", "text": "Clean 106."},
        {"k": 137, "row": 4, "id": "s_137", "text": "Fante 137."},
        {"k": 153, "row": 5, "id": "s_153", "text": "Flat 153."},
        {"k": 172, "row": 6, "id": "s_172", "text": "Clean 172."},
    ]

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path = root / "eval_6.json"
        sents_path.write_text(json.dumps(sents), encoding="utf-8")

        ref_dir = root / "ref"
        cand_dir = root / "cand"
        ref_dir.mkdir()
        cand_dir.mkdir()
        for s in sents:
            sf.write(ref_dir / f"{s['k']:03d}.wav", wav, 24000)
            sf.write(cand_dir / f"{s['k']:03d}.wav", wav, 24000)

        base_csv = root / "baseline.csv"
        pd.DataFrame([{"set": "f5v2_ref_bible", "k": s["k"], "tone_bacc": 0.50} for s in sents]).to_csv(
            base_csv, index=False
        )

        # 1) Paired CLI mode + clean ear export
        out_paired = root / "out_paired"
        ear_out = root / "clean_ear"
        rc = V2.main(
            [
                "--cand-dir", str(cand_dir),
                "--ref-dir", str(ref_dir),
                "--out", str(out_paired),
                "--sentences", str(sents_path),
                "--baseline-csv", str(base_csv),
                "--set-name", "unit_test_paired",
                "--workers", "1",
                "--export-clean-ear-dir", str(ear_out),
            ]
        )
        assert rc == 0
        summary = json.loads((out_paired / "eval_v2_summary.json").read_text(encoding="utf-8"))
        df = pd.read_csv(out_paired / "eval_v2_per_clip.csv")
        md = (out_paired / "eval_v2_summary.md").read_text(encoding="utf-8")

        assert len(df) == 6
        assert summary["mode"] == "paired"
        assert summary["overall"]["tone_bacc_2class_mean"] == pytest.approx(1.0)
        assert summary["overall"]["locked_tone_bacc_mean"] == pytest.approx(1.0)
        assert summary["overall"]["trans_r_mean"] > 0.99
        assert summary["overall"]["big_sign_acc_mean"] == pytest.approx(1.0)
        assert summary["slices"]["asante_clean_18"]["n_ok"] == 4  # 100, 102, 106, 172
        assert summary["slices"]["strict_clean_4"]["n_ok"] == 3   # 100, 102, 106
        assert summary["clean_ear_export"]["missing"] == [182, 189]
        for k in (100, 102, 106, 172):
            assert (ear_out / f"{k}_unit_test_paired.wav").exists()
        assert "Tier-4 Reference-Free Voice & Prosody Guardrail" in md

        # 2) Reference-free-only mode on arbitrary prompt WAVs (no matching eval_sentences_30 IDs)
        prompt_dir = root / "prompts"
        prompt_dir.mkdir()
        sf.write(prompt_dir / "waxal_s4_ref.wav", wav, 24000)
        sf.write(prompt_dir / "kumawood_0043.wav", wav, 24000)
        out_rf = root / "out_rf"
        rc_rf = V2.main(
            [
                "--cand-dir", str(prompt_dir),
                "--reference-free-only",
                "--out", str(out_rf),
                "--set-name", "prompt_screening",
                "--workers", "1",
            ]
        )
        assert rc_rf == 0
        rf_summary = json.loads((out_rf / "eval_v2_summary.json").read_text(encoding="utf-8"))
        rf_df = pd.read_csv(out_rf / "eval_v2_per_clip.csv")
        assert rf_summary["mode"] == "reference_free_only"
        assert rf_summary["discovery_mode"] == "glob_wav"
        assert len(rf_df) == 2
        assert set(rf_df["id"]) == {"waxal_s4_ref", "kumawood_0043"}
        assert "hnr_db" in rf_df.columns and "tier4_pass_count" in rf_df.columns

        # 3) Reference-free-only mode on a multi-run ear-test folder (multiple files sharing k prefix)
        multi_dir = root / "multi_ear"
        multi_dir.mkdir()
        sf.write(multi_dir / "137_run_a.wav", wav, 24000)
        sf.write(multi_dir / "137_run_b.wav", wav, 24000)
        sf.write(multi_dir / "172_run_a.wav", wav, 24000)
        out_multi = root / "out_multi"
        rc_multi = V2.main(
            [
                "--cand-dir", str(multi_dir),
                "--reference-free-only",
                "--out", str(out_multi),
                "--set-name", "multi_ear_screen",
                "--workers", "1",
            ]
        )
        assert rc_multi == 0
        multi_df = pd.read_csv(out_multi / "eval_v2_per_clip.csv")
        assert len(multi_df) == 3
        assert set(multi_df["id"]) == {"137_run_a", "137_run_b", "172_run_a"}


# ---------------------------------------------------------------------------
# 6. Minimal-Pairs 40 JSON Schema & Linguistic Integrity Validation
# ---------------------------------------------------------------------------
def test_minimal_pairs_40_json_schema_and_symmetry():
    path = V2.DEFAULT_MINIMAL_PAIRS
    assert path.exists(), f"Missing minimal pairs suite: {path}"
    items = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(items, list)
    assert len(items) == 40

    allowed_categories = {
        "lexical_minimal_pair",
        "grammatical_aspect",
        "negation_polarity",
        "downstep_terracing",
    }
    required_str_fields = (
        "id",
        "pair_group",
        "category",
        "twi_text",
        "english_gloss",
        "target_word",
        "expected_tone_pattern",
        "contrast_partner_id",
    )

    by_id: dict[str, dict] = {}
    for item in items:
        assert isinstance(item, dict)
        for field in required_str_fields:
            assert field in item and isinstance(item[field], str) and item[field].strip(), (
                f"Missing/empty field {field!r} in item {item.get('id')}"
            )
        assert item["category"] in allowed_categories
        assert item.get("needs_native_check") is True, f"needs_native_check must be True on {item['id']}"
        # Target word/phrase must appear in twi_text (case-insensitive)
        assert item["target_word"].lower() in item["twi_text"].lower(), (
            f"target_word {item['target_word']!r} not found in twi_text {item['twi_text']!r}"
        )
        assert item["id"] not in by_id, f"Duplicate id: {item['id']}"
        by_id[item["id"]] = item

    # All 4 categories must be populated
    seen_cats = {it["category"] for it in items}
    assert seen_cats == allowed_categories

    # Symmetric 1-to-1 contrast pairing with distinct tone patterns within each pair
    group_counts: dict[str, int] = {}
    for it in items:
        pid = it["contrast_partner_id"]
        assert pid != it["id"], f"Item {it['id']} cannot pair with itself"
        assert pid in by_id, f"Missing contrast_partner_id {pid!r} for {it['id']}"
        partner = by_id[pid]
        assert partner["contrast_partner_id"] == it["id"], (
            f"Asymmetric pairing: {it['id']} -> {pid} -> {partner['contrast_partner_id']}"
        )
        assert partner["pair_group"] == it["pair_group"]
        assert partner["category"] == it["category"]
        assert partner["expected_tone_pattern"] != it["expected_tone_pattern"], (
            f"Pair {it['pair_group']} has identical tone patterns!"
        )
        group_counts[it["pair_group"]] = group_counts.get(it["pair_group"], 0) + 1

    assert len(group_counts) == 20
    assert all(c == 2 for c in group_counts.values())

    # Classic Akan tonal contrasts covered (papa HH/LL/LH, bɔ, da, ba, tɔ, kɔkɔɔ, nsuo)
    papa_patterns = {it["expected_tone_pattern"] for it in items if it["target_word"].lower() == "papa"}
    assert {"H.H", "L.L", "L.H"}.issubset(papa_patterns)
    all_targets = {it["target_word"].lower() for it in items}
    for kw in ("papa", "bɔ", "da", "ba", "tɔ", "kɔkɔɔ"):
        assert kw in all_targets, f"Expected classic Akan target word {kw!r} in minimal_pairs_40.json"
    assert any("nsuo" in it["twi_text"].lower() and it["target_word"].lower() == "da" for it in items)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
