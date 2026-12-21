"""Unit tests for Stage 3 tone-gate evaluator (scripts/stage3_eval_gate.py) and
Stage 3 Colab notebook validation (stage3_voice_round1_colab.ipynb).
Run: python -m pytest tests/test_stage3_eval_gate.py"""
from __future__ import annotations

import ast
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import stage3_eval_gate as G  # noqa: E402


def _synth_tonal_utterance(f0_targets_hz: list[float], sr: int = 16000, syl_dur: float = 0.18, gap: float = 0.06) -> np.ndarray:
    """Create a voiced harmonic multi-syllable waveform with distinct per-syllable vowel
    timbres (so MFCC DTW aligns syllable i -> i) and controlled per-syllable F0 targets."""
    # Distinct harmonic tilt profiles per syllable position (mimics different vowel formants)
    formant_centers = [600.0, 1400.0, 2400.0, 900.0, 1900.0, 2900.0, 700.0, 1600.0, 2600.0]
    chunks = [np.zeros(int(0.05 * sr), dtype=np.float32)]
    for idx, f0 in enumerate(f0_targets_hz):
        n = int(syl_dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        fc = formant_centers[idx % len(formant_centers)]
        sig = np.zeros(n, dtype=np.float64)
        for h in range(1, 15):
            freq = f0 * h
            if freq >= sr / 2 - 200:
                break
            gain = 0.3 / h + np.exp(-0.5 * ((freq - fc) / 220.0) ** 2)
            sig += gain * np.sin(2.0 * np.pi * freq * t)
        sig /= np.max(np.abs(sig)) + 1e-8
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.5
        chunks.append((0.25 * sig * env).astype(np.float32))
        chunks.append(np.zeros(int(gap * sr), dtype=np.float32))
    return np.concatenate(chunks)


def test_committed_eval30_and_baseline_consistency():
    sents = G.load_sentences(G.DEFAULT_SENTENCES)
    assert len(sents) == 30
    ks = sorted(int(s["k"]) for s in sents)
    assert len(set(ks)) == 30

    base_bible = G.load_baseline_scores(G.DEFAULT_BASELINE_CSV, "f5v2_ref_bible")
    assert len(base_bible) == 30
    assert sorted(base_bible.keys()) == ks
    assert abs(np.mean(list(base_bible.values())) - 0.518246) < 1e-4

    base_s4 = G.load_baseline_scores(G.DEFAULT_BASELINE_CSV, "f5v2_ref_waxal_s4")
    assert len(base_s4) == 30
    assert sorted(base_s4.keys()) == ks
    assert abs(np.mean(list(base_s4.values())) - 0.498659) < 1e-4


def test_dundun_labels_and_balanced_acc():
    times = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    # Clear H / M / L semitone pattern with mild declination (-0.5 st/s)
    vals = np.array([3.0, 0.0, -3.0, 2.5, -0.5, -3.5])
    res, labs = G.dundun_labels(vals, times)
    assert labs == ["H", "M", "L", "H", "M", "L"]
    assert G.balanced_acc(labs, labs) == 1.0
    # Flat predictions ("M" everywhere) score 1/3 balanced accuracy
    assert abs(G.balanced_acc(labs, ["M"] * len(labs)) - 1.0 / 3.0) < 1e-9
    # Abstentions are excluded from per-class recall
    assert G.balanced_acc(["H", "M", "L"], ["H", None, "L"]) == 1.0


def test_score_pair_separates_identical_monotone_and_inverted():
    pattern = [210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0]
    inverted = [115.0, 155.0, 210.0, 112.0, 150.0, 205.0, 110.0, 150.0, 200.0]
    flat = [150.0] * len(pattern)

    yr = G.load_audio(_synth_tonal_utterance(pattern), 16000)
    yc_same = G.load_audio(_synth_tonal_utterance(pattern), 16000)
    yc_flat = G.load_audio(_synth_tonal_utterance(flat), 16000)
    yc_inv = G.load_audio(_synth_tonal_utterance(inverted), 16000)

    s_same = G.score_pair(yr, yc_same)
    s_flat = G.score_pair(yr, yc_flat)
    s_inv = G.score_pair(yr, yc_inv)

    assert s_same["n_units"] >= 6
    assert s_same["tone_bacc"] == 1.0
    assert s_same["unit_r"] > 0.99
    assert s_flat["tone_bacc"] < 0.45
    assert s_inv["tone_bacc"] < 0.45 and s_inv["unit_r"] < -0.5


def test_evaluate_gate_exact_stage3_criteria():
    base = G.load_baseline_scores(G.DEFAULT_BASELINE_CSV, "f5v2_ref_bible")
    ks = sorted(base)

    # 1. PASS: mean >= 0.60 AND paired Wilcoxon p < 0.05 AND complete
    cand_pass = {k: min(1.0, base[k] + 0.12) for k in ks}
    r_pass = G.evaluate_gate(cand_pass, base, expected_n=30)
    assert r_pass["gate"]["passed"] is True
    assert r_pass["gate"]["verdict"] == "PASS"
    assert r_pass["candidate"]["tone_bacc_mean"] >= 0.60
    assert r_pass["paired"]["wilcoxon_p"] < 0.05

    # 2. FAIL: statistically significant improvement (p < 0.05), but mean < 0.60
    cand_low = {k: base[k] + 0.04 for k in ks}
    r_low = G.evaluate_gate(cand_low, base, expected_n=30)
    assert r_low["gate"]["passed_wilcoxon"] is True
    assert r_low["gate"]["passed_tone_bacc"] is False
    assert r_low["gate"]["passed"] is False
    assert r_low["gate"]["verdict"] == "FAIL"

    # 3. FAIL: mean >= 0.60, but paired Wilcoxon p >= 0.05 (gains concentrated in 10 clips, 20 regress slightly)
    cand_noisy = {}
    for i, k in enumerate(ks):
        cand_noisy[k] = min(1.0, max(0.0, base[k] + (0.37 if i < 10 else -0.05)))
    r_noisy = G.evaluate_gate(cand_noisy, base, expected_n=30)
    assert r_noisy["candidate"]["tone_bacc_mean"] >= 0.60
    assert r_noisy["paired"]["wilcoxon_p"] >= 0.05
    assert r_noisy["gate"]["passed"] is False

    # 4. FAIL: zero-diff (identical to baseline) handled gracefully without Wilcoxon crash
    r_same = G.evaluate_gate(dict(base), base, expected_n=30)
    assert r_same["paired"]["wilcoxon_p"] == 1.0
    assert r_same["gate"]["passed"] is False

    # 5. FAIL: regression (significantly worse than baseline)
    cand_worse = {k: max(0.0, base[k] - 0.15) for k in ks}
    r_worse = G.evaluate_gate(cand_worse, base, expected_n=30)
    assert r_worse["gate"]["passed_direction"] is False
    assert r_worse["gate"]["passed"] is False

    # 6. FAIL: incomplete (29/30 clips, 1 missing) must NOT pass even with high mean & low p
    cand_inc = {k: min(1.0, base[k] + 0.25) for k in ks[:-1]}
    r_inc = G.evaluate_gate(cand_inc, base, expected_n=30, n_missing=1)
    assert r_inc["gate"]["complete"] is False
    assert r_inc["gate"]["passed"] is False


def test_stage3_eval_gate_cli_end_to_end():
    pattern = [210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0]
    wav_real = _synth_tonal_utterance(pattern, sr=24000)

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents = [{"k": i, "row": i, "id": f"clip_{i}", "text": f"Sentence {i}."} for i in range(1, 7)]
        sents_path = root / "eval_6.json"
        sents_path.write_text(json.dumps(sents), encoding="utf-8")

        real_dir = root / "real"
        cand_dir = root / "cand"
        real_dir.mkdir()
        cand_dir.mkdir()
        for s in sents:
            k = s["k"]
            sf.write(real_dir / f"{k:03d}.wav", wav_real, 24000)
            sf.write(cand_dir / f"{k:03d}.wav", wav_real, 24000)

        base_csv = root / "baseline.csv"
        pd.DataFrame([{"set": "f5v2_ref_bible", "k": s["k"], "tone_bacc": 0.50} for s in sents]).to_csv(
            base_csv, index=False
        )

        out_dir = root / "out"
        rc = G.main([
            "--cand-dir", str(cand_dir),
            "--out", str(out_dir),
            "--sentences", str(sents_path),
            "--baseline-csv", str(base_csv),
            "--baseline-set", "f5v2_ref_bible",
            "--real-dir", str(real_dir),
            "--workers", "1",
        ])
        assert rc == 0
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        df = pd.read_csv(out_dir / "per_clip_scores.csv")
        assert len(df) == 6
        assert summary["gate"]["passed"] is True
        assert summary["gate"]["verdict"] == "PASS"
        assert summary["candidate"]["tone_bacc_mean"] == 1.0
        assert summary["paired"]["wilcoxon_p"] < 0.05


def test_stage3_colab_notebook_json_ast_and_contract():
    nb_path = REPO_ROOT / "stage3_voice_round1_colab.ipynb"
    assert nb_path.exists(), "stage3_voice_round1_colab.ipynb missing at repo root"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "A100"

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8  # settings + 7 steps

    all_code = []
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        # Every code cell must be valid Python (no bare shell magics).
        ast.parse(src, filename=f"stage3_voice_round1_colab.ipynb:cell_{i}")
        all_code.append(src)
    joined = "\n".join(all_code)

    # Execute pure Settings cell to verify resolved Drive paths & defaults.
    settings_ns: dict = {}
    exec(all_code[0], settings_ns)
    assert settings_ns["CKPT_DRIVE_DIR"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/round1/checkpoints"
    assert settings_ns["EVAL_DRIVE_DIR"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/round1/eval"
    assert settings_ns["CU_CAP"] == 40.0
    assert settings_ns["PROBE_UPDATES"] == 50
    assert settings_ns["DROP_FANTE"] is True
    assert settings_ns["INCLUDE_BIBLETTS"] is False
    assert settings_ns["EVAL_SPEED"] == 1.0

    # Verify all required Stage 3 notebook contracts are wired in.
    for token in (
        "nvidia-smi",
        "drive.mount",
        "hf_token.txt",
        "userdata",
        "f5-tts",
        "praat-parselmouth",
        "scipy",
        "librosa",
        "datasets",
        "pyarrow",
        "soundfile",
        "model_backup_a.pt",
        "waxal_aka_asr",
        "waxal_twi",
        "--probe-updates",
        "--cu-cap",
        "--init-ckpt",
        "--resume",
        "CKPT_DRIVE_DIR",
        "EVAL_DRIVE_DIR",
        "stage3_eval_gate.py",
        "f5v2_ref_bible",
        "waxal_s4",
    ):
        assert token in joined, f"Missing expected contract token in notebook: {token!r}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
