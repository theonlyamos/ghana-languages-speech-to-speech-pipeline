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


def test_eval_gate_sidebar_griot_asr_ear_test_and_f5_model_reuse():
    tonal_pattern = [210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0]
    flat_pattern = [150.0] * len(tonal_pattern)
    wav_tonal = _synth_tonal_utterance(tonal_pattern, sr=24000)
    wav_flat = _synth_tonal_utterance(flat_pattern, sr=24000)

    sents = [
        {"k": 137, "row": 1, "id": "c_137", "text": "Nsuo da hɔ."},
        {"k": 153, "row": 2, "id": "c_153", "text": "Aboduaba, ahwehwɛ."},
        {"k": 172, "row": 3, "id": "c_172", "text": "Maamefoɔ bi gyina afuom."},
        {"k": 211, "row": 4, "id": "c_211", "text": "Mmayewa a wɔnam ha yi."},
        {"k": 1, "row": 5, "id": "c_001", "text": "Lɔɔre nam kwan so."},
        {"k": 41, "row": 6, "id": "c_041", "text": "Nnipa nnan gyina hɔ."},
    ]

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path = root / "eval_6.json"
        sents_path.write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")

        real_dir = root / "real"
        real_dir.mkdir()
        for s in sents:
            sf.write(real_dir / f"{s['k']:03d}.wav", wav_flat if s["k"] == 153 else wav_tonal, 24000)

        ref_wav = root / "ref.wav"
        sf.write(ref_wav, wav_tonal, 24000)

        # Dual-baseline CSV (f5v2_ref_bible + f5v2_ref_waxal_s4)
        base_rows = []
        for s in sents:
            base_rows.append({"set": "f5v2_ref_bible", "k": s["k"], "tone_bacc": 0.50})
            base_rows.append({"set": "f5v2_ref_waxal_s4", "k": s["k"], "tone_bacc": 0.48})
        base_csv = root / "baseline.csv"
        pd.DataFrame(base_rows).to_csv(base_csv, index=False)

        # Mock reusable F5 model passed via f5_model=
        synth_calls = []

        class MockF5:
            def synth(self, _ref_wav, _ref_rms, _ref_text, texts, **_kw):
                synth_calls.append(texts[0])
                return [wav_flat if "Aboduaba" in texts[0] else wav_tonal], {}

        cand_dir = root / "cand"
        meta = G.synthesize_eval_clips(
            sentences=sents,
            ckpt_path=root / "model_4000.pt",
            vocab_path=root / "vocab.txt",
            ref_wav_path=ref_wav,
            ref_text="Awurade yɛ me hwɛfoɔ.",
            out_wav_dir=cand_dir,
            device="cpu",
            use_ema=False,
            f5_model=MockF5(),
        )
        assert meta["use_ema"] is False
        assert len(synth_calls) == 1 + len(sents)  # 1 warmup + 6 clips

        ear_dir = root / "ear_test"
        summary = G.run_eval(
            sentences_path=sents_path,
            cand_dir=cand_dir,
            out_dir=root / "eval_out",
            baseline_csv=base_csv,
            baseline_set="f5v2_ref_bible",
            real_dir=real_dir,
            set_name="r2_u4000_raw_bible",
            workers=1,
            synth_meta=meta,
            run_griot_asr=True,
            asr_device="cpu",
            asr_transcribe_fn=lambda _w, sent: sent["text"].replace("ɛ", "ε"),
            ear_test_dir=ear_dir,
        )
        assert summary["synthesis"]["use_ema"] is False
        assert summary["candidate"]["tone_bacc_median"] == 1.0
        sb = summary["sidebar"]
        assert 153 in sb["trimmed_gold_L_ge_3"]["excluded_ks"]
        assert sb["trimmed_gold_L_ge_3"]["n"] == 5
        assert sb["vs_f5v2_ref_bible"]["paired"]["wilcoxon_p"] < 0.05
        assert sb["vs_f5v2_ref_waxal_s4"]["paired"]["wilcoxon_p"] < 0.05
        assert summary["asr_griot"]["cer_pct"] == 0.0
        assert summary["asr_griot"]["wer_pct"] == 0.0
        for k in (137, 153, 172, 211):
            assert (ear_dir / f"{k}_r2_u4000_raw_bible.wav").exists()


def test_checkpoint_sweep_dedup_selection_dual_ema_and_best_model_export():
    tonal_pattern = [210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0]
    flat_pattern = [150.0] * len(tonal_pattern)
    wav_tonal = _synth_tonal_utterance(tonal_pattern, sr=24000)
    wav_flat = _synth_tonal_utterance(flat_pattern, sr=24000)

    sents = [
        {"k": 137, "row": 1, "id": "c_137", "text": "Nsuo da hɔ."},
        {"k": 153, "row": 2, "id": "c_153", "text": "Aboduaba, ahwehwɛ."},
        {"k": 172, "row": 3, "id": "c_172", "text": "Maamefoɔ bi gyina afuom."},
        {"k": 211, "row": 4, "id": "c_211", "text": "Mmayewa a wɔnam ha yi."},
        {"k": 1, "row": 5, "id": "c_001", "text": "Lɔɔre nam kwan so."},
        {"k": 41, "row": 6, "id": "c_041", "text": "Nnipa nnan gyina hɔ."},
    ]

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ckpt_dir = root / "ckpts"
        ckpt_dir.mkdir()
        # 5 numbered checkpoints + model_last.pt sharing update=8000 with model_8000.pt
        for name, upd in (
            ("model_2000.pt", 2000),
            ("model_4000.pt", 4000),
            ("model_6000.pt", 6000),
            ("model_8000.pt", 8000),
            ("model_last.pt", 8000),
            (".backup_snapshot.pt", 9999),  # must be ignored!
        ):
            (ckpt_dir / name).write_text(json.dumps({"update": upd, "src": name}), encoding="utf-8")

        selected = G.discover_and_select_checkpoints(ckpt_dir, max_ckpts=4)
        assert [(c["name"], c["update"], c["tag"]) for c in selected] == [
            ("model_2000.pt", 2000, "u2000"),
            ("model_4000.pt", 4000, "u4000"),
            ("model_6000.pt", 6000, "u6000"),
            ("model_8000.pt", 8000, "u8000"),
        ]

        # Evenly spaced selection of 4 from 6 checkpoints always keeps earliest & latest
        (ckpt_dir / "model_10000.pt").write_text(json.dumps({"update": 10000}), encoding="utf-8")
        (ckpt_dir / "model_12000.pt").write_text(json.dumps({"update": 12000}), encoding="utf-8")
        sel4 = G.discover_and_select_checkpoints(ckpt_dir, max_ckpts=4)
        assert len(sel4) == 4
        assert sel4[0]["update"] == 2000 and sel4[-1]["update"] == 12000

        # Fallback to Drive model_backup_{a,b}.pt when local ckpt_dir is empty (skipping corrupt/truncated files)
        empty_local = root / "empty_ckpts"
        empty_local.mkdir()
        fb_dir = root / "drive_fb"
        fb_dir.mkdir()
        (fb_dir / "model_backup_a.pt").write_text(json.dumps({"update": 3000}), encoding="utf-8")
        (fb_dir / "model_backup_b.pt").write_bytes(b"PK\x03\x04truncated-dead-vm-file")
        sel_fb = G.discover_and_select_checkpoints(empty_local, fallback_ckpt_dir=fb_dir, max_ckpts=4)
        assert [(c["name"], c["update"]) for c in sel_fb] == [
            ("model_backup_a.pt", 3000),
        ]

        # Run full sweep on 2 checkpoints (2000, 8000) x {ema, raw} x {bible, waxal_s4} = 8 runs
        ckpt_dir_small = root / "ckpts_small"
        ckpt_dir_small.mkdir()
        (ckpt_dir_small / "model_4000.pt").write_text(json.dumps({"update": 4000}), encoding="utf-8")
        (ckpt_dir_small / "model_8000.pt").write_text(json.dumps({"update": 8000}), encoding="utf-8")
        (ckpt_dir_small / "model_last.pt").write_text(json.dumps({"update": 8000}), encoding="utf-8")
        vocab_p = ckpt_dir_small / "vocab.txt"
        vocab_p.write_text(" \na\n", encoding="utf-8")

        sents_path = root / "eval_6.json"
        sents_path.write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")
        real_dir = root / "real"
        real_dir.mkdir()
        for s in sents:
            sf.write(real_dir / f"{s['k']:03d}.wav", wav_tonal, 24000)

        base_csv = root / "baseline.csv"
        pd.DataFrame(
            [{"set": bset, "k": s["k"], "tone_bacc": 0.50 if bset == "f5v2_ref_bible" else 0.48}
             for bset in ("f5v2_ref_bible", "f5v2_ref_waxal_s4") for s in sents]
        ).to_csv(base_csv, index=False)

        bible_wav = root / "bible.wav"
        s4_wav = root / "waxal_s4.wav"
        sf.write(bible_wav, wav_tonal, 24000)
        sf.write(s4_wav, wav_tonal, 24000)

        loads: list[tuple[str, bool]] = []

        class MockSweepF5:
            def __init__(self, ckpt_name: str, use_ema: bool):
                self.ckpt_name = ckpt_name
                self.use_ema = use_ema

            def synth(self, _ref_wav, _ref_rms, _ref_text, texts, **_kw):
                # Make model_8000.pt + raw win (1.0 tone_bacc), all others flat (< 0.45)
                if self.ckpt_name == "model_8000.pt" and not self.use_ema:
                    return [wav_tonal], {}
                return [wav_flat], {}

        def mock_loader(ck_p: Path, _voc: Path, _dev: str, ue: bool):
            loads.append((ck_p.name, ue))
            return MockSweepF5(ck_p.name, ue)

        asr_calls = []

        def mock_asr(_w: np.ndarray, sent: dict) -> str:
            asr_calls.append(sent["k"])
            return sent["text"]

        out_dir = root / "sweep_out"
        best_ckpt_out = root / "saved_best" / "model_best.pt"
        sweep = G.run_checkpoint_sweep(
            ckpt_dir=ckpt_dir_small,
            vocab_path=vocab_p,
            out_dir=out_dir,
            refs={
                "bible": (bible_wav, "Awurade yɛ me hwɛfoɔ."),
                "waxal_s4": (s4_wav, "Wiem nsakraeɛ ho nkaebɔ."),
            },
            sentences_path=sents_path,
            baseline_csv=base_csv,
            real_dir=real_dir,
            max_ckpts=4,
            ema_modes=("ema", "raw"),
            device="cpu",
            workers=1,
            run_griot_asr=True,
            best_ckpt_out=best_ckpt_out,
            model_loader_fn=mock_loader,
            asr_transcribe_fn=mock_asr,
        )

        # Deduplicated to 2 ckpts (4000, 8000) -> 2*2=4 model loads for 8 total runs (loaded ONCE per (ckpt, use_ema)!)
        assert len(loads) == 4
        assert sweep["counts"]["total"] == 8
        assert len(sweep["checkpoints_selected"]) == 2
        assert sweep["best_overall"]["ckpt_name"] == "model_8000.pt"
        assert sweep["best_overall"]["use_ema"] is False
        assert sweep["best_bible"]["run_id"] == "r2_u8000_raw_bible"
        assert sweep["best_bible"]["gate_verdict"] == "PASS"
        assert sweep["best_waxal_s4"]["run_id"] == "r2_u8000_raw_waxal_s4"
        assert sweep["best_bible"]["cer_pct"] == 0.0

        # Outputs verified
        assert (out_dir / "sweep_summary.json").exists()
        md = (out_dir / "sweep_summary.md").read_text(encoding="utf-8")
        assert "r2_u8000_raw_bible" in md and "r2_u8000_raw_waxal_s4" in md
        assert len(list((out_dir / "best_bible" / "wavs").glob("*.wav"))) == 6
        assert (out_dir / "best_bible" / "summary.json").exists()
        assert (out_dir / "best_bible" / "per_clip_scores.csv").exists()
        assert len(list((out_dir / "best_waxal_s4" / "wavs").glob("*.wav"))) == 6
        assert best_ckpt_out.exists()
        meta = json.loads((best_ckpt_out.parent / "best_model_meta.json").read_text(encoding="utf-8"))
        assert meta["ckpt"] == "model_8000.pt"
        assert meta["update"] == 8000
        assert meta["use_ema"] is False
        assert meta["tone_bacc"] == 1.0

        # Ear-test WAVs exported with exact <k>_r2_<ckpt_tag>_<ema_mode>_<ref>.wav naming
        for k in (137, 153, 172, 211):
            assert (out_dir / "ear_test_wavs" / f"{k}_r2_u8000_raw_bible.wav").exists()
            assert (out_dir / "ear_test_wavs" / f"{k}_r2_u8000_raw_waxal_s4.wav").exists()


def test_stage3_round2_colab_notebook_nbformat_ast_and_contract():
    import nbformat

    nb_path = REPO_ROOT / "stage3_voice_round2_colab.ipynb"
    assert nb_path.exists(), "stage3_voice_round2_colab.ipynb missing at repo root"

    raw = nb_path.read_text(encoding="utf-8")
    nb_dict = json.loads(raw)
    assert nb_dict["nbformat"] == 4
    assert nb_dict["metadata"]["colab"]["gpuType"] == "A100"

    nb_obj = nbformat.reads(raw, as_version=4)
    nbformat.validate(nb_obj)

    # Assert ZERO references to userdata anywhere in the notebook (prevents Colab Web UI modal/hangs)
    assert "userdata" not in raw

    code_cells = [c for c in nb_dict["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8  # settings + 7 cells

    all_code = []
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"stage3_voice_round2_colab.ipynb:cell_{i}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(a.name == "userdata" for a in node.names):
                raise AssertionError(f"Notebook cell {i} imports userdata")
            if isinstance(node, ast.Name) and node.id == "userdata":
                raise AssertionError(f"Notebook cell {i} references userdata")
        all_code.append(src)
    joined = "\n".join(all_code)

    # Execute pure Settings cell to verify all Round 2 settings
    ns: dict = {}
    exec(all_code[0], ns)
    assert ns["BRANCH"] == "stage3-voice-round2"
    assert ns["DRIVE_OUT"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/round2"
    assert ns["CU_CAP"] == 25.0
    assert ns["CU_RESERVE"] == 4.0
    assert ns["CU_PER_HOUR"] == 9.6
    assert ns["BATCH_FRAMES"] == 4000
    assert ns["GRAD_ACCUM"] == 1
    assert ns["EPOCHS"] == 10
    assert ns["LR"] == 5e-5
    assert ns["WARMUP"] == 300
    assert ns["EMA_BETA"] == 0.99
    assert ns["SAVE_EVERY"] == 2000
    assert ns["KEEP_CHECKPOINTS"] == 4
    assert ns["BACKUP_EVERY_MIN"] == 30.0
    assert ns["DROP_FANTE"] is False
    assert ns["WAXAL_TWI_CHUNK_MAX_SEC"] == 20.0
    assert ns["WAXAL_TWI_MAX_CTC_CER"] == 0.45
    assert ns["WAXAL_TWI_TARGET_RMS_DBFS"] == -24.0
    assert ns["RUN_WAXAL_S4"] is True
    assert ns["EVAL_MODES"] == ("ema", "raw")
    assert ns["SWEEP_MAX_CKPTS"] == 4

    for token in (
        "nvidia-smi",
        "drive.mount",
        ".hf_token",
        "hf_token.txt",
        "cu_ledger.json",
        "f5-tts",
        "praat-parselmouth",
        "transformers",
        "jiwer",
        "nbformat",
        "extract_waxal_twi_fallback_ref",
        "--waxal-twi-clean-chunk",
        "--probe-updates",
        "--keep-checkpoints",
        "--sweep",
        "--run-griot-asr",
        "--best-ckpt-out",
        "sweep_summary.md",
        "sweep_summary.json",
        "ear_test_wavs",
        "best_bible",
        "best_waxal_s4",
        "model_best.pt",
    ):
        assert token in joined, f"Missing expected Round 2 contract token: {token!r}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
