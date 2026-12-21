"""CPU unit tests for Stage 3 Round 2 zero-shot Twi TTS bake-off
(`scripts/stage3_bakeoff.py`) and Colab L4 notebook (`stage3_r2_bakeoff_colab.ipynb`).

Run: python -m pytest tests/test_stage3_bakeoff.py -v
"""
from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import stage3_bakeoff as B  # noqa: E402
import stage3_eval_gate as G  # noqa: E402


def _synth_tonal_utterance(
    f0_targets_hz: list[float],
    sr: int = 16000,
    syl_dur: float = 0.18,
    gap: float = 0.06,
) -> np.ndarray:
    """Create a voiced harmonic multi-syllable waveform with controlled per-syllable F0."""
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


def _make_fake_torch_zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", b"pickle-placeholder")
        zf.writestr("archive/data/0", b"tensor-bytes")
    return path


def test_format_voxcpm_inputs_verified_contract():
    # With prompt: <|lang:twi-asante|> opens prompt_text with trailing space; target has NO tag.
    tgt, ptxt = B.format_voxcpm_inputs(
        "  Nnipa   nnan bi gyina hɔ. ",
        lang_tag="twi-asante",
        prompt_text=" Wiem nsakraeɛ  ho nkaebɔ. ",
    )
    assert tgt == "Nnipa nnan bi gyina hɔ."
    assert ptxt == "<|lang:twi-asante|> Wiem nsakraeɛ ho nkaebɔ. "
    assert "<|lang:" not in tgt

    # Without prompt: tag prefixes target text.
    tgt2, ptxt2 = B.format_voxcpm_inputs("Me daase pii.", lang_tag="twi-asante", prompt_text=None)
    assert tgt2 == "<|lang:twi-asante|> Me daase pii."
    assert ptxt2 is None

    # Empty prompt transcript rejected when prompt mode is requested.
    with pytest.raises(ValueError):
        B.format_voxcpm_inputs("Me daase.", lang_tag="twi-asante", prompt_text="   ")


def test_build_conditions_and_f5_r1_vocab_resolution():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        s4_w, s4_t = root / "waxal_s4.wav", root / "waxal_s4.txt"
        b_w, b_t = root / "ref.wav", root / "ref.txt"
        n_w, n_t = root / "native.wav", root / "native.txt"
        for w, t, txt in (
            (s4_w, s4_t, "Wiem nsakraeɛ ho nkaebɔ."),
            (b_w, b_t, "Awurade yɛ me hwɛfoɔ."),
            (n_w, n_t, "Dawid pagyaa n'ani."),
        ):
            sf.write(w, np.zeros(1600, dtype=np.float32), 16000)
            t.write_text(txt, encoding="utf-8")

        ckpt_dir = root / "round1" / "checkpoints"
        log_dir = root / "round1" / "logs"
        v2_dir = root / "v2"
        log_dir.mkdir(parents=True)
        v2_dir.mkdir(parents=True)
        _make_fake_torch_zip(ckpt_dir / "model_backup_a.pt")
        # Round 1 grew vocab (+ƒ, ʋ) and saved vocab.txt in logs; must be picked over v2 fallback.
        (log_dir / "vocab.txt").write_text(" \na\nƒ\nʋ\n", encoding="utf-8")
        (v2_dir / "vocab.txt").write_text(" \na\n", encoding="utf-8")

        ckpt, vocab = B.resolve_f5_r1_artifacts(ckpt_dir, log_dir=log_dir, fallback_vocab_dirs=(v2_dir,))
        assert ckpt == ckpt_dir / "model_backup_a.pt"
        assert vocab == log_dir / "vocab.txt"

        conds = B.build_conditions(
            waxal_s4_wav=s4_w,
            waxal_s4_txt=s4_t,
            bible_wav=b_w,
            bible_txt=b_t,
            voxcpm_native_wav=n_w,
            voxcpm_native_txt=n_t,
            f5_r1_ckpt=ckpt,
            f5_r1_vocab=vocab,
            include_voxcpm_native=True,
            include_f5_r1=True,
        )
        names = [c.name for c in conds]
        assert names == [
            "omnivoice_waxal_s4",
            "omnivoice_bible",
            "omnivoice_auto",
            "voxcpm_ghana72k_waxal_s4",
            "voxcpm_ghana72k_bible",
            "voxcpm_ghana72k_native",
            "f5_r1_waxal_s4",
        ]
        by_name = {c.name: c for c in conds}
        assert by_name["omnivoice_waxal_s4"].params["language"] == "tw"
        assert by_name["omnivoice_auto"].ref_wav is None
        assert by_name["omnivoice_auto"].params["language"] == "tw"
        assert by_name["voxcpm_ghana72k_waxal_s4"].params["lang_tag"] == "twi-asante"
        assert by_name["voxcpm_ghana72k_native"].ref_name == "native_asante"
        assert by_name["f5_r1_waxal_s4"].vocab_path == str(log_dir / "vocab.txt")


def test_timed_synthesis_excludes_warmup_and_computes_rtf():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents = [
            {"k": 137, "id": "s137", "text": "Nsuo da hɔ."},
            {"k": 153, "id": "s153", "text": "Aboduaba, ahwehwɛ."},
            {"k": 172, "id": "s172", "text": "Maamefoɔ bi gyina afuom."},
            {"k": 211, "id": "s211", "text": "Mmayewa a wɔnam ha yi."},
        ]
        calls: list[int] = []

        def mock_synth_one(sent: dict, idx: int, _seed: int):
            calls.append(idx)
            if idx == -1:
                time.sleep(0.06)  # deliberately slower warmup; must be excluded from timed RTF
            else:
                time.sleep(0.01)
            # 1.0 s clip at 24 kHz
            return np.full(24000, 0.1, dtype=np.float32), 24000

        wav_dir = root / "cond_a" / "wavs"
        meta = B.run_timed_synthesis(
            sentences=sents,
            synth_one_fn=mock_synth_one,
            out_wav_dir=wav_dir,
            device="cpu",
            cu_per_hour=2.73,
            seed=0,
        )
        assert calls == [-1, 0, 1, 2, 3]
        assert meta["n_clips"] == 4
        assert meta["sample_rate"] == 24000
        assert abs(meta["total_audio_secs"] - 4.0) < 1e-3
        assert meta["warmup_secs"] >= 0.05
        # Total timed synth should be well below warmup + 4*0.06 and match total_synth_secs / total_audio_secs
        assert abs(meta["rtf"] - (meta["total_synth_secs"] / meta["total_audio_secs"])) < 1e-3
        for s in sents:
            assert (wav_dir / f"{s['k']:03d}.wav").exists()

        timings = pd.read_csv(root / "cond_a" / "synth_timings.csv")
        assert len(timings) == 4
        assert list(timings["k"]) == [137, 153, 172, 211]

        ear_local = root / "ear_local"
        ear_drive = root / "ear_drive"
        ear_info = B.export_ear_test_wavs("cond_a", wav_dir, [ear_local, ear_drive])
        assert ear_info["missing"] == []
        for k in (137, 153, 172, 211):
            assert (ear_local / f"{k}_cond_a.wav").exists()
            assert (ear_drive / f"{k}_cond_a.wav").exists()


def test_extract_waxal_twi_fallback_ref_from_parquet():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        wav_exact = np.sin(2 * np.pi * 220.0 * np.linspace(0, 6.0, 6 * 24000, dtype=np.float32)) * 0.2
        buf = io.BytesIO()
        sf.write(buf, wav_exact, 24000, format="WAV")
        pq_path = root / "twi-test.parquet"
        table = pa.table(
            {
                "id": ["row_1"],
                "speaker_id": ["spk_4"],
                "text": [B.WAXAL_S4_EXPECTED_TEXT],
                "audio": [{"bytes": buf.getvalue(), "path": None}],
            }
        )
        pq.write_table(table, pq_path)

        out_wav = root / "out" / "waxal_s4.wav"
        out_txt = root / "out" / "waxal_s4.txt"
        info = B.extract_waxal_twi_fallback_ref(out_wav, out_txt, parquet_path=pq_path)
        assert info["exact_s4_match"] is True
        assert out_wav.exists() and out_txt.exists()
        assert out_txt.read_text(encoding="utf-8").strip() == B.WAXAL_S4_EXPECTED_TEXT


def test_bakeoff_end_to_end_tone_sidebar_asr_fail_isolation_resume_and_summary():
    """End-to-end CPU bake-off testing:
      - `stage3_eval_gate.py` integration + median & trimmed (`gold_L >= 3`, excluding k=153) sidebar
      - paired Wilcoxon against BOTH `f5v2_ref_bible` and `f5v2_ref_waxal_s4`
      - Griot-style round-trip CER/WER with `compare_asr.normalize`
      - ear-test WAV export (`137, 153, 172, 211`) to local & Drive mirror
      - fail-isolation when one backend raises (writes `error.json`, continues remaining models)
      - `bakeoff_summary.json` & `bakeoff_summary.md` ranking
      - resume-safety (skips completed `ok` conditions, retries errored condition)
    """
    tonal_pattern = [210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0]
    flat_pattern = [150.0] * len(tonal_pattern)
    # Real clips: 6 expressive clips + k=153 monotone (gold_L == 0 < 3, mimicking low-support k=153)
    wav_tonal = _synth_tonal_utterance(tonal_pattern, sr=24000)
    wav_flat = _synth_tonal_utterance(flat_pattern, sr=24000)

    sents = [
        {"k": 1, "row": 1, "id": "c_001", "text": "Lɔɔre ahodoɔ bebree nam kwan so."},
        {"k": 41, "row": 2, "id": "c_041", "text": "Nnipa nnan bi gyinagyina baabi."},
        {"k": 137, "row": 3, "id": "c_137", "text": "Nsuo da hɔ. Kube sisi hɔ."},
        {"k": 153, "row": 4, "id": "c_153", "text": "Aboduaba, ahwehwɛ. Kanea a wɔasosɔ."},
        {"k": 172, "row": 5, "id": "c_172", "text": "Maamefoɔ bi gyina afuom."},
        {"k": 211, "row": 6, "id": "c_211", "text": "Mmayewa a wɔnam ha yi."},
    ]

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path = root / "eval_6.json"
        sents_path.write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")

        real_dir = root / "real"
        real_dir.mkdir()
        for s in sents:
            k = s["k"]
            sf.write(real_dir / f"{k:03d}.wav", wav_flat if k == 153 else wav_tonal, 24000)

        # Baseline CSV with BOTH f5v2_ref_bible and f5v2_ref_waxal_s4
        base_rows = []
        for s in sents:
            base_rows.append({"set": "f5v2_ref_bible", "k": s["k"], "tone_bacc": 0.50})
            base_rows.append({"set": "f5v2_ref_waxal_s4", "k": s["k"], "tone_bacc": 0.48})
        base_csv = root / "baseline.csv"
        pd.DataFrame(base_rows).to_csv(base_csv, index=False)

        cond_good = B.ConditionSpec(
            name="omnivoice_waxal_s4",
            backend="good_engine",
            ref_name="waxal_s4",
            model_id="mock/omnivoice",
        )
        cond_fail = B.ConditionSpec(
            name="voxcpm_ghana72k_waxal_s4",
            backend="broken_engine",
            ref_name="waxal_s4",
            model_id="mock/voxcpm",
        )
        cond_flat = B.ConditionSpec(
            name="f5_r1_waxal_s4",
            backend="flat_engine",
            ref_name="waxal_s4",
            model_id="mock/f5_r1",
        )

        call_counts = {"good_engine": 0, "broken_engine": 0, "flat_engine": 0}
        broken_should_fail = {"flag": True}

        def synth_good(cond, sentences, out_wav_dir, device, cu_per_hour, seed):
            call_counts["good_engine"] += 1
            return B.run_timed_synthesis(
                sentences=sentences,
                synth_one_fn=lambda s, i, sd: (wav_flat if s["k"] == 153 else wav_tonal, 24000),
                out_wav_dir=out_wav_dir,
                device="cpu",
                cu_per_hour=cu_per_hour,
                seed=seed,
            )

        def synth_broken(cond, sentences, out_wav_dir, device, cu_per_hour, seed):
            call_counts["broken_engine"] += 1
            if broken_should_fail["flag"]:
                raise RuntimeError("Simulated VoxCPM install/CUDA failure")
            return B.run_timed_synthesis(
                sentences=sentences,
                synth_one_fn=lambda s, i, sd: (wav_tonal, 24000),
                out_wav_dir=out_wav_dir,
                device="cpu",
                cu_per_hour=cu_per_hour,
                seed=seed,
            )

        def synth_flat(cond, sentences, out_wav_dir, device, cu_per_hour, seed):
            call_counts["flat_engine"] += 1
            return B.run_timed_synthesis(
                sentences=sentences,
                synth_one_fn=lambda s, i, sd: (wav_flat, 24000),
                out_wav_dir=out_wav_dir,
                device="cpu",
                cu_per_hour=cu_per_hour,
                seed=seed,
            )

        def mock_griot_asr(_wav_16k: np.ndarray, sent: dict) -> str:
            # Return look-alike Greek epsilon to prove compare_asr.normalize runs cleanly -> 0% CER/WER
            return sent["text"].replace("ɛ", "ε")

        local_out = root / "local_out"
        drive_out = root / "drive_out"
        summary = B.run_bakeoff(
            conditions=[cond_good, cond_fail, cond_flat],
            sentences_path=sents_path,
            out_dir=local_out,
            drive_out_dir=drive_out,
            baseline_csv=base_csv,
            real_dir=real_dir,
            device="cpu",
            cu_per_hour=2.73,
            cu_cap=8.0,
            eval_workers=1,
            synthesizers={
                "good_engine": synth_good,
                "broken_engine": synth_broken,
                "flat_engine": synth_flat,
            },
            asr_transcribe_fn=mock_griot_asr,
        )

        # 1. Fail-isolation verified: 2 ok, 1 error, error.json synced to Drive
        assert summary["counts"]["total"] == 3
        assert summary["counts"]["ok"] == 2
        assert summary["counts"]["errored"] == 1
        assert summary["top_condition"] == "omnivoice_waxal_s4"
        assert summary["any_gate_pass"] is True

        err_local = json.loads((local_out / "voxcpm_ghana72k_waxal_s4" / "error.json").read_text(encoding="utf-8"))
        err_drive = json.loads((drive_out / "voxcpm_ghana72k_waxal_s4" / "error.json").read_text(encoding="utf-8"))
        assert err_local["stage"] == "synth"
        assert "Simulated VoxCPM install/CUDA failure" in err_local["error"]
        assert "RuntimeError" in err_local["traceback"]
        assert err_drive["error"] == err_local["error"]

        # 2. Ranking order: good (rank 1, PASS) > flat (rank 2, FAIL) > broken (rank None, ERROR)
        ranked = summary["conditions"]
        assert [r["condition"] for r in ranked] == [
            "omnivoice_waxal_s4",
            "f5_r1_waxal_s4",
            "voxcpm_ghana72k_waxal_s4",
        ]
        assert ranked[0]["rank"] == 1 and ranked[0]["gate_verdict"] == "PASS"
        assert ranked[0]["tone_bacc_mean"] == 1.0
        assert ranked[0]["cer_pct"] == 0.0 and ranked[0]["wer_pct"] == 0.0
        assert ranked[1]["rank"] == 2 and ranked[1]["gate_verdict"] == "FAIL"
        assert ranked[2]["rank"] is None and ranked[2]["status"] == "error"

        # 3. Sidebar diagnostics verified: k=153 excluded in trimmed_gold_L_ge_3 + both baselines tested
        good_sum = json.loads((drive_out / "omnivoice_waxal_s4" / "summary.json").read_text(encoding="utf-8"))
        sb = good_sum["sidebar"]
        assert sb["tone_bacc_median"] == 1.0
        assert 153 in sb["trimmed_gold_L_ge_3"]["excluded_ks"]
        assert sb["trimmed_gold_L_ge_3"]["n"] == 5
        assert sb["trimmed_gold_L_ge_3"]["tone_bacc_mean"] == 1.0
        assert sb["vs_f5v2_ref_bible"]["paired"]["wilcoxon_p"] < 0.05
        assert sb["vs_f5v2_ref_waxal_s4"]["paired"]["wilcoxon_p"] < 0.05

        # 4. Ear-test WAVs exported for both completed conditions on local + Drive
        for cond_name in ("omnivoice_waxal_s4", "f5_r1_waxal_s4"):
            for k in (137, 153, 172, 211):
                assert (local_out / "ear_test_wavs" / f"{k}_{cond_name}.wav").exists()
                assert (drive_out / "ear_test_wavs" / f"{k}_{cond_name}.wav").exists()

        # 5. Combined summary files exist locally and on Drive
        md_text = (drive_out / "bakeoff_summary.md").read_text(encoding="utf-8")
        assert "omnivoice_waxal_s4" in md_text
        assert "f5v2_ref_bible" in md_text
        assert "voxcpm_ghana72k_waxal_s4" in md_text
        assert (drive_out / "bakeoff_summary.json").exists()

        # 6. Resume-safety: re-run with force_rerun=False skips ok conditions and retries errored one!
        broken_should_fail["flag"] = False
        summary2 = B.run_bakeoff(
            conditions=[cond_good, cond_fail, cond_flat],
            sentences_path=sents_path,
            out_dir=local_out,
            drive_out_dir=drive_out,
            baseline_csv=base_csv,
            real_dir=real_dir,
            device="cpu",
            cu_per_hour=2.73,
            cu_cap=8.0,
            eval_workers=1,
            force_rerun=False,
            synthesizers={
                "good_engine": synth_good,
                "broken_engine": synth_broken,
                "flat_engine": synth_flat,
            },
            asr_transcribe_fn=mock_griot_asr,
        )
        assert call_counts == {"good_engine": 1, "broken_engine": 2, "flat_engine": 1}
        assert summary2["counts"]["ok"] == 3
        assert summary2["counts"]["errored"] == 0
        assert not (local_out / "voxcpm_ghana72k_waxal_s4" / "error.json").exists()


def test_subprocess_fail_isolation():
    """Verify run_synth_subprocess catches non-zero exit and run_bakeoff isolates it."""
    sents = [{"k": 137, "row": 1, "id": "c_137", "text": "Nsuo da hɔ."}]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path = root / "sents.json"
        sents_path.write_text(json.dumps(sents), encoding="utf-8")
        base_csv = root / "base.csv"
        pd.DataFrame([
            {"set": "f5v2_ref_bible", "k": 137, "tone_bacc": 0.50},
            {"set": "f5v2_ref_waxal_s4", "k": 137, "tone_bacc": 0.48},
        ]).to_csv(base_csv, index=False)

        # Pass nonexistent backend/missing model so synth-worker exits non-zero in a real subprocess.
        bad_cond = B.ConditionSpec(
            name="f5_r1_waxal_s4",
            backend="f5",
            ref_name="waxal_s4",
            model_id=str(root / "does_not_exist.pt"),
        )
        summary = B.run_bakeoff(
            conditions=[bad_cond],
            sentences_path=sents_path,
            out_dir=root / "out",
            baseline_csv=base_csv,
            real_dir=root,
            device="cpu",
            backend_pythons={"f5": sys.executable},
            skip_asr=True,
        )
        assert summary["counts"]["errored"] == 1
        err = json.loads((root / "out" / "f5_r1_waxal_s4" / "error.json").read_text(encoding="utf-8"))
        assert "synth-worker failed" in err["error"]


def test_colab_notebook_nbformat_ast_and_contract():
    nb_path = REPO_ROOT / "stage3_r2_bakeoff_colab.ipynb"
    assert nb_path.exists(), "stage3_r2_bakeoff_colab.ipynb missing at repo root"

    raw = nb_path.read_text(encoding="utf-8")
    nb_dict = json.loads(raw)
    assert nb_dict["nbformat"] == 4
    assert nb_dict["metadata"]["colab"]["gpuType"] == "L4"

    # Validate full notebook schema with nbformat
    import nbformat

    nb_obj = nbformat.reads(raw, as_version=4)
    nbformat.validate(nb_obj)

    code_cells = [c for c in nb_dict["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7  # settings + 6 execution steps

    all_code = []
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"stage3_r2_bakeoff_colab.ipynb:cell_{i}")
        # Must NEVER import or call google.colab.userdata (prevents Colab Web UI modal/timeout crashes)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(a.name == "userdata" for a in node.names):
                raise AssertionError(f"Notebook cell {i} imports userdata")
            if isinstance(node, ast.Name) and node.id == "userdata":
                raise AssertionError(f"Notebook cell {i} references userdata")
        all_code.append(src)
    joined = "\n".join(all_code)

    # Execute pure Settings cell to verify defaults & Drive paths
    ns: dict = {}
    exec(all_code[0], ns)
    assert ns["BRANCH"] == "stage3-r2-bakeoff"
    assert ns["CU_CAP"] == 8.0
    assert ns["DRIVE_OUT_DIR"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/r2_bakeoff"
    assert ns["EAR_TEST_DRIVE_DIR"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/r2_bakeoff/ear_test_wavs"
    assert ns["RUN_F5_R1_WAXAL_S4"] is True
    assert ns["RUN_VOXCPM_NATIVE"] is True
    assert ns["FORCE_RERUN"] is False

    # Verify essential contracts
    for token in (
        "nvidia-smi",
        "2.73",
        "drive.mount",
        ".hf_token",
        "omnivoice>=0.2.1",
        "voxcpm>=2.0.3",
        "f5-tts",
        "praat-parselmouth",
        "jiwer",
        "--system-site-packages",
        "--without-pip",
        ".ready",
        "fallback_nodeps_pkg=\"omnivoice>=0.2.1\"",
        "fallback_nodeps_pkg=\"voxcpm>=2.0.3\"",
        "fallback_nodeps_pkg=\"f5-tts\"",
        "torch_constraints.txt",
        "stage3_bakeoff.py",
        "--omnivoice-python",
        "--voxcpm-python",
        "--f5-python",
        "bakeoff_summary.md",
        "bakeoff_summary.json",
        "ear_test_wavs",
    ):
        assert token in joined, f"Missing expected contract token in notebook: {token!r}"


def test_venv_without_pip_creation_succeeds_without_ensurepip():
    """Colab's Ubuntu Python 3.13 lacks ensurepip (`python3.13-venv`); `--without-pip` must work."""
    import subprocess

    with tempfile.TemporaryDirectory() as d:
        vdir = Path(d) / "iso_venv"
        proc = subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(vdir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout
        py = vdir / "bin" / "python"
        assert py.exists() and (vdir / "pyvenv.cfg").exists()
        cfg = (vdir / "pyvenv.cfg").read_text(encoding="utf-8")
        assert "include-system-site-packages = true" in cfg
        check = subprocess.run([str(py), "-c", "import sys; print(sys.prefix)"], capture_output=True, text=True)
        assert check.returncode == 0
        assert Path(check.stdout.strip()).resolve() == vdir.resolve()


def test_cu_cap_skips_remaining_conditions():
    sents = [{"k": 137, "row": 1, "id": "c_137", "text": "Nsuo da hɔ."}]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path = root / "sents.json"
        sents_path.write_text(json.dumps(sents), encoding="utf-8")
        base_csv = root / "base.csv"
        pd.DataFrame([
            {"set": "f5v2_ref_bible", "k": 137, "tone_bacc": 0.50},
            {"set": "f5v2_ref_waxal_s4", "k": 137, "tone_bacc": 0.48},
        ]).to_csv(base_csv, index=False)

        called = []
        cond = B.ConditionSpec(name="omnivoice_auto", backend="mock", ref_name="none", model_id="m")
        summary = B.run_bakeoff(
            conditions=[cond],
            sentences_path=sents_path,
            out_dir=root / "out",
            baseline_csv=base_csv,
            real_dir=root,
            device="cpu",
            cu_cap=8.0,
            cu_spent_before=8.5,
            synthesizers={"mock": lambda **kw: called.append(kw)},
            skip_asr=True,
        )
        assert called == []
        assert summary["counts"]["skipped"] == 1
        assert summary["conditions"][0]["status"] == "skipped_cu_cap"


def test_compute_cer_wer_matches_levenshtein_fallback():
    refs = ["nnipa nnan bi gyina ha", "nsuo da ho"]
    hyps = ["nnipa nan bi gyina ha", "nsuo da ha"]
    cer_jiwer, wer_jiwer = B.compute_cer_wer(refs, hyps)
    # Manually check exact edit distances:
    # chars: len=22+10=32, edits=1 (missing 'n') + 1 ('o'->'a') = 2 -> 6.25%
    # words: len=5+3=8, edits=1 ('nnan'->'nan') + 1 ('ho'->'ha') = 2 -> 25.0%
    assert abs(cer_jiwer - 6.25) < 1e-6
    assert abs(wer_jiwer - 25.0) < 1e-6


def test_voxcpm_accepts_seed_detects_wrapper_signature():
    class FakeVoxCPM203:
        def generate(self, *args, **kwargs):
            return self._generate(*args, streaming=False, **kwargs)

        def _generate(self, text, prompt_wav_path=None, prompt_text=None, cfg_value=2.0,
                      inference_timesteps=10, normalize=False, streaming=False):
            return text

    class FakeVoxCPMMain:
        def generate(self, *args, **kwargs):
            return self._generate(*args, streaming=False, **kwargs)

        def _generate(self, text, cfg_value=2.0, streaming=False, seed=None):
            return text

    assert B._voxcpm_accepts_seed(FakeVoxCPM203()) is False
    assert B._voxcpm_accepts_seed(FakeVoxCPMMain()) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
