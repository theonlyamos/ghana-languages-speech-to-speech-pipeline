"""CPU unit tests for Stage 3 Wave 3 Step 3.0 Best-of-8 Support Gate toolkit.

Covers:
  1. Wave 3 trimmer pause relaxation (`480/340 ms`) & tail-cliff detector/softener (`wave2_toned_tts.py`).
  2. Single-load OmniVoice batch & `(8, T)` Higgs token capture worker (`wave3_bo8_worker.py`).
  3. Batch scorer, reference-free commanded-tone adherence, hard-filter/soft-fallback Bo8 selector,
     strict anti-leakage guard, Support Gate verdicts & 7 ear-check WAV export (`wave3_score_batch.py`).
  4. Static JSON / `nbformat` / `compile()` / 8-root read-only Drive guard / `CU_CAP=2.5` checks on
     `stage3_wave3_step30_bo8_colab.ipynb`.
"""
from __future__ import annotations

import ast
import csv
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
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
import wave3_score_batch as W3S  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic Audio Helpers
# ---------------------------------------------------------------------------
def _synth_voiced_segments(
    segments: list[tuple[float, float]],
    *,
    sr: int = 24000,
    amp: float = 0.20,
    gap_s: float = 0.0,
) -> np.ndarray:
    """Synthesize clean harmonic voiced segments `(dur_s, f0_hz)` with optional silent gaps."""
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
        # Smooth 8 ms attack/release envelope per syllable so Praat nuclei detect cleanly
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


def _synth_hard_tail_cliff_wav(*, sr: int = 24000, amp: float = 0.20) -> np.ndarray:
    """Constant voiced tone that terminates abruptly into digital zero (brick-wall cliff)."""
    n_sp = int(round(0.45 * sr))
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
            np.zeros(int(0.06 * sr), dtype=np.float32),
            speech,
            np.zeros(int(0.12 * sr), dtype=np.float32),
        ]
    )


def _synth_k124_like_cliff_wav(*, sr: int = 24000) -> np.ndarray:
    """Reproduce k124's exact 10 ms tail dBFS profile: -22.2 -> -28.7 -> -56.9 -> -75.1 -> -100."""
    frame_len = int(round(0.010 * sr))
    frame_dbs = [-22.5] * 35 + [-22.2, -28.7, -56.9, -75.1, -92.7, -100.0, -100.0, -100.0, -100.0]
    t_f = np.arange(frame_len, dtype=np.float64) / float(sr)
    unit_tone = np.sin(2.0 * math.pi * 200.0 * t_f)
    unit_rms = float(np.sqrt(np.mean(unit_tone**2)))
    pieces = [np.zeros(4 * frame_len, dtype=np.float32)]
    for db in frame_dbs:
        target_rms = 10.0 ** (db / 20.0)
        pieces.append((unit_tone * (target_rms / unit_rms)).astype(np.float32))
    return np.concatenate(pieces)


# ---------------------------------------------------------------------------
# 1. Trimmer & Tail-Cliff Tests (`wave2_toned_tts.py`)
# ---------------------------------------------------------------------------
def test_wave3_trimmer_constants_and_backwards_compat_defaults():
    assert W2.WAVE3_MAX_INTERNAL_PAUSE_MS == 480.0
    assert W2.WAVE3_TARGET_INTERNAL_PAUSE_MS == 340.0
    assert W2.WAVE3_SOFTEN_TAIL_CLIFF is True

    sig = inspect.signature(W2.trim_generated_audio_f32)
    assert sig.parameters["max_internal_pause_ms"].default == 280.0
    assert sig.parameters["target_internal_pause_ms"].default == 200.0
    assert sig.parameters["soften_tail_cliff"].default is False
    assert sig.parameters["tail_cliff_drop_db"].default == 25.0
    assert sig.parameters["tail_cliff_fade_ms"].default == 25.0


def test_wave3_relaxed_pause_preserves_400ms_sentence_breath():
    sr = 24000
    s1 = _synth_voiced_segments([(0.35, 190.0)], sr=sr, amp=0.25)
    s2 = _synth_voiced_segments([(0.35, 180.0)], sr=sr, amp=0.25)
    pause_400 = np.zeros(int(0.40 * sr), dtype=np.float32)
    wav_400 = np.concatenate([np.zeros(int(0.05 * sr), dtype=np.float32), s1, pause_400, s2, np.zeros(int(0.08 * sr), dtype=np.float32)])

    out_legacy = W2.trim_generated_audio_f32(wav_400, sr)
    out_wave3 = W2.trim_generated_audio_f32(
        wav_400,
        sr,
        max_internal_pause_ms=W2.WAVE3_MAX_INTERNAL_PAUSE_MS,
        target_internal_pause_ms=W2.WAVE3_TARGET_INTERNAL_PAUSE_MS,
        soften_tail_cliff=W2.WAVE3_SOFTEN_TAIL_CLIFF,
    )
    # Legacy compresses 400 ms -> ~200 ms (~1.00s total); Wave 3 preserves 400 ms (~1.20s total)
    assert len(out_wave3) / sr - len(out_legacy) / sr >= 0.16

    # Runaway 850 ms gap is still compressed down to ~340 ms under Wave 3 settings
    pause_850 = np.zeros(int(0.85 * sr), dtype=np.float32)
    wav_850 = np.concatenate([np.zeros(int(0.05 * sr), dtype=np.float32), s1, pause_850, s2, np.zeros(int(0.08 * sr), dtype=np.float32)])
    out_850_w3 = W2.trim_generated_audio_f32(
        wav_850,
        sr,
        max_internal_pause_ms=W2.WAVE3_MAX_INTERNAL_PAUSE_MS,
        target_internal_pause_ms=W2.WAVE3_TARGET_INTERNAL_PAUSE_MS,
    )
    dur_850_w3 = len(out_850_w3) / float(sr)
    # 0.04 lead + 0.35 + 0.34 + 0.35 + 0.06 trail = ~1.14 s
    assert 1.08 <= dur_850_w3 <= 1.22


def test_measure_tail_cliff_detects_brickwall_and_k124_and_ignores_natural_decay():
    sr = 24000
    brick = _synth_hard_tail_cliff_wav(sr=sr, amp=0.20)
    m_brick = W2.measure_tail_cliff_db(brick, sr)
    assert m_brick["is_hard_tail_cliff"] is True
    assert m_brick["tail_max_20ms_drop_db"] > 25.0
    assert m_brick["tail_last_active_db"] > -28.0
    assert m_brick["tail_post_drop_db"] < -75.0

    k124 = _synth_k124_like_cliff_wav(sr=sr)
    m_k124 = W2.measure_tail_cliff_db(k124, sr)
    assert m_k124["is_hard_tail_cliff"] is True
    assert 30.0 <= m_k124["tail_max_20ms_drop_db"] <= 40.0
    assert m_k124["tail_post_drop_db"] < -75.0

    # Natural 80 ms decay into -58 dBFS room noise
    frame_len = int(round(0.010 * sr))
    t_f = np.arange(frame_len, dtype=np.float64) / float(sr)
    unit = np.sin(2.0 * math.pi * 195.0 * t_f)
    urms = float(np.sqrt(np.mean(unit**2)))
    nat_dbs = [-20.0] * 30 + [-24.0, -29.0, -35.0, -41.0, -47.0, -53.0, -58.0, -58.0, -58.0, -58.0]
    nat_wav = np.concatenate([(unit * ((10.0 ** (db / 20.0)) / urms)).astype(np.float32) for db in nat_dbs])
    m_nat = W2.measure_tail_cliff_db(nat_wav, sr)
    assert m_nat["is_hard_tail_cliff"] is False
    assert m_nat["tail_max_20ms_drop_db"] <= 15.0


def test_trim_soften_tail_cliff_eliminates_cliff_and_is_opt_in():
    sr = 24000
    cliff = _synth_hard_tail_cliff_wav(sr=sr, amp=0.20)
    out_default = W2.trim_generated_audio_f32(cliff, sr)
    assert W2.measure_tail_cliff_db(out_default, sr)["is_hard_tail_cliff"] is True

    out_soft = W2.trim_generated_audio_f32(cliff, sr, soften_tail_cliff=True, tail_cliff_fade_ms=25.0)
    m_soft = W2.measure_tail_cliff_db(out_soft, sr)
    assert m_soft["is_hard_tail_cliff"] is False
    assert m_soft["tail_max_20ms_drop_db"] <= 25.0

    k124 = _synth_k124_like_cliff_wav(sr=sr)
    out_k124_soft = W2.trim_generated_audio_f32(k124, sr, soften_tail_cliff=True, tail_cliff_fade_ms=25.0)
    m_k124_soft = W2.measure_tail_cliff_db(out_k124_soft, sr)
    assert m_k124_soft["is_hard_tail_cliff"] is False
    assert m_k124_soft["tail_max_20ms_drop_db"] <= 25.0


# ---------------------------------------------------------------------------
# 2. Single-Load OmniVoice Bo8 Worker Tests (`wave3_bo8_worker.py`)
# ---------------------------------------------------------------------------
class _FakeAudioTokenizerMethod:
    frame_rate = 25.0

    def decode(self, vq_code: np.ndarray) -> np.ndarray:
        t_len = int(vq_code.shape[-1])
        return _synth_voiced_segments([(max(0.25, t_len / 25.0), 195.0)], sr=24000, amp=0.22)


class _FakeMockOmniVoice:
    sampling_rate = 24000
    frame_rate = 25.0

    def __init__(self, *, fail_on_call: int | None = None, silent_first_call: bool = False) -> None:
        self.audio_tokenizer = _FakeAudioTokenizerMethod()
        self.vcp_calls: list[dict[str, Any]] = []
        self.gen_calls: list[dict[str, Any]] = []
        self.fail_on_call = fail_on_call
        self.silent_first_call = silent_first_call

    def create_voice_clone_prompt(self, ref_audio: str, ref_text: str, preprocess_prompt: bool = True) -> dict[str, Any]:
        self.vcp_calls.append({"ref_audio": ref_audio, "ref_text": ref_text, "preprocess_prompt": preprocess_prompt})
        # 100 frames @ 25 Hz = 4.0 s ref duration
        return {"ref_audio_tokens": np.zeros((8, 100), dtype=np.int16), "frame_rate": 25.0}

    def generate(self, text: str, language: str | None = None, voice_clone_prompt: Any = None, **kwargs: Any) -> list[np.ndarray]:
        call_idx = len(self.gen_calls)
        self.gen_calls.append({"text": text, "language": language, "voice_clone_prompt": voice_clone_prompt, **kwargs})
        if self.fail_on_call is not None and call_idx == self.fail_on_call:
            raise RuntimeError("injected_generate_failure")
        if self.silent_first_call and call_idx == 0:
            return [np.zeros(24000, dtype=np.float32)]
        dur = float(kwargs.get("duration") or 1.2)
        t_frames = max(10, int(round(dur * 25.0)))
        rng = np.random.default_rng(call_idx + 7)
        toks = rng.integers(0, 1024, size=(1, 8, t_frames), dtype=np.int32)
        wav = self.audio_tokenizer.decode(toks)
        return [wav]


def _make_ref_wav(path: Path, *, dur_s: float = 1.2, sr: int = 24000) -> Path:
    wav = _synth_voiced_segments([(dur_s * 0.45, 190.0), (dur_s * 0.45, 175.0)], sr=sr, amp=0.18, gap_s=dur_s * 0.10)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def test_worker_single_load_multi_ref_caching_knobs_and_method_hook_token_capture(tmp_path: Path):
    ref1_wav = _make_ref_wav(tmp_path / "ref1.wav")
    ref2_wav = _make_ref_wav(tmp_path / "ref2.wav")
    refs = {
        "r1": {"ref_wav": str(ref1_wav), "ref_text": "Pápá yɛ́ àdùàné. Mè kɔ́ fíé.", "preprocess_prompt": True},
        "r2": {"ref_wav": str(ref2_wav), "ref_text": "Kòfí bà fíé.", "preprocess_prompt": True},
    }
    out_dir = tmp_path / "out"
    jobs = [
        {
            "job_id": "j1",
            "phase": "phase3",
            "prompt_id": "k100",
            "text": "Pápá yɛ́ àdùàné.",
            "ref_id": "r1",
            "seed": 11,
            "num_step": 32,
            "guidance_scale": 1.75,
            "t_shift": 0.1,
            "speed": 0.96,
            "class_temperature": 0.35,
            "position_temperature": 5.0,
            "layer_penalty_factor": 5.0,
            "denoise": False,
            "min_duration_s": None,
            "duration_override": None,
            "save_tokens": True,
            "wav_path": str(out_dir / "j1.wav"),
            "token_path": str(out_dir / "j1.npy"),
        },
        {
            "job_id": "j2",
            "phase": "phase3",
            "prompt_id": "k100",
            "text": "Dá.",
            "ref_id": "r1",
            "seed": 12,
            "num_step": 32,
            "guidance_scale": 2.25,
            "t_shift": 0.1,
            "speed": 0.92,
            "class_temperature": 0.50,
            "position_temperature": 5.0,
            "layer_penalty_factor": 5.0,
            "denoise": False,
            "min_duration_s": 2.8,  # short prompt -> triggers 2.8 s floor!
            "duration_override": None,
            "save_tokens": True,
            "wav_path": str(out_dir / "j2.wav"),
            "token_path": str(out_dir / "j2.npy"),
        },
        {
            "job_id": "j3",
            "phase": "phase3",
            "prompt_id": "k106",
            "text": "Mè pàpà kɔ́ɔ̀ àfúòm.",
            "ref_id": "r2",
            "seed": 13,
            "num_step": 32,
            "guidance_scale": 2.0,
            "t_shift": 0.1,
            "speed": 1.0,
            "class_temperature": 0.0,
            "position_temperature": 5.0,
            "layer_penalty_factor": 5.0,
            "denoise": False,
            "min_duration_s": 2.2,
            "duration_override": 3.5,
            "save_tokens": True,
            "wav_path": str(out_dir / "j3.wav"),
            "token_path": str(out_dir / "j3.npy"),
        },
    ]

    mock_model = _FakeMockOmniVoice()
    orig_decode = mock_model.audio_tokenizer.decode
    lang_ids: set[str] = set()
    res = W3W.run_bo8_manifest(
        jobs,
        refs,
        work_dir=tmp_path / "work",
        telemetry_path=tmp_path / "worker_telemetry.jsonl",
        model=mock_model,
        lang_ids=lang_ids,
    )

    assert "twi-asante" in lang_ids
    assert res["n_completed"] == 3
    assert res["n_failed"] == 0
    assert res["n_token_captured"] == 3
    # Multi-ref caching: 2 refs -> exactly 2 create_voice_clone_prompt calls for 3 jobs!
    assert len(mock_model.vcp_calls) == 2
    # Multi-sentence r1 was auto-split to 1 sentence
    assert mock_model.vcp_calls[0]["ref_text"] == "Pápá yɛ́ àdùàné."
    assert mock_model.vcp_calls[0]["preprocess_prompt"] is True

    # Knobs & duration policy forwarded cleanly
    assert mock_model.gen_calls[0]["class_temperature"] == 0.35
    assert mock_model.gen_calls[0]["guidance_scale"] == 1.75
    assert mock_model.gen_calls[0]["denoise"] is False
    assert mock_model.gen_calls[1]["duration"] == pytest.approx(2.8)
    assert mock_model.gen_calls[2]["duration"] == pytest.approx(3.5)

    # Bound method restored cleanly in finally
    assert mock_model.audio_tokenizer.decode == orig_decode

    # Saved (8, T) int16 .npy tokens & PCM-16 WAVs
    for j in jobs:
        assert W3W.is_valid_wav_file(j["wav_path"])
        arr = np.load(j["token_path"])
        assert arr.ndim == 2 and arr.shape[0] == 8 and arr.shape[1] > 0
        assert arr.dtype == np.int16

    tel_lines = (tmp_path / "worker_telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(tel_lines) == 3
    first_tel = json.loads(tel_lines[0])
    assert first_tel["token_capture_ok"] is True
    assert first_tel["token_capture_mode"] == "method_wrapper"
    assert first_tel["token_shape"][0] == 8


def test_worker_pre_hook_module_and_cleanup_on_exception(tmp_path: Path):
    hook_state = {"registered": 0, "removed": 0}

    class _HookableDecodeModule:
        def __init__(self) -> None:
            self._hooks: list[Any] = []

        def register_forward_pre_hook(self, fn: Any) -> Any:
            hook_state["registered"] += 1
            self._hooks.append(fn)

            class _Handle:
                def remove(_self) -> None:
                    hook_state["removed"] += 1
                    if fn in self._hooks:
                        self._hooks.remove(fn)

            return _Handle()

        def __call__(self, toks: np.ndarray) -> np.ndarray:
            for h in list(self._hooks):
                h(self, (toks,))
            return _synth_voiced_segments([(1.0, 190.0)], sr=24000, amp=0.2)

    class _PreHookModel(_FakeMockOmniVoice):
        def __init__(self, *, fail_on_call: int | None = None) -> None:
            super().__init__(fail_on_call=fail_on_call)
            self.audio_tokenizer = SimpleNamespace(decode=_HookableDecodeModule(), frame_rate=25.0)

        def generate(self, text: str, language: str | None = None, voice_clone_prompt: Any = None, **kwargs: Any) -> list[np.ndarray]:
            idx = len(self.gen_calls)
            self.gen_calls.append({"text": text, **kwargs})
            if self.fail_on_call is not None and idx == self.fail_on_call:
                raise RuntimeError("boom_inside_generate")
            # Emit 2D (8, 25) tokens directly
            toks = np.ones((8, 25), dtype=np.int64) * 42
            return [self.audio_tokenizer.decode(toks)]

    ref_wav = _make_ref_wav(tmp_path / "ref.wav")
    refs = {"r1": {"ref_wav": str(ref_wav), "ref_text": "Kòfí bà fíé."}}
    jobs = [
        {
            "job_id": "ok_job",
            "phase": "p3",
            "prompt_id": "k100",
            "text": "Pápá yɛ́ àdùàné.",
            "ref_id": "r1",
            "seed": 1,
            "save_tokens": True,
            "wav_path": str(tmp_path / "ok.wav"),
            "token_path": str(tmp_path / "ok.npy"),
        },
        {
            "job_id": "err_job",
            "phase": "p3",
            "prompt_id": "k106",
            "text": "Pápá yɛ́ àdùàné.",
            "ref_id": "r1",
            "seed": 2,
            "save_tokens": True,
            "wav_path": str(tmp_path / "err.wav"),
            "token_path": str(tmp_path / "err.npy"),
        },
    ]

    model = _PreHookModel(fail_on_call=1)
    res = W3W.run_bo8_manifest(jobs, refs, work_dir=tmp_path / "w", model=model, lang_ids=set())
    assert res["n_completed"] == 1
    assert res["n_failed"] == 1
    assert res["results"][0]["token_capture_mode"] == "pre_hook"
    assert res["results"][0]["token_shape"] == [8, 25]
    # Hook MUST be removed in finally for BOTH successful and failed generate() calls!
    assert hook_state["registered"] == 2
    assert hook_state["removed"] == 2
    assert len(model.audio_tokenizer.decode._hooks) == 0


def test_worker_resume_safe_and_corrupt_rerun(tmp_path: Path):
    ref_wav = _make_ref_wav(tmp_path / "ref.wav")
    refs = {"r1": {"ref_wav": str(ref_wav), "ref_text": "Kòfí bà fíé."}}
    jobs = [
        {
            "job_id": f"j{i}",
            "phase": "p3",
            "prompt_id": f"k{i}",
            "text": "Pápá yɛ́ àdùàné.",
            "ref_id": "r1",
            "seed": 10 + i,
            "save_tokens": True,
            "wav_path": str(tmp_path / f"j{i}.wav"),
            "token_path": str(tmp_path / f"j{i}.npy"),
        }
        for i in range(2)
    ]

    m1 = _FakeMockOmniVoice()
    r1 = W3W.run_bo8_manifest(jobs, refs, work_dir=tmp_path / "w", model=m1, lang_ids=set())
    assert r1["n_completed"] == 2 and len(m1.gen_calls) == 2

    # Second run skips both cached jobs without calling generate()
    m2 = _FakeMockOmniVoice()
    r2 = W3W.run_bo8_manifest(jobs, refs, work_dir=tmp_path / "w", model=m2, lang_ids=set())
    assert r2["n_skipped_cached"] == 2 and r2["n_completed"] == 0 and len(m2.gen_calls) == 0

    # Corrupt j1.npy -> only j1 reruns
    Path(jobs[1]["token_path"]).write_bytes(b"corrupt")
    m3 = _FakeMockOmniVoice()
    r3 = W3W.run_bo8_manifest(jobs, refs, work_dir=tmp_path / "w", model=m3, lang_ids=set())
    assert r3["n_skipped_cached"] == 1 and r3["n_completed"] == 1 and len(m3.gen_calls) == 1
    assert W3W.is_valid_token_npy(jobs[1]["token_path"])


def test_worker_generation_config_fallback_and_voiced_retry(tmp_path: Path):
    class _FakeGenConfig:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    class _StrictSigModel(_FakeMockOmniVoice):
        def generate(
            self,
            text: str,
            language: str | None = None,
            voice_clone_prompt: Any = None,
            speed: float = 1.0,
            duration: float | None = None,
            generation_config: Any = None,
        ) -> list[np.ndarray]:
            idx = len(self.gen_calls)
            self.gen_calls.append(
                {
                    "text": text,
                    "speed": speed,
                    "duration": duration,
                    "generation_config": generation_config,
                }
            )
            if self.silent_first_call and idx == 0:
                return [np.zeros(24000, dtype=np.float32)]
            return [_synth_voiced_segments([(0.8, 190.0)], sr=24000, amp=0.25)]

    ref_wav = _make_ref_wav(tmp_path / "ref.wav")
    refs = {"r1": {"ref_wav": str(ref_wav), "ref_text": "Kòfí bà fíé."}}
    jobs = [
        {
            "job_id": "cf_retry",
            "phase": "phase4_cf40",
            "prompt_id": "mp_08__orig",
            "text": "Kòfí bà fíé.",
            "ref_id": "r1",
            "seed": 42,
            "class_temperature": 0.35,
            "guidance_scale": 2.0,
            "denoise": False,
            "min_duration_s": 2.8,
            "min_voiced_frac": 0.35,
            "max_retries": 2,
            "save_tokens": False,
            "wav_path": str(tmp_path / "cf_retry.wav"),
        }
    ]
    model = _StrictSigModel(silent_first_call=True)
    res = W3W.run_bo8_manifest(
        jobs,
        refs,
        work_dir=tmp_path / "w",
        model=model,
        lang_ids=set(),
        generation_config_cls=_FakeGenConfig,
    )
    assert res["n_completed"] == 1
    assert res["n_retries_total"] == 1
    assert res["results"][0]["retry_count"] == 1
    assert res["results"][0]["voiced_frac_check"] >= 0.35
    gc_obj = model.gen_calls[0]["generation_config"]
    assert isinstance(gc_obj, _FakeGenConfig)
    assert gc_obj.kw["class_temperature"] == 0.35
    assert gc_obj.kw["denoise"] is False


# ---------------------------------------------------------------------------
# 3. Scorer, Commanded-Tone, Selector, Anti-Leakage & Support Gate Tests
# ---------------------------------------------------------------------------
def test_asr_completeness_last3_and_bigram_repeat_excess():
    ref = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam. Kyiniiɛ etwitwa ɔmo ho ehyia."
    # Exact match
    m_ok = W3S.compute_asr_completeness_metrics(ref, ref)
    assert m_ok["last_3_word_recall"] == 1.0
    assert m_ok["max_bigram_repeat_excess"] == 0

    # k1-style tail truncation (dropped entire last sentence)
    hyp_trunc = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam."
    m_trunc = W3S.compute_asr_completeness_metrics(ref, hyp_trunc)
    assert m_trunc["last_3_word_recall"] == 0.0

    # k41-style mid-utterance loop ("baako kuta adeɛ wɔ ne nsam" duplicated twice)
    hyp_loop = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam. Baako kuta adeɛ wɔ ne nsam. Kyiniiɛ etwitwa ɔmo ho ehyia."
    m_loop = W3S.compute_asr_completeness_metrics(ref, hyp_loop)
    assert m_loop["max_bigram_repeat_excess"] == 1

    # Legitimate ref reduplication ("sisi sisi") should NOT trigger repeat excess
    ref_redup = "Aborɔfo ne abibifo bi tete hɔ nnuan sisi sisi so"
    m_redup = W3S.compute_asr_completeness_metrics(ref_redup, ref_redup)
    assert m_redup["max_bigram_repeat_excess"] == 0


def test_score_commanded_tone_alignment_matches_vs_inverted():
    sr = 24000
    toned_text = "pápàpápà"  # 4 TBUs: H, L, H, L
    wav_match = _synth_voiced_segments(
        [(0.18, 225.0), (0.18, 145.0), (0.18, 225.0), (0.18, 145.0)],
        sr=sr,
        amp=0.22,
        gap_s=0.04,
    )
    wav_invert = _synth_voiced_segments(
        [(0.18, 145.0), (0.18, 225.0), (0.18, 145.0), (0.18, 225.0)],
        sr=sr,
        amp=0.22,
        gap_s=0.04,
    )
    m_match = W3S.score_commanded_tone_alignment(wav_match, sr, toned_text)
    m_inv = W3S.score_commanded_tone_alignment(wav_invert, sr, toned_text)

    assert m_match["cmd_tone_bacc_2class"] >= 0.90
    assert m_match["cmd_hl_delta_st"] > 3.0
    assert m_inv["cmd_tone_bacc_2class"] <= 0.10
    assert m_inv["cmd_hl_delta_st"] < -3.0


def _clean_candidate(job_id: str, prompt_id: str = "k100", **overrides: Any) -> dict[str, Any]:
    row = {
        "job_id": job_id,
        "prompt_id": prompt_id,
        "k": 100,
        "slot": 0,
        "ref_id": "waxal_s3_twi_728",
        "wav_path": f"/tmp/{job_id}.wav",
        "error": "",
        "cer_pct": 5.5,
        "secondary_cer_pct": 6.0,
        "len_ratio": 1.00,
        "opening_word_recall": 1.0,
        "tail_char_cer_18": 0.0,
        "last_3_word_recall": 1.0,
        "max_bigram_repeat_excess": 0,
        "pitch_glitch_rate": 0.0015,
        "octave_jump_count": 0,
        "hnr_db": 17.2,
        "spectral_slope_db_khz": -6.0,
        "tail_max_20ms_drop_db": 12.0,
        "artic_rate_nuclei_s": 4.70,
        "rf_range_st": 13.2,
        "rf_resid_sd": 3.85,
        "voiced_frac": 0.68,
        "pause_ratio": 0.19,
        "fast_burst_pct": 9.0,
        "hf412_to_mid_db": -19.5,
        "cmd_tone_bacc_2class": 0.80,
        "cmd_hl_delta_st": 3.2,
        "audiobox_pq": 7.5,
        "audiobox_ce": 6.8,
        "wavlm_sv_cos": 0.85,
        "tier4_all_pass": True,
        "tier4_pass_count": 6,
    }
    row.update(overrides)
    return row


def test_bo8_hard_gates_and_soft_penalty_fallback():
    # Candidate A passes all Selector v2 hard gates; B fails octave_jump_count; C fails tail cliff;
    # D fails real loop (excess=2 > 1); E fails tail_char_cer_18 (> 45.0)
    c_good = _clean_candidate("c_good", cmd_tone_bacc_2class=0.78, cer_pct=6.5, hnr_db=13.2, spectral_slope_db_khz=-7.4, artic_rate_nuclei_s=5.45, max_bigram_repeat_excess=1)
    c_oct = _clean_candidate("c_oct", octave_jump_count=1, cmd_tone_bacc_2class=0.99, cer_pct=1.0)
    c_cliff = _clean_candidate("c_cliff", tail_max_20ms_drop_db=34.7, cmd_tone_bacc_2class=0.99, cer_pct=1.0)
    c_loop = _clean_candidate("c_loop", max_bigram_repeat_excess=2, cmd_tone_bacc_2class=0.99, cer_pct=1.0)
    c_trunc = _clean_candidate("c_trunc", tail_char_cer_18=72.2, cmd_tone_bacc_2class=0.99, cer_pct=1.0)

    sel = W3S.select_bo8_winners([c_oct, c_cliff, c_loop, c_trunc, c_good])
    assert sel["n_hard_survived_groups"] == 1
    assert sel["n_soft_fallback_groups"] == 0
    assert sel["winners"][0]["job_id"] == "c_good"
    assert sel["winners"][0]["bo8_used_soft_fallback"] is False

    # Legacy last_3_word_recall_min is honored ONLY when explicitly passed in custom gates
    ge_default = W3S.evaluate_bo8_hard_gates(_clean_candidate("c_l3r_low", last_3_word_recall=0.33, tail_char_cer_18=10.0))
    assert ge_default["hard_gate_pass"] is True
    ge_legacy = W3S.evaluate_bo8_hard_gates(
        _clean_candidate("c_l3r_low", last_3_word_recall=0.33, tail_char_cer_18=10.0),
        gates={"last_3_word_recall_min": 0.67},
    )
    assert ge_legacy["hard_gate_pass"] is False
    assert "last_3_word_recall" in ge_legacy["hard_gate_failed_reasons"]

    # Penalized-rank soft-fallback (penFB): excludes catastrophic tail/loop defects when non-catastrophic exists
    s_mild = _clean_candidate("s_mild", prompt_id="k124", artic_rate_nuclei_s=4.10)  # 1 minor violation
    s_cat_tail = _clean_candidate("s_cat_tail", prompt_id="k124", tail_char_cer_18=66.7, cmd_tone_bacc_2class=0.99, cer_pct=1.0)
    s_bad = _clean_candidate("s_bad", prompt_id="k124", cer_pct=28.0, hnr_db=10.0, octave_jump_count=3)
    sel_fb = W3S.select_bo8_winners([s_bad, s_cat_tail, s_mild])
    assert sel_fb["n_soft_fallback_groups"] == 1
    assert sel_fb["winners"][0]["job_id"] == "s_mild"
    assert sel_fb["winners"][0]["bo8_used_soft_fallback"] is True


def test_selector_v2_tail_char_cer_short_utt_config_and_step31_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. compute_tail_char_cer tolerates Twi compound spacing while catching real truncations
    ref = "Saa aduane yi yɛ papa paa."
    hyp_merged = "saa aduane yi ye papapaa"
    assert W3S.compute_tail_char_cer(ref, hyp_merged) <= 15.0
    m_comp = W3S.compute_asr_completeness_metrics(ref, hyp_merged)
    assert "tail_char_cer_18" in m_comp and "last_3_word_recall" in m_comp
    assert m_comp["tail_char_cer_18"] <= 15.0

    ref_long = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam. Kyiniiɛ etwitwa ɔmo ho ehyia."
    hyp_trunc = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam."
    assert W3S.compute_tail_char_cer(ref_long, hyp_trunc) >= 60.0

    # 2. auto_short_utt_gates switches groups with ref_word_count <= 10 to CF40_SHORT_UTT_GATES
    c_short = _clean_candidate(
        "s1",
        prompt_id="short_01",
        ref_word_count=6,
        cer_pct=13.5,
        len_ratio=0.75,
        artic_rate_nuclei_s=3.4,
        rf_resid_sd=2.5,
    )
    sel_auto = W3S.select_bo8_winners([c_short], auto_short_utt_gates=True)
    assert sel_auto["n_hard_survived_groups"] == 1
    assert sel_auto["winners"][0]["bo8_gate_profile"] == "short_utt"
    sel_no_auto = W3S.select_bo8_winners([c_short], auto_short_utt_gates=False)
    assert sel_no_auto["n_hard_survived_groups"] == 0
    assert sel_no_auto["winners"][0]["bo8_gate_profile"] == "standard"

    # 3. load_selector_config validation
    cfg_p = tmp_path / "sel_v2.json"
    cfg_p.write_text(
        json.dumps(
            {
                "gates": {"hnr_db_min": 13.5, "artic_rate_range": [4.1, 5.6]},
                "short_gates": {"cer_abs_max": 16.0},
                "weights": {"asr": 0.25, "commanded_tone": 0.30, "voice_quality_sv": 0.25, "pacing": 0.20},
                "soft_penalty_weight": 0.15,
            }
        ),
        encoding="utf-8",
    )
    g, sg, w, spw = W3S.load_selector_config(cfg_p)
    assert g["hnr_db_min"] == 13.5
    assert g["artic_rate_range"] == (4.1, 5.6)
    assert sg["cer_abs_max"] == 16.0
    assert spw == pytest.approx(0.15)
    assert sum(w.values()) == pytest.approx(1.0)

    bad_cfg = tmp_path / "bad_sel.json"
    bad_cfg.write_text(json.dumps({"gates": {"tone_bacc_2class": 0.8}}), encoding="utf-8")
    with pytest.raises(ValueError):
        W3S.load_selector_config(bad_cfg)

    # 4. admit_raft_winners admission & reject reasons
    w_ok = _clean_candidate("p1_s0", prompt_id="p1", cer_pct=7.5)
    w_high_cer = _clean_candidate("p2_s0", prompt_id="p2", cer_pct=14.0, ref_word_count=6)
    w_soft_bad = _clean_candidate("p3_s0", prompt_id="p3", artic_rate_nuclei_s=3.2, cer_pct=8.0)
    sel_raft = W3S.select_bo8_winners([w_ok, w_high_cer, w_soft_bad])
    adm = W3S.admit_raft_winners(sel_raft, max_soft_penalty=1.5, max_winner_cer=12.0, require_hard_pass=False)
    assert adm["n_admitted"] == 1
    assert adm["n_rejected"] == 2
    by_pid = {r["prompt_id"]: r for r in adm["winners"]}
    assert by_pid["p1"]["raft_admitted"] is True
    assert by_pid["p2"]["raft_admitted"] is False and "cer_exceeded" in by_pid["p2"]["raft_reject_reason"]
    assert by_pid["p3"]["raft_admitted"] is False and "soft_penalty_exceeded" in by_pid["p3"]["raft_reject_reason"]

    # 5. summarize-step31 CLI & promotion gates
    passing_eval = {
        "tone_bacc_2class": 0.728,
        "unit_r": 0.495,
        "cer_pct": 7.8,
        "tier4_on_means_pass": 6,
        "tier4_clip_all_pass_rate": 0.4333,
        "pitch_glitch_rate": 0.0029,
        "hnr_db": 16.1,
        "octave_jump_total": 2,
        "slices": {"asante_24": {"tone_bacc_2class": 0.735}},
    }
    passing_cf = {"flip_accuracy": 0.85, "no_voiced_f0_count": 0, "n_pairs_valid": 40, "n_pairs_total": 40}
    weak_eval = {**passing_eval, "tone_bacc_2class": 0.710, "cer_pct": 9.1, "octave_jump_total": 8}

    s300_ev_p = tmp_path / "s300_eval.json"
    s300_cf_p = tmp_path / "s300_cf.json"
    s200_ev_p = tmp_path / "s200_eval.json"
    s200_cf_p = tmp_path / "s200_cf.json"
    s300_ev_p.write_text(json.dumps(passing_eval), encoding="utf-8")
    s300_cf_p.write_text(json.dumps(passing_cf), encoding="utf-8")
    s200_ev_p.write_text(json.dumps(weak_eval), encoding="utf-8")
    s200_cf_p.write_text(json.dumps(passing_cf), encoding="utf-8")

    s31_out = tmp_path / "step31_out"
    rc = W3S.main(
        [
            "summarize-step31",
            "--out-dir",
            str(s31_out),
            "--raft-s300-eval",
            str(s300_ev_p),
            "--raft-s300-cf40",
            str(s300_cf_p),
            "--raft-s200-eval",
            str(s200_ev_p),
            "--raft-s200-cf40",
            str(s200_cf_p),
        ]
    )
    assert rc == 0
    s31_json = json.loads((s31_out / "step31_summary.json").read_text(encoding="utf-8"))
    s31_md = (s31_out / "step31_summary.md").read_text(encoding="utf-8")
    assert s31_json["verdict"] == "PROMOTE"
    assert s31_json["promoted_arm"] == "raft_s300"
    assert s31_json["gate_evaluations"]["raft_s300"]["all_pass"] is True
    assert s31_json["gate_evaluations"]["raft_s200"]["all_pass"] is False
    assert "PROMOTE" in s31_md and "`raft_s300`" in s31_md
    # Missing baseline fields on Arm D s300 stay None, are formatted as "—", and are N/A rather than failed
    arm_d_arm = s31_json["arms"]["arm_d_s300"]
    arm_d_ge = s31_json["gate_evaluations"]["arm_d_s300"]
    assert arm_d_arm["asante_24_tone_bacc_2class"] is None
    assert arm_d_arm["octave_jump_total"] is None
    assert set(arm_d_ge["na_gates"]) == {"pass_asante_24", "pass_octave_jumps"}
    assert "pass_asante_24" not in arm_d_ge["failed_gates"]
    assert "pass_octave_jumps" not in arm_d_ge["failed_gates"]
    assert arm_d_ge["n_evaluated"] == 9
    assert arm_d_ge["n_passed"] == 2
    as24_line = next(line for line in s31_md.splitlines() if "`asante_24`" in line)
    oct_line = next(line for line in s31_md.splitlines() if "`octave_jump_total`" in line)
    pass_line = next(line for line in s31_md.splitlines() if "Promotion Gates Passed" in line)
    assert "| — |" in as24_line
    assert "| — |" in oct_line
    assert "2/9 (2 —)" in pass_line

    # 6. score-raft-rollouts CLI end-to-end with mocked SingleLoadScorerBundle
    wav_r1 = tmp_path / "raft_p1_s0.wav"
    sf.write(
        str(wav_r1),
        _synth_voiced_segments([(0.20, 220.0), (0.20, 150.0), (0.20, 220.0), (0.20, 150.0)], sr=24000, gap_s=0.04),
        24000,
    )
    raft_manifest = tmp_path / "raft_manifest.json"
    raft_manifest.write_text(
        json.dumps(
            {
                "refs": {},
                "jobs": [
                    {
                        "job_id": "p1_s0",
                        "phase": "raft_rollout",
                        "prompt_id": "p1",
                        "slot": 0,
                        "ref_id": "waxal_s4_twi_968",
                        "seed": 42,
                        "text": "pápàpápà",
                        "untoned_text": "papapapa",
                        "wav_path": str(wav_r1),
                        "token_path": str(tmp_path / "p1_s0.npy"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    orig_bundle_cls = W3S.SingleLoadScorerBundle

    def _mock_bundle(*args: Any, **kwargs: Any) -> Any:
        kwargs["griot_transcribe_fn"] = lambda _w, _m: "papapapa"
        kwargs["enable_audiobox"] = False
        kwargs["enable_wavlm_sv"] = False
        return orig_bundle_cls(*args, **kwargs)

    monkeypatch.setattr(W3S, "SingleLoadScorerBundle", _mock_bundle)
    raft_out = tmp_path / "raft_scored"
    rc_raft = W3S.main(
        [
            "score-raft-rollouts",
            "--manifest",
            str(raft_manifest),
            "--out-dir",
            str(raft_out),
            "--device",
            "cpu",
            "--secondary-asr",
            "none",
            "--selector-config",
            str(cfg_p),
            "--raft-high-yield",
            "--max-soft-penalty",
            "1.5",
            "--max-winner-cer",
            "12.0",
            "--no-audiobox",
            "--no-wavlm-sv",
        ]
    )
    assert rc_raft == 0
    assert (raft_out / "raft_all_candidates.csv").is_file()
    assert (raft_out / "raft_winners.csv").is_file()
    raft_sum = json.loads((raft_out / "raft_selection_summary.json").read_text(encoding="utf-8"))
    assert raft_sum["n_candidates"] == 1
    assert raft_sum["n_winners"] == 1
    assert raft_sum["selector_config"]["raft_high_yield"] is True
    assert raft_sum["selector_config"]["gates"]["pitch_glitch_rate_max"] == pytest.approx(0.0055)


def test_worker_emits_pretrim_cliff_and_trim_ratio_telemetry(tmp_path: Path):
    class _CliffMockOmniVoice(_FakeMockOmniVoice):
        def generate(self, text: str, language: str | None = None, voice_clone_prompt: Any = None, **kwargs: Any) -> list[np.ndarray]:
            self.gen_calls.append({"text": text, **kwargs})
            # Return a brick-wall hard tail cliff with extra leading/trailing silence
            return [_synth_hard_tail_cliff_wav(sr=24000, amp=0.20)]

    ref_wav = _make_ref_wav(tmp_path / "ref.wav")
    refs = {"r1": {"ref_wav": str(ref_wav), "ref_text": "Kòfí bà fíé."}}
    tel_p = tmp_path / "worker_telemetry.jsonl"
    jobs = [
        {
            "job_id": "j_cliff",
            "phase": "raft_rollout",
            "prompt_id": "p001",
            "text": "Pápá yɛ́ àdùàné.",
            "ref_id": "r1",
            "seed": 42,
            "save_tokens": False,
            "wav_path": str(tmp_path / "j_cliff.wav"),
        }
    ]
    summary = W3W.run_bo8_manifest(
        jobs,
        refs,
        work_dir=tmp_path / "w",
        telemetry_path=tel_p,
        soften_tail_cliff=True,
        model=_CliffMockOmniVoice(),
        lang_ids=set(),
    )
    assert summary["n_completed"] == 1
    row = summary["results"][0]
    tel_row = json.loads(tel_p.read_text(encoding="utf-8").strip().splitlines()[0])
    for rec in (row, tel_row):
        assert rec["raw_is_hard_tail_cliff"] is True
        assert rec["raw_tail_max_20ms_drop_db"] > 25.0
        assert rec["is_hard_tail_cliff"] is False
        assert rec["tail_max_20ms_drop_db"] <= 25.0
        assert rec["trim_removed_s"] >= 0.0
        assert 0.0 < rec["trim_kept_ratio"] <= 1.0
    assert summary["raw_is_hard_tail_cliff"] is True
    assert summary["n_raw_hard_tail_cliff"] == 1
    assert summary["raw_tail_max_20ms_drop_db"] > 25.0
    assert summary["trim_removed_s"] >= 0.0
    assert 0.0 < summary["trim_kept_ratio"] <= 1.0


def test_selector_v2_identical_winners_with_or_without_prepopulated_tail_char_cer():
    """P1-3 regression: live pre-populated tail_char_cer_18 and offline lazy replay must pick identical winners."""
    # Mirrors k027 tie-break case: both pass hard gates, equal last_3_word_recall=1.0, different tail_char_cer_18
    ref_txt = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam."
    hyp_a = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ nsam."  # slightly higher tail CER (~17-22%), higher tone
    hyp_b = "Nnipa nnan bi gyinagyina baabi. Baako kuta adeɛ wɔ ne nsam."  # 0% tail CER, lower CER, weaker tone
    c_a_offline = _clean_candidate(
        "k027_s2",
        prompt_id="k027",
        slot=2,
        text=ref_txt,
        untoned_text=ref_txt,
        hyp_griot=hyp_a,
        cer_pct=11.27,
        secondary_cer_pct=10.5,
        len_ratio=1.00,
        last_3_word_recall=1.0,
        opening_word_recall=1.0,
        cmd_tone_bacc_2class=0.84,
        cmd_hl_delta_st=3.4,
        rf_range_st=13.25,
        rf_resid_sd=4.05,
        hnr_db=16.0,
        pitch_glitch_rate=0.0020,
        hf412_to_mid_db=-18.0,
        audiobox_pq=7.8,
        audiobox_ce=6.8,
        wavlm_sv_cos=0.84,
        artic_rate_nuclei_s=4.65,
        pause_ratio=0.22,
        fast_burst_pct=9.0,
    )
    c_b_offline = _clean_candidate(
        "k027_s7",
        prompt_id="k027",
        slot=7,
        text=ref_txt,
        untoned_text=ref_txt,
        hyp_griot=hyp_b,
        cer_pct=10.56,
        secondary_cer_pct=10.0,
        len_ratio=0.95,
        last_3_word_recall=1.0,
        opening_word_recall=0.8,
        cmd_tone_bacc_2class=0.68,
        cmd_hl_delta_st=1.4,
        rf_range_st=13.90,
        rf_resid_sd=3.85,
        hnr_db=16.8,
        pitch_glitch_rate=0.0015,
        hf412_to_mid_db=-20.0,
        audiobox_pq=7.2,
        audiobox_ce=6.2,
        wavlm_sv_cos=0.88,
        artic_rate_nuclei_s=4.80,
        pause_ratio=0.19,
        fast_burst_pct=7.0,
    )
    # Remove tail_char_cer_18 to simulate offline Step 3.0 CSV replay
    c_a_offline.pop("tail_char_cer_18", None)
    c_b_offline.pop("tail_char_cer_18", None)
    # Also include a real truncation candidate that MUST still fail hard gate in both modes
    c_trunc_offline = _clean_candidate(
        "k027_s0",
        prompt_id="k027",
        slot=0,
        text=ref_txt,
        untoned_text=ref_txt,
        hyp_griot="Nnipa nnan bi gyinagyina baabi.",
        cer_pct=2.0,
        cmd_tone_bacc_2class=0.99,
        cmd_hl_delta_st=5.0,
        last_3_word_recall=1.0,
    )
    c_trunc_offline.pop("tail_char_cer_18", None)

    offline_rows = [c_trunc_offline, c_a_offline, c_b_offline]
    live_rows = [
        {**r, "tail_char_cer_18": W3S.compute_tail_char_cer(r["untoned_text"], r["hyp_griot"], n_chars=18)}
        for r in offline_rows
    ]
    assert live_rows[0]["tail_char_cer_18"] > 45.0
    assert live_rows[1]["tail_char_cer_18"] != live_rows[2]["tail_char_cer_18"]

    sel_offline = W3S.select_bo8_winners(offline_rows)
    sel_live = W3S.select_bo8_winners(live_rows)

    assert sel_offline["n_hard_survived_groups"] == sel_live["n_hard_survived_groups"] == 1
    assert sel_offline["winners"][0]["job_id"] == sel_live["winners"][0]["job_id"] == "k027_s2"
    assert sel_offline["winners"][0]["rank_asr"] == sel_live["winners"][0]["rank_asr"]
    assert sel_offline["winners"][0]["bo8_composite_score"] == sel_live["winners"][0]["bo8_composite_score"]
    # Truncation candidate must still fail tail_char_cer_18 hard gate in both modes
    trunc_off = next(r for r in sel_offline["annotated_candidates"] if r["job_id"] == "k027_s0")
    trunc_live = next(r for r in sel_live["annotated_candidates"] if r["job_id"] == "k027_s0")
    assert trunc_off["hard_gate_pass"] is False and "tail_char_cer_18" in trunc_off["hard_gate_failed_reasons"]
    assert trunc_live["hard_gate_pass"] is False and "tail_char_cer_18" in trunc_live["hard_gate_failed_reasons"]


def test_score_bo8_k1_deduplicates_eval30_and_corpus_griot_asr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P2-5b: K=1 score-bo8 reuses single-take paired Eval-30 and corpus Griot ASR once instead of 3x."""
    sr = 24000
    real_dir = tmp_path / "real_wavs"
    real_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = tmp_path / "cand_wavs"
    cand_dir.mkdir(parents=True, exist_ok=True)

    sig_hl = _synth_voiced_segments([(0.20, 220.0), (0.20, 150.0), (0.20, 220.0), (0.20, 150.0)], sr=sr, gap_s=0.04)
    for k in (100, 106):
        sf.write(str(real_dir / f"{k:03d}.wav"), sig_hl, sr)
        sf.write(str(cand_dir / f"k{k:03d}_s0.wav"), sig_hl, sr)

    sentences_p = tmp_path / "eval_sentences.json"
    sentences_p.write_text(
        json.dumps(
            [
                {"k": 100, "id": "k100", "text": "papapapa"},
                {"k": 106, "id": "k106", "text": "papapapa"},
            ]
        ),
        encoding="utf-8",
    )
    manifest_p = tmp_path / "k1_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "refs": {},
                "jobs": [
                    {
                        "job_id": "k100_s0",
                        "phase": "eval30_k1",
                        "prompt_id": "k100",
                        "k": 100,
                        "slot": 0,
                        "ref_id": "r1",
                        "seed": 11,
                        "text": "pápàpápà",
                        "untoned_text": "papapapa",
                        "wav_path": str(cand_dir / "k100_s0.wav"),
                    },
                    {
                        "job_id": "k106_s0",
                        "phase": "eval30_k1",
                        "prompt_id": "k106",
                        "k": 106,
                        "slot": 0,
                        "ref_id": "r1",
                        "seed": 12,
                        "text": "pápàpápà",
                        "untoned_text": "papapapa",
                        "wav_path": str(cand_dir / "k106_s0.wav"),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    orig_bundle_cls = W3S.SingleLoadScorerBundle

    def _mock_bundle(*args: Any, **kwargs: Any) -> Any:
        kwargs["griot_transcribe_fn"] = lambda _w, _m: "papapapa"
        kwargs["enable_audiobox"] = False
        kwargs["enable_wavlm_sv"] = False
        return orig_bundle_cls(*args, **kwargs)

    call_counts = {"paired": 0, "oracle": 0, "corpus_asr": 0}
    orig_paired = W3S._score_paired_eval30_rows
    orig_oracle = W3S.select_oracle_bo8_upper_bound
    orig_corpus_asr = W3S.run_eval30_corpus_griot_asr

    def _counted_paired(*args: Any, **kwargs: Any) -> Any:
        call_counts["paired"] += 1
        return orig_paired(*args, **kwargs)

    def _counted_oracle(*args: Any, **kwargs: Any) -> Any:
        call_counts["oracle"] += 1
        return orig_oracle(*args, **kwargs)

    def _counted_corpus_asr(*args: Any, **kwargs: Any) -> Any:
        call_counts["corpus_asr"] += 1
        return orig_corpus_asr(*args, **kwargs)

    monkeypatch.setattr(W3S, "SingleLoadScorerBundle", _mock_bundle)
    monkeypatch.setattr(W3S, "_score_paired_eval30_rows", _counted_paired)
    monkeypatch.setattr(W3S, "select_oracle_bo8_upper_bound", _counted_oracle)
    monkeypatch.setattr(W3S, "run_eval30_corpus_griot_asr", _counted_corpus_asr)

    out_dir = tmp_path / "k1_out"
    rc = W3S.main(
        [
            "score-bo8",
            "--manifest", str(manifest_p),
            "--out-dir", str(out_dir),
            "--sentences", str(sentences_p),
            "--real-dir", str(real_dir),
            "--device", "cpu",
            "--secondary-asr", "none",
            "--no-audiobox",
            "--no-wavlm-sv",
        ]
    )
    assert rc == 0
    assert call_counts == {"paired": 1, "oracle": 0, "corpus_asr": 1}

    summary = json.loads((out_dir / "step30_summary.json").read_text(encoding="utf-8"))
    sg = summary["support_gate"]
    st = sg["single_take"]
    rf = sg["ref_free_bo8"]
    ora = sg["oracle_bo8"]
    assert st["set_name"] == "step30_single_take"
    assert rf["set_name"] == "step30_ref_free_bo8"
    assert ora["set_name"] == "oracle_bo8"
    assert ora["diagnostic_only"] is True
    for key in ("n_scored", "tone_bacc_2class", "unit_r", "cer_pct", "wer_pct", "hnr_db", "tier4_clip_all_pass_rate"):
        assert st[key] == rf[key] == ora[key]
    for csv_name, expected_set in (
        ("eval30_single_take_per_clip.csv", "step30_single_take"),
        ("eval30_ref_free_bo8_per_clip.csv", "step30_ref_free_bo8"),
        ("eval30_oracle_bo8_per_clip.csv", "oracle_bo8"),
    ):
        rows_csv = list(csv.DictReader((out_dir / csv_name).open(encoding="utf-8")))
        assert len(rows_csv) == 2
        assert all(r["set"] == expected_set for r in rows_csv)


def test_selector_config_overrides_propagate_to_catastrophic_and_raft_admission():
    """P2-6: overridden gate thresholds propagate to _is_catastrophic_defect and admit_raft_winners."""
    # Tightened tail_char_cer_18_max=20.0 flags tcer=30.0 as catastrophic in both fallback and admission
    c_tcer30 = _clean_candidate("c_t30", prompt_id="p_ov", artic_rate_nuclei_s=4.05, tail_char_cer_18=30.0, cmd_tone_bacc_2class=0.98, cer_pct=2.0)
    c_clean_fb = _clean_candidate("c_clean", prompt_id="p_ov", artic_rate_nuclei_s=4.05, tail_char_cer_18=10.0, cmd_tone_bacc_2class=0.70, cer_pct=7.0)
    assert W3S._is_catastrophic_defect(c_tcer30) is False
    assert W3S._is_catastrophic_defect(c_tcer30, gates={"tail_char_cer_18_max": 20.0}) is True

    sel_default = W3S.select_bo8_winners([c_tcer30, c_clean_fb])
    assert sel_default["winners"][0]["job_id"] == "c_t30"  # not catastrophic under default 45.0
    sel_tight = W3S.select_bo8_winners([c_tcer30, c_clean_fb], gates={"tail_char_cer_18_max": 20.0})
    assert sel_tight["winners"][0]["job_id"] == "c_clean"  # c_t30 excluded as catastrophic under 20.0

    # admit_raft_winners respects overridden thresholds (tightened tail_cer, relaxed octave & tail cliff)
    w_tcer30 = _clean_candidate("w_t30", prompt_id="p1", tail_char_cer_18=30.0, cer_pct=5.0)
    w_oct1_cliff28 = _clean_candidate("w_oc", prompt_id="p2", octave_jump_count=1, tail_max_20ms_drop_db=28.0, max_bigram_repeat_excess=2, cer_pct=5.0)
    sel_adm = W3S.select_bo8_winners(
        [w_tcer30, w_oct1_cliff28],
        gates={
            "tail_char_cer_18_max": 20.0,
            "max_bigram_repeat_excess_max": 2,
            "octave_jump_count_max": 1,
            "tail_max_20ms_drop_db_max": 30.0,
        },
    )
    adm_default = W3S.admit_raft_winners(sel_adm)
    by_p_def = {r["prompt_id"]: r for r in adm_default["winners"]}
    assert by_p_def["p2"]["raft_admitted"] is False
    assert "octave_jump" in by_p_def["p2"]["raft_reject_reason"]
    assert "hard_tail_cliff" in by_p_def["p2"]["raft_reject_reason"]
    assert "catastrophic_bigram_loop" in by_p_def["p2"]["raft_reject_reason"]

    adm_override = W3S.admit_raft_winners(
        sel_adm,
        gates={
            "tail_char_cer_18_max": 20.0,
            "max_bigram_repeat_excess_max": 2,
            "octave_jump_count_max": 1,
            "tail_max_20ms_drop_db_max": 30.0,
        },
    )
    by_p_ov = {r["prompt_id"]: r for r in adm_override["winners"]}
    assert by_p_ov["p1"]["raft_admitted"] is False
    assert "catastrophic_tail_cer" in by_p_ov["p1"]["raft_reject_reason"]
    assert by_p_ov["p2"]["raft_admitted"] is True
    assert by_p_ov["p2"]["raft_reject_reason"] == ""


def test_bo8_selector_strict_anti_leakage():
    """Mutating paired real-audio eval_v2 columns MUST have zero effect on reference-free Bo8 selection."""
    c1 = _clean_candidate(
        "c1",
        cmd_tone_bacc_2class=0.88,
        cmd_hl_delta_st=3.8,
        cer_pct=4.5,
        hnr_db=17.8,
        # Adversarial low real-audio paired metrics:
        tone_bacc_2class=0.10,
        unit_r=-0.90,
        frame_r=-0.80,
        locked_tone_bacc=0.10,
    )
    c2 = _clean_candidate(
        "c2",
        cmd_tone_bacc_2class=0.65,
        cmd_hl_delta_st=1.2,
        cer_pct=8.5,
        hnr_db=15.0,
        # Adversarial high real-audio paired metrics:
        tone_bacc_2class=0.99,
        unit_r=0.99,
        frame_r=0.99,
        locked_tone_bacc=0.99,
    )
    sel_a = W3S.select_bo8_winners([c1, c2])

    # Now flip the paired real-audio metrics completely
    c1_flip = {**c1, "tone_bacc_2class": 0.99, "unit_r": 0.99, "frame_r": 0.99, "locked_tone_bacc": 0.99}
    c2_flip = {**c2, "tone_bacc_2class": 0.10, "unit_r": -0.90, "frame_r": -0.80, "locked_tone_bacc": 0.10}
    sel_b = W3S.select_bo8_winners([c1_flip, c2_flip])

    assert sel_a["winners"][0]["job_id"] == "c1"
    assert sel_b["winners"][0]["job_id"] == "c1"
    assert sel_a["winners"][0]["bo8_composite_score"] == sel_b["winners"][0]["bo8_composite_score"]
    # Confirm paired eval_v2 fields were stripped from selector outputs
    assert "tone_bacc_2class" not in sel_a["winners"][0]
    assert "unit_r" not in sel_a["winners"][0]


def test_scorer_bundle_graceful_optional_fallback_and_batch_scoring(tmp_path: Path):
    wav1 = tmp_path / "c1.wav"
    wav2 = tmp_path / "c2.wav"
    sf.write(str(wav1), _synth_voiced_segments([(0.20, 220.0), (0.20, 150.0), (0.20, 220.0), (0.20, 150.0)], sr=24000, gap_s=0.04), 24000)
    sf.write(str(wav2), _synth_voiced_segments([(0.20, 150.0), (0.20, 220.0), (0.20, 150.0), (0.20, 220.0)], sr=24000, gap_s=0.04), 24000)

    bundle = W3S.SingleLoadScorerBundle(
        device="cpu",
        secondary_asr="none",
        enable_audiobox=True,   # gracefully falls back if audiobox_aesthetics not installed
        enable_wavlm_sv=False,
        enable_utmosv2=False,
        griot_transcribe_fn=lambda _w, _m: "papapapa",
    )
    assert bundle.active_scorers["griot_asr"] is True
    assert bundle.secondary_asr_active is False

    jobs = [
        {"job_id": "j1", "prompt_id": "k100", "k": 100, "ref_id": "r1", "text": "pápàpápà", "untoned_text": "papapapa", "wav_path": str(wav1)},
        {"job_id": "j2", "prompt_id": "k100", "k": 100, "ref_id": "r2", "text": "pápàpápà", "untoned_text": "papapapa", "wav_path": str(wav2)},
    ]
    scored = W3S.score_candidate_batch(jobs, {}, scorer_bundle=bundle)
    assert len(scored) == 2
    assert scored[0]["cer_pct"] == 0.0
    assert scored[0]["cmd_tone_bacc_2class"] > scored[1]["cmd_tone_bacc_2class"]
    ranked = W3S.summarize_sweep_groups(scored, sweep_key="ref_id")
    assert len(ranked) == 2
    assert ranked[0]["ref_id"] == "r1"
    bundle.close()


def test_support_gate_all_three_verdicts_and_ear_check_export(tmp_path: Path):
    strong_m = {"tone_bacc_2class": 0.735, "unit_r": 0.51, "cer_pct": 7.2, "tier4_clip_all_pass_rate": 0.60, "hnr_db": 16.8}
    weak_m = {"tone_bacc_2class": 0.705, "unit_r": 0.44, "cer_pct": 9.8, "tier4_clip_all_pass_rate": 0.20, "hnr_db": 15.5}

    g_strong = W3S.evaluate_support_gate(single_take_summary=weak_m, ref_free_bo8_summary=strong_m, oracle_bo8_summary=strong_m)
    assert g_strong["verdict"] == "STRONG_SUPPORT"

    g_oracle = W3S.evaluate_support_gate(single_take_summary=weak_m, ref_free_bo8_summary=weak_m, oracle_bo8_summary=strong_m)
    assert g_oracle["verdict"] == "ORACLE_ONLY_SUPPORT"

    g_none = W3S.evaluate_support_gate(single_take_summary=weak_m, ref_free_bo8_summary=weak_m, oracle_bo8_summary=weak_m)
    assert g_none["verdict"] == "NO_SUPPORT"

    # Markdown formatter runs cleanly
    md = W3S.format_step30_summary_md({"support_gate": g_strong, "active_scorers": {"griot_asr": True}})
    assert "STRONG_SUPPORT" in md and "Arm D" in md

    # Export all 7 matched ear-check WAVs (k100, k106, k172, k182, k189, k124, k011)
    winners = []
    singles = []
    for k in W3S.EAR_CHECK_KS_STEP30:
        w_p = tmp_path / f"bo8_k{k:03d}.wav"
        s_p = tmp_path / f"st_k{k:03d}.wav"
        sf.write(str(w_p), np.zeros(2400, dtype=np.float32), 24000)
        sf.write(str(s_p), np.zeros(2400, dtype=np.float32), 24000)
        winners.append({"k": k, "job_id": f"k{k:03d}_s2", "ref_id": "waxal_s3_twi_728", "slot": 2, "wav_path": str(w_p)})
        singles.append({"k": k, "job_id": f"k{k:03d}_s0", "ref_id": "waxal_s3_twi_728", "slot": 0, "wav_path": str(s_p)})

    ear_dir = tmp_path / "ear_test_wavs"
    ear_m = W3S.export_step30_ear_check_wavs(winners, ear_dir, single_take_rows=singles)
    assert len(ear_m["exported_bo8"]) == 7
    assert len(ear_m["exported_single_take"]) == 7
    assert ear_m["missing_bo8_ks"] == []
    assert (ear_dir / "ear_test_manifest.json").is_file()
    for k in (100, 106, 172, 182, 189, 124, 11):
        assert (ear_dir / f"k{k:03d}_step30_bo8.wav").is_file()


def test_cf40_scoring_and_no_voiced_f0_count(tmp_path: Path):
    sr = 24000
    # Pair 1: valid L -> H flip (+1) on middle window
    orig_1 = _synth_voiced_segments([(0.30, 190.0), (0.30, 145.0), (0.30, 190.0)], sr=sr, amp=0.22)
    cf_1 = _synth_voiced_segments([(0.30, 190.0), (0.30, 225.0), (0.30, 190.0)], sr=sr, amp=0.22)
    o1_p, c1_p = tmp_path / "p1_o.wav", tmp_path / "p1_c.wav"
    sf.write(str(o1_p), orig_1, sr)
    sf.write(str(c1_p), cf_1, sr)

    # Pair 2: silent collapse -> no_voiced_f0
    o2_p, c2_p = tmp_path / "p2_o.wav", tmp_path / "p2_c.wav"
    sf.write(str(o2_p), np.zeros(sr, dtype=np.float32), sr)
    sf.write(str(c2_p), np.zeros(sr, dtype=np.float32), sr)

    pairs = [
        {"id": "mp_05", "category": "lexical_minimal_pair", "target_word": "da", "flip_dirs": [1], "target_frac_window": [0.33, 0.67]},
        {"id": "mp_08", "category": "lexical_minimal_pair", "target_word": "ba", "flip_dirs": [-1], "target_frac_window": [0.33, 0.67]},
    ]
    res = W3S.score_cf40_pairs(
        pairs,
        orig_wav_map={"mp_05": o1_p, "mp_08": o2_p},
        cf_wav_map={"mp_05": c1_p, "mp_08": c2_p},
    )
    assert res["n_pairs_valid"] == 1
    assert res["no_voiced_f0_count"] == 1
    assert res["flip_accuracy"] == 1.0
    assert res["mean_signed_delta_f0_st"] > 3.0


# ---------------------------------------------------------------------------
# 3b. P1 & P2 Regression Tests (Audit Fix Verification)
# ---------------------------------------------------------------------------
def test_oracle_bo8_corpus_griot_asr_stages_clips_clears_stale_and_returns_cer(tmp_path: Path):
    sr = 24000
    real_wav_100 = tmp_path / "real_100.wav"
    real_wav_106 = tmp_path / "real_106.wav"
    cand_100_a = tmp_path / "cand_100_a.wav"
    cand_100_b = tmp_path / "cand_100_b.wav"
    cand_106_a = tmp_path / "cand_106_a.wav"

    sig_hl = _synth_voiced_segments([(0.20, 220.0), (0.20, 150.0), (0.20, 220.0), (0.20, 150.0)], sr=sr, gap_s=0.04)
    sig_lh = _synth_voiced_segments([(0.20, 150.0), (0.20, 220.0), (0.20, 150.0), (0.20, 220.0)], sr=sr, gap_s=0.04)
    for p, w in (
        (real_wav_100, sig_hl),
        (real_wav_106, sig_hl),
        (cand_100_a, sig_lh),
        (cand_100_b, sig_hl),
        (cand_106_a, sig_hl),
    ):
        sf.write(str(p), w, sr)

    candidates = [
        {"job_id": "k100_s0", "prompt_id": "k100", "k": 100, "slot": 0, "ref_id": "r1", "wav_path": str(cand_100_a), "cer_pct": 4.0},
        {"job_id": "k100_s1", "prompt_id": "k100", "k": 100, "slot": 1, "ref_id": "r1", "wav_path": str(cand_100_b), "cer_pct": 2.0},
        {"job_id": "k106_s0", "prompt_id": "k106", "k": 106, "slot": 0, "ref_id": "r1", "wav_path": str(cand_106_a), "cer_pct": 3.0},
    ]
    real_audio_map = {100: real_wav_100, 106: real_wav_106}
    ora_clips, ora_summary = W3S.select_oracle_bo8_upper_bound(candidates, real_audio_map)
    assert len(ora_clips) == 2
    assert ora_summary["n_scored"] == 2
    for row in ora_clips:
        assert row.get("wav_path") == row.get("cand_wav")
        assert Path(str(row["wav_path"])).is_file()

    # Pre-populate a stale WAV in _asr_stage_wavs and verify it gets cleared before re-staging
    asr_out = tmp_path / "asr_oracle_bo8"
    stage_dir = asr_out / "_asr_stage_wavs"
    stage_dir.mkdir(parents=True, exist_ok=True)
    stale_file = stage_dir / "999.wav"
    sf.write(str(stale_file), np.zeros(2400, dtype=np.float32), sr)
    assert stale_file.is_file()

    sentences = [
        {"k": 100, "id": "k100", "text": "papa ye aduane"},
        {"k": 106, "id": "k106", "text": "kofi ba fie"},
    ]
    bundle = W3S.SingleLoadScorerBundle(
        device="cpu",
        secondary_asr="none",
        enable_audiobox=False,
        enable_wavlm_sv=False,
        enable_utmosv2=False,
        griot_transcribe_fn=lambda _w, sent: str(sent.get("text") or ""),
    )
    try:
        res = W3S.run_eval30_corpus_griot_asr(ora_clips, sentences, asr_out, bundle)
    finally:
        bundle.close()

    assert not stale_file.exists()
    assert (stage_dir / "100.wav").is_file()
    assert (stage_dir / "106.wav").is_file()
    assert res is not None
    assert res["cer_pct"] is not None
    assert res["cer_pct"] == 0.0
    assert res["n_scored"] == 2

    # Also verify cand_wav fallback when wav_path is absent
    ora_cand_only = [{k: v for k, v in r.items() if k != "wav_path"} for r in ora_clips]
    bundle2 = W3S.SingleLoadScorerBundle(
        device="cpu",
        secondary_asr="none",
        enable_audiobox=False,
        enable_wavlm_sv=False,
        enable_utmosv2=False,
        griot_transcribe_fn=lambda _w, sent: str(sent.get("text") or ""),
    )
    try:
        res2 = W3S.run_eval30_corpus_griot_asr(ora_cand_only, sentences, tmp_path / "asr_cand_only", bundle2)
    finally:
        bundle2.close()
    assert res2 is not None and res2["n_scored"] == 2 and res2["cer_pct"] == 0.0


def test_score_audiobox_passes_tensor_never_string_and_logs_runtime_errors(tmp_path: Path):
    torch = pytest.importorskip("torch")
    wav_p = tmp_path / "sample.wav"
    ref_p = tmp_path / "ref.wav"
    sig = _synth_voiced_segments([(0.30, 195.0)], sr=24000, amp=0.20)
    sf.write(str(wav_p), sig, 24000)
    sf.write(str(ref_p), sig, 24000)

    seen_payloads: list[Any] = []

    class _FakeAudioboxPredictor:
        def forward(self, batch: list[dict[str, Any]]) -> list[dict[str, float]]:
            seen_payloads.append(batch)
            return [{"PQ": 7.42, "CE": 6.31}]

    bundle = W3S.SingleLoadScorerBundle(
        device="cpu",
        secondary_asr="none",
        enable_audiobox=False,
        enable_wavlm_sv=False,
        enable_utmosv2=False,
        griot_transcribe_fn=lambda _w, _m: "",
    )
    bundle._audiobox_predictor = _FakeAudioboxPredictor()
    bundle.active_scorers["audiobox_aesthetics"] = True

    pq, ce = bundle.score_audiobox(wav_p)
    assert pq == pytest.approx(7.42)
    assert ce == pytest.approx(6.31)
    assert len(seen_payloads) == 1
    item = seen_payloads[0][0]
    assert not isinstance(item["path"], (str, Path))
    assert isinstance(item["path"], torch.Tensor)
    assert item["path"].ndim == 2
    assert item["path"].shape == (1, len(sig))
    assert item["path"].dtype == torch.float32
    assert item["sample_rate"] == 24000

    # Runtime exception populates scorer_errors["audiobox_aesthetics_runtime"]
    class _FailingAudioboxPredictor:
        def forward(self, _batch: Any) -> Any:
            raise RuntimeError("audiobox_boom_first")

    bundle._audiobox_predictor = _FailingAudioboxPredictor()
    pq_err, ce_err = bundle.score_audiobox(wav_p)
    assert pq_err is None and ce_err is None
    assert "audiobox_boom_first" in bundle.scorer_errors.get("audiobox_aesthetics_runtime", "")

    # Also verify runtime errors in score_wavlm_sv and score_utmosv2 are recorded
    bundle.active_scorers["wavlm_sv"] = True
    bundle._wavlm_fn = lambda _w, _r: (_ for _ in ()).throw(ValueError("wavlm_boom"))
    assert bundle.score_wavlm_sv(wav_p, ref_p) is None
    assert "wavlm_boom" in bundle.scorer_errors.get("wavlm_sv_runtime", "")

    bundle.active_scorers["utmosv2"] = True
    bundle._utmos_fn = lambda _w: (_ for _ in ()).throw(RuntimeError("utmos_boom"))
    assert bundle.score_utmosv2(wav_p) is None
    assert "utmos_boom" in bundle.scorer_errors.get("utmosv2_runtime", "")
    bundle.close()


def test_mms_secondary_asr_eager_adapter_warm_load_and_runtime_error_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Case 1: Adapter warm-load failure during __init__ disables secondary_asr_mms cleanly
    class _FailingWarmLoadMMS:
        def __init__(self, _lora: Any, _device: str) -> None:
            self.model = SimpleNamespace(to=lambda _dev: None)

        def supports(self, lang: str) -> bool:
            return lang == "aka"

        def _set_lang(self, _lang: str) -> None:
            raise OSError("adapter_download_failed")

    monkeypatch.setattr(W3S.ASR, "MMS", _FailingWarmLoadMMS)
    b_fail = W3S.SingleLoadScorerBundle(
        device="cpu",
        secondary_asr="mms",
        enable_audiobox=False,
        enable_wavlm_sv=False,
        enable_utmosv2=False,
        griot_transcribe_fn=lambda _w, _m: "papapapa",
    )
    assert b_fail.active_scorers["secondary_asr_mms"] is False
    assert b_fail.secondary_asr_active is False
    assert "adapter_download_failed" in b_fail.scorer_errors.get("secondary_asr_mms", "")
    b_fail.close()

    # Case 2: Warm-load succeeds -> moves model to device -> runtime error in transcribe_secondary
    # returns None and logs scorer_errors["secondary_asr_mms_runtime"] without crashing score_candidate_batch
    events: list[str] = []

    class _RuntimeFailMMS:
        def __init__(self, _lora: Any, _device: str) -> None:
            self.model = SimpleNamespace(to=lambda dev: events.append(f"to:{dev}"))

        def supports(self, lang: str) -> bool:
            return lang == "aka"

        def _set_lang(self, lang: str) -> None:
            events.append(f"set_lang:{lang}")

        def transcribe(self, _wav: np.ndarray, _lang: str) -> str:
            raise RuntimeError("mms_cuda_device_mismatch")

    monkeypatch.setattr(W3S.ASR, "MMS", _RuntimeFailMMS)
    b_rt = W3S.SingleLoadScorerBundle(
        device="cpu",
        secondary_asr="mms",
        enable_audiobox=False,
        enable_wavlm_sv=False,
        enable_utmosv2=False,
        griot_transcribe_fn=lambda _w, _m: "papapapa",
    )
    assert b_rt.active_scorers["secondary_asr_mms"] is True
    assert events == ["set_lang:aka", "to:cpu"]

    wav_p = tmp_path / "clip.wav"
    sf.write(
        str(wav_p),
        _synth_voiced_segments([(0.20, 220.0), (0.20, 150.0), (0.20, 220.0), (0.20, 150.0)], sr=24000, gap_s=0.04),
        24000,
    )
    scored = W3S.score_candidate_batch(
        [{"job_id": "j1", "prompt_id": "k100", "k": 100, "text": "pápàpápà", "untoned_text": "papapapa", "wav_path": str(wav_p)}],
        {},
        scorer_bundle=b_rt,
    )
    assert len(scored) == 1
    assert scored[0]["error"] == ""
    assert scored[0]["cer_pct"] == 0.0
    assert scored[0]["secondary_hyp"] == ""
    assert math.isnan(scored[0]["secondary_cer_pct"])
    assert "mms_cuda_device_mismatch" in b_rt.scorer_errors.get("secondary_asr_mms_runtime", "")
    b_rt.close()


def test_select_cf40_matched_slot_winners_enforces_matching_and_anti_leakage():
    # mp_01 has:
    #   - slot 0 matched (r1, seed=100): modest ref-free quality
    #   - slot 1 matched (r1, seed=201): strongest joint ref-free quality
    #   - slot 2 cross-speaker mismatch (orig=r1, cf=r2): MUST be rejected!
    #   - slot 3 unmatched (orig only, no cf) & slot 4 unmatched (cf only, no orig): MUST be rejected!
    #   - slot 5 seed mismatch (orig seed=600, cf seed=601): MUST be rejected!
    rows = [
        _clean_candidate(
            "mp01_orig_s0", prompt_id="mp_01__orig", slot=0, ref_id="r1", seed=100,
            wav_path="/tmp/mp01_o_s0.wav", cer_pct=9.0, cmd_tone_bacc_2class=0.70, voiced_frac=0.60,
            signed_delta_f0_st=99.0, flip_direction_correct=True, raw_delta_f0_st=99.0,
        ),
        _clean_candidate(
            "mp01_cf_s0", prompt_id="mp_01__cf", slot=0, ref_id="r1", seed=100,
            wav_path="/tmp/mp01_c_s0.wav", cer_pct=9.0, cmd_tone_bacc_2class=0.70, voiced_frac=0.60,
            signed_delta_f0_st=99.0, flip_direction_correct=True, raw_delta_f0_st=99.0,
        ),
        _clean_candidate(
            "mp01_orig_s1", prompt_id="mp_01__orig", slot=1, ref_id="r1", seed=201,
            wav_path="/tmp/mp01_o_s1.wav", cer_pct=2.0, cmd_tone_bacc_2class=0.92, voiced_frac=0.78,
            signed_delta_f0_st=-99.0, flip_direction_correct=False, raw_delta_f0_st=-99.0,
        ),
        _clean_candidate(
            "mp01_cf_s1", prompt_id="mp_01__cf", slot=1, ref_id="r1", seed=201,
            wav_path="/tmp/mp01_c_s1.wav", cer_pct=2.0, cmd_tone_bacc_2class=0.92, voiced_frac=0.78,
            signed_delta_f0_st=-99.0, flip_direction_correct=False, raw_delta_f0_st=-99.0,
        ),
        # Cross-speaker mismatch on slot 2 (better ref-free scores, MUST NOT be paired!)
        _clean_candidate(
            "mp01_orig_s2", prompt_id="mp_01__orig", slot=2, ref_id="r1", seed=302,
            wav_path="/tmp/mp01_o_s2.wav", cer_pct=0.0, cmd_tone_bacc_2class=1.0, voiced_frac=0.95,
        ),
        _clean_candidate(
            "mp01_cf_s2", prompt_id="mp_01__cf", slot=2, ref_id="r2", seed=302,
            wav_path="/tmp/mp01_c_s2.wav", cer_pct=0.0, cmd_tone_bacc_2class=1.0, voiced_frac=0.95,
        ),
        # Cross-slot orphans (orig in slot 3, cf in slot 4 -> MUST NOT pair across slots!)
        _clean_candidate(
            "mp01_orig_s3", prompt_id="mp_01__orig", slot=3, ref_id="r1", seed=403,
            wav_path="/tmp/mp01_o_s3.wav", cer_pct=0.0, cmd_tone_bacc_2class=1.0, voiced_frac=0.95,
        ),
        _clean_candidate(
            "mp01_cf_s4", prompt_id="mp_01__cf", slot=4, ref_id="r1", seed=403,
            wav_path="/tmp/mp01_c_s4.wav", cer_pct=0.0, cmd_tone_bacc_2class=1.0, voiced_frac=0.95,
        ),
        # Seed mismatch on slot 5 -> MUST NOT pair!
        _clean_candidate(
            "mp01_orig_s5", prompt_id="mp_01__orig", slot=5, ref_id="r1", seed=600,
            wav_path="/tmp/mp01_o_s5.wav", cer_pct=0.0, cmd_tone_bacc_2class=1.0, voiced_frac=0.95,
        ),
        _clean_candidate(
            "mp01_cf_s5", prompt_id="mp_01__cf", slot=5, ref_id="r1", seed=601,
            wav_path="/tmp/mp01_c_s5.wav", cer_pct=0.0, cmd_tone_bacc_2class=1.0, voiced_frac=0.95,
        ),
    ]

    sel_a = W3S.select_cf40_matched_slot_winners(rows)
    assert sel_a["n_matched_pairs"] == 1
    assert sel_a["max_matched_slots"] == 2  # only slot 0 and slot 1 are genuinely matched
    assert sel_a["n_rejected_unmatched_rows"] == 6
    w = sel_a["winners"][0]
    assert w["mp_id"] == "mp_01"
    assert w["slot"] == 1
    assert w["ref_id"] == "r1"
    assert w["seed"] == 201
    assert w["orig"]["slot"] == w["cf"]["slot"] == 1
    assert w["orig"]["ref_id"] == w["cf"]["ref_id"] == "r1"
    assert w["orig"]["seed"] == w["cf"]["seed"] == 201
    assert sel_a["orig_wav_map"]["mp_01"] == "/tmp/mp01_o_s1.wav"
    assert sel_a["cf_wav_map"]["mp_01"] == "/tmp/mp01_c_s1.wav"
    assert sel_a["baseline_orig_wav_map"]["mp_01"] == "/tmp/mp01_o_s0.wav"
    assert sel_a["baseline_cf_wav_map"]["mp_01"] == "/tmp/mp01_c_s0.wav"
    # Confirm counterfactual F0 delta columns were stripped
    assert "signed_delta_f0_st" not in w["orig"]
    assert "flip_direction_correct" not in w["cf"]

    # Mutating all counterfactual F0 delta columns must leave selection & composite score bit-identical
    rows_flipped = []
    for r in rows:
        rf = dict(r)
        if "signed_delta_f0_st" in rf:
            rf["signed_delta_f0_st"] = -float(rf["signed_delta_f0_st"])
            rf["flip_direction_correct"] = not bool(rf["flip_direction_correct"])
        rows_flipped.append(rf)
    sel_b = W3S.select_cf40_matched_slot_winners(rows_flipped)
    assert sel_b["winners"][0]["slot"] == sel_a["winners"][0]["slot"]
    assert sel_b["winners"][0]["joint_composite_score"] == sel_a["winners"][0]["joint_composite_score"]

    # Cross-slot-only mp_02 must produce zero matched pairs
    only_cross = [
        _clean_candidate("mp02_o_s0", prompt_id="mp_02__orig", slot=0, ref_id="r1", seed=10),
        _clean_candidate("mp02_c_s1", prompt_id="mp_02__cf", slot=1, ref_id="r1", seed=10),
    ]
    sel_cross = W3S.select_cf40_matched_slot_winners(only_cross)
    assert sel_cross["n_matched_pairs"] == 0
    assert sel_cross["winners"] == []


def test_tail_cliff_catches_intermediate_frame_and_leaves_natural_decay_bit_exact():
    sr = 24000
    frame_len = int(round(0.010 * sr))
    t_f = np.arange(frame_len, dtype=np.float64) / float(sr)
    unit = np.sin(2.0 * math.pi * 200.0 * t_f)
    urms = float(np.sqrt(np.mean(unit**2)))

    # Intermediate-frame cliff: -22 -> -33 -> -65 -> -100 dBFS (11 dB first step, 43 dB 20 ms drop)
    mid_dbs = [-22.0] * 35 + [-22.0, -33.0, -65.0, -100.0, -100.0, -100.0, -100.0]
    mid_wav = np.concatenate(
        [np.zeros(4 * frame_len, dtype=np.float32)]
        + [(unit * ((10.0 ** (db / 20.0)) / urms)).astype(np.float32) for db in mid_dbs]
    )
    m_mid = W2.measure_tail_cliff_db(mid_wav, sr)
    assert m_mid["is_hard_tail_cliff"] is True
    assert m_mid["tail_max_20ms_drop_db"] >= 40.0
    assert m_mid["tail_post_drop_db"] < -75.0

    # Softening eliminates the intermediate-frame cliff cleanly (no ghost pulse in trail pad)
    soft_mid = W2.trim_generated_audio_f32(mid_wav, sr, soften_tail_cliff=True, tail_cliff_fade_ms=25.0)
    m_soft_mid = W2.measure_tail_cliff_db(soft_mid, sr)
    assert m_soft_mid["is_hard_tail_cliff"] is False
    assert m_soft_mid["tail_max_20ms_drop_db"] <= 25.0

    # Post-speech_end trail-pad ghost pulse case (-22 -> -45 -> -80 -> -100 dBFS) must not re-attack
    mid_ghost_dbs = [-22.0] * 35 + [-22.0, -45.0, -80.0, -100.0, -100.0, -100.0, -100.0]
    mid_ghost_wav = np.concatenate(
        [np.zeros(4 * frame_len, dtype=np.float32)]
        + [(unit * ((10.0 ** (db / 20.0)) / urms)).astype(np.float32) for db in mid_ghost_dbs]
    )
    soft_ghost = W2.trim_generated_audio_f32(mid_ghost_wav, sr, soften_tail_cliff=True, tail_cliff_fade_ms=25.0)
    m_soft_ghost = W2.measure_tail_cliff_db(soft_ghost, sr)
    assert m_soft_ghost["is_hard_tail_cliff"] is False
    assert m_soft_ghost["tail_max_20ms_drop_db"] <= 25.0

    # Loud brick-wall endings (-10 to -14 dBFS) must also soften cleanly below the 25 dB/20ms gate
    for loud_db in (-10.0, -12.0, -14.0):
        loud_dbs = [loud_db] * 35 + [-100.0] * 6
        loud_wav = np.concatenate(
            [np.zeros(4 * frame_len, dtype=np.float32)]
            + [(unit * ((10.0 ** (db / 20.0)) / urms)).astype(np.float32) for db in loud_dbs]
        )
        soft_loud = W2.trim_generated_audio_f32(loud_wav, sr, soften_tail_cliff=True, tail_cliff_fade_ms=25.0)
        m_soft_loud = W2.measure_tail_cliff_db(soft_loud, sr)
        assert m_soft_loud["is_hard_tail_cliff"] is False
        assert m_soft_loud["tail_max_20ms_drop_db"] <= 25.0

    # Normal naturally decaying clips (both room-noise floor and smooth decay to digital zero) are bit-exact
    for nat_dbs in (
        [-20.0] * 30 + [-24.0, -29.0, -35.0, -41.0, -47.0, -53.0, -58.0, -58.0, -58.0, -58.0],
        [-20.0] * 30 + [-24.0, -29.0, -35.0, -42.0, -50.0, -60.0, -72.0, -85.0, -100.0, -100.0],
    ):
        nat_wav = np.concatenate(
            [np.zeros(4 * frame_len, dtype=np.float32)]
            + [(unit * ((10.0 ** (db / 20.0)) / urms)).astype(np.float32) for db in nat_dbs]
        )
        assert W2.measure_tail_cliff_db(nat_wav, sr)["is_hard_tail_cliff"] is False
        out_off = W2.trim_generated_audio_f32(nat_wav, sr, soften_tail_cliff=False)
        out_on = W2.trim_generated_audio_f32(nat_wav, sr, soften_tail_cliff=True, tail_cliff_fade_ms=25.0)
        assert len(out_off) == len(out_on)
        assert float(np.max(np.abs(out_on - out_off))) == 0.0


def test_worker_multi_chunk_token_capture_concatenates_axis1(tmp_path: Path):
    class _ChunkedMockOmniVoice(_FakeMockOmniVoice):
        def generate(self, text: str, language: str | None = None, voice_clone_prompt: Any = None, **kwargs: Any) -> list[np.ndarray]:
            self.gen_calls.append({"text": text, **kwargs})
            t1, t2 = 18, 27
            c1 = np.full((1, 8, t1), 11, dtype=np.int32)
            c2 = np.full((1, 8, t2), 22, dtype=np.int32)
            w1 = self.audio_tokenizer.decode(c1)
            w2 = self.audio_tokenizer.decode(c2)
            return [np.concatenate([w1, w2])]

    ref_wav = _make_ref_wav(tmp_path / "ref.wav")
    refs = {"r1": {"ref_wav": str(ref_wav), "ref_text": "Kòfí bà fíé."}}
    tok_p = tmp_path / "chunked.npy"
    wav_p = tmp_path / "chunked.wav"
    jobs = [
        {
            "job_id": "j_chunked",
            "phase": "phase3",
            "prompt_id": "k100",
            "text": "Pápá yɛ́ àdùàné.",
            "ref_id": "r1",
            "seed": 7,
            "save_tokens": True,
            "wav_path": str(wav_p),
            "token_path": str(tok_p),
        }
    ]
    res = W3W.run_bo8_manifest(jobs, refs, work_dir=tmp_path / "w", model=_ChunkedMockOmniVoice(), lang_ids=set())
    assert res["n_completed"] == 1
    assert res["n_token_captured"] == 1
    arr = np.load(tok_p)
    assert arr.shape == (8, 45)
    assert arr.dtype == np.int16
    assert np.all(arr[:, :18] == 11)
    assert np.all(arr[:, 18:] == 22)
    row = res["results"][0]
    assert row["token_chunks"] == 2
    assert row["token_meta"]["token_chunks"] == 2
    assert row["token_shape"] == [8, 45]


def test_format_step30_summary_md_preserves_zero_cer():
    gate = {
        "verdict": "STRONG_SUPPORT",
        "recommendation": "Proceed.",
        "arm_d_s300_baseline": W3S.ARM_D_S300_BASELINE,
        "single_take": {"tone_bacc_2class": 0.72, "unit_r": 0.48, "cer_pct": 0.0, "cer_pct_mean": 9.5, "hnr_db": 16.0, "pitch_glitch_rate": 0.001, "tier4_clip_all_pass_rate": 0.50},
        "ref_free_bo8": {"tone_bacc_2class": 0.75, "unit_r": 0.52, "cer_pct": 0.0, "cer_pct_mean": 8.4, "hnr_db": 17.0, "pitch_glitch_rate": 0.001, "tier4_clip_all_pass_rate": 0.60},
        "oracle_bo8": {"tone_bacc_2class": 0.79, "unit_r": 0.56, "cer_pct": 0.0, "cer_pct_mean": 7.3, "hnr_db": 17.5, "pitch_glitch_rate": 0.001, "tier4_clip_all_pass_rate": 0.70},
    }
    md = W3S.format_step30_summary_md({"support_gate": gate, "active_scorers": {"griot_asr": True}})
    cer_line = next(line for line in md.splitlines() if "Griot `CER`" in line)
    assert "| 0.00% | **0.00%** | 0.00% |" in cer_line
    assert "9.50%" not in cer_line
    assert "8.40%" not in cer_line
    assert "7.30%" not in cer_line


# ---------------------------------------------------------------------------
# 4. Colab Notebook Static Verification (`stage3_wave3_step30_bo8_colab.ipynb`)
# ---------------------------------------------------------------------------
def test_step30_notebook_valid_json_py_compile_and_guardrails():
    nb_path = WORKTREE_ROOT / "stage3_wave3_step30_bo8_colab.ipynb"
    assert nb_path.is_file()
    raw_text = nb_path.read_text(encoding="utf-8")
    nb_json = json.loads(raw_text)
    nb = nbformat.reads(raw_text, as_version=4)
    assert len(nb.cells) >= 10
    assert nb_json["metadata"]["colab"]["gpuType"] == "L4"

    code_sources: list[str] = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            src = cell.source
            # Verify every code cell parses and compiles cleanly
            ast.parse(src)
            compile(src, f"{nb_path.name}#cell_{idx}", "exec")
            code_sources.append(src)

    all_code = "\n".join(code_sources)

    # Strict writable Drive root & ALL 8 read-only upstream roots enforced
    assert 'wave3_rl/step30_bo8_gate' in all_code
    for ro_root in (
        "tts_v22_adapt400",
        "tts_v2_sweetspot",
        "tts_v2_exposure",
        "tts_oracle_probe",
        "tone_tagger_v3",
        "step21_extractor_v2",
        "wave1_omnivoice",
        "refs",
    ):
        assert ro_root in all_code, f"Missing read-only root guard for {ro_root}"
    assert "assert len(READONLY_DRIVE_ROOTS) == 8" in all_code
    assert "_assert_not_readonly_drive_write" in all_code

    # Budget, L4 rate, locked denoise=False, Py3.13 patch
    assert "CU_CAP = 2.5" in all_code
    assert "L4_CU_RATE = 2.73" in all_code
    assert "DENOISE = False" in all_code
    assert "install-py313-patch" in all_code

    # All 6 candidate refs + twi_898 fallback + CF-40 min_duration_s=2.8 + auto-scaling CF40_BO_K + 7 ear ks
    for ref_tok in ("twi_968", "twi_1028", "twi_925", "twi_898", "twi_728", "twi_128", "native_asante"):
        assert ref_tok in all_code, f"Missing ref token {ref_tok}"
    assert "CF40_MIN_DURATION_S = 2.8" in all_code
    assert "CF40_MIN_VOICED_FRAC = 0.35" in all_code
    assert "CF40_BO_K = 8" in all_code and "CF40_BO_K = 4" in all_code and "CF40_BO_K = 1" in all_code
    assert "EAR_CHECK_KS = (100, 106, 172, 182, 189, 124, 11)" in all_code

    # Audit fixes: Cell 9 WAXAL ref cleaning, Cell 13 BEST_REF_1-locked CF40_SLOT_GRID,
    # try/finally Drive sync resilience, and Phase 3 n_token_captured check
    assert "W0._clean_waxal_ref_text(" in code_sources[4]  # Cell 9 (5th code cell)
    cell13_code = code_sources[6]  # Cell 13 (7th code cell)
    assert "CF40_SLOT_GRID" in cell13_code
    assert "BO8_SLOT_GRID[:CF40_BO_K]" not in cell13_code
    assert 'all(sc["ref_id"] == BEST_REF_1 for sc in CF40_SLOT_GRID)' in cell13_code
    assert cell13_code.count("finally:") >= 2
    assert "n_token_captured" in cell13_code

    # Execute settings cell guard assertions in an isolated namespace to verify zero collision
    ns: dict[str, Any] = {}
    exec(code_sources[0], ns)
    assert len(ns["READONLY_DRIVE_ROOTS"]) == 8
    assert ns["CU_CAP"] == 2.5
    assert ns["L4_CU_RATE"] == 2.73
    assert ns["DENOISE"] is False
    with pytest.raises(PermissionError):
        ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_V22_ADAPT400_ROOT']}/leak.json")
    with pytest.raises(PermissionError):
        ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_WAVE1_ROOT']}/leak.json")
    with pytest.raises(PermissionError):
        ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_REFS_ROOT']}/leak.wav")
