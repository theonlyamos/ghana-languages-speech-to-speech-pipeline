"""Pure-CPU unit & integration tests for Stage 3 Wave 1 OmniVoice-Ghana Eval Suite
(`scripts/stage3_wave1_omnivoice_eval.py`).

Run: pytest tests/test_stage3_wave1_omnivoice_eval.py -v
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import stage3_bakeoff as B  # noqa: E402
import stage3_wave0_probes as W0  # noqa: E402
import stage3_wave1_omnivoice_eval as W1  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic audio & mock OmniVoice / Torch helpers (pure CPU, deterministic)
# ---------------------------------------------------------------------------
def _synth_tonal_utterance(
    f0_targets_hz: list[float],
    sr: int = 24000,
    syl_dur: float = 0.14,
    gap: float = 0.04,
    amp: float = 0.25,
) -> np.ndarray:
    """Create a voiced harmonic multi-syllable waveform with controlled per-syllable F0."""
    formant_centers = [600.0, 1400.0, 2400.0, 900.0, 1900.0, 2900.0]
    chunks = [np.zeros(int(0.05 * sr), dtype=np.float32)]
    for idx, f0 in enumerate(f0_targets_hz):
        n = int(syl_dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        fc = formant_centers[idx % len(formant_centers)]
        sig = np.zeros(n, dtype=np.float64)
        for h in range(1, 13):
            freq = f0 * h
            if freq >= sr / 2 - 200:
                break
            gain = 0.3 / h + np.exp(-0.5 * ((freq - fc) / 220.0) ** 2)
            sig += gain * np.sin(2.0 * np.pi * freq * t)
        sig /= np.max(np.abs(sig)) + 1e-8
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.5
        chunks.append((amp * sig * env).astype(np.float32))
        chunks.append(np.zeros(int(gap * sr), dtype=np.float32))
    return np.concatenate(chunks)


def _tone_burst(dur_s: float, sr: int = 24000, freq_hz: float = 220.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float64) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class _FakeTensor:
    """Mimics a PyTorch bf16 tensor that requires `.detach().float().cpu().numpy()`."""

    def __init__(self, arr: np.ndarray, *, is_bf16: bool = True) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)
        self._is_bf16 = is_bf16

    def detach(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self._arr, is_bf16=False)

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        if self._is_bf16:
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._arr.copy()


class _FakeTorch:
    """Pure-CPU fake `torch` tracking `inference_mode()`, seeding, and CUDA cache clears."""

    bfloat16 = "torch.bfloat16"
    float32 = "torch.float32"

    def __init__(self, *, cuda_available: bool = True) -> None:
        self.in_inference_mode = False
        self.inference_mode_entries = 0
        self.seeds: list[int] = []
        self.empty_cache_calls = 0
        self.reset_peak_calls = 0
        self.sync_calls = 0
        self.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False),
        )
        self.cuda = self._make_cuda(cuda_available)

    def _make_cuda(self, avail: bool):
        parent = self

        class _Cuda:
            @staticmethod
            def is_available() -> bool:
                return avail

            @staticmethod
            def get_device_name(_idx: int = 0) -> str:
                return "Fake A100-SXM4-40GB"

            @staticmethod
            def manual_seed_all(s: int) -> None:
                parent.seeds.append(int(s))

            @staticmethod
            def empty_cache() -> None:
                parent.empty_cache_calls += 1

            @staticmethod
            def synchronize() -> None:
                parent.sync_calls += 1

            @staticmethod
            def reset_peak_memory_stats() -> None:
                parent.reset_peak_calls += 1

            @staticmethod
            def max_memory_allocated() -> int:
                return int(4.5 * (1024**3))

            @staticmethod
            def max_memory_reserved() -> int:
                return int(6.0 * (1024**3))

        return _Cuda()

    def manual_seed(self, s: int) -> None:
        self.seeds.append(int(s))

    @contextmanager
    def inference_mode(self):
        self.inference_mode_entries += 1
        prev = self.in_inference_mode
        self.in_inference_mode = True
        try:
            yield
        finally:
            self.in_inference_mode = prev


class _FakeOmniVoiceModel:
    """Mock OmniVoice model verifying `torch.inference_mode()`, `LANG_IDS`, and kwargs."""

    sampling_rate = 24000

    def __init__(
        self,
        *,
        fake_torch: _FakeTorch,
        lang_map_mod: Any,
        wav_fn: Any = None,
        clear_lang_after_call: bool = False,
        fail_on_text_substr: str | None = None,
    ) -> None:
        self.fake_torch = fake_torch
        self.lang_map_mod = lang_map_mod
        self.wav_fn = wav_fn
        self.clear_lang_after_call = clear_lang_after_call
        self.fail_on_text_substr = fail_on_text_substr
        self.vc_calls: list[dict[str, Any]] = []
        self.gen_calls: list[dict[str, Any]] = []

    def create_voice_clone_prompt(
        self,
        ref_audio: str,
        ref_text: str,
        preprocess_prompt: bool = True,
    ) -> dict[str, Any]:
        assert self.fake_torch.in_inference_mode is True, "create_voice_clone_prompt must run in torch.inference_mode()"
        rec = {
            "ref_audio": ref_audio,
            "ref_text": ref_text,
            "preprocess_prompt": preprocess_prompt,
            "in_inference_mode": self.fake_torch.in_inference_mode,
        }
        self.vc_calls.append(rec)
        return {"prompt_token": "fake_vc_prompt", **rec}

    def generate(
        self,
        text: str,
        language: str | None = None,
        voice_clone_prompt: Any = None,
        num_step: int = 32,
        guidance_scale: float = 2.0,
        speed: float = 1.0,
        t_shift: float = 0.1,
        denoise: bool = True,
        postprocess_output: bool = True,
        pad_duration: float = 0.1,
        fade_duration: float = 0.1,
    ) -> list[_FakeTensor]:
        assert self.fake_torch.in_inference_mode is True, "generate() must run in torch.inference_mode()"
        assert language in self.lang_map_mod.LANG_IDS, f"language {language!r} must be registered in LANG_IDS before generate()"
        if self.fail_on_text_substr and self.fail_on_text_substr in text:
            raise RuntimeError(f"Injected synth failure on text={text!r}")

        call = {
            "text": text,
            "language": language,
            "voice_clone_prompt": voice_clone_prompt,
            "num_step": num_step,
            "guidance_scale": guidance_scale,
            "speed": speed,
            "t_shift": t_shift,
            "denoise": denoise,
            "postprocess_output": postprocess_output,
            "pad_duration": pad_duration,
            "fade_duration": fade_duration,
            "in_inference_mode": self.fake_torch.in_inference_mode,
        }
        self.gen_calls.append(call)
        if self.clear_lang_after_call and language in self.lang_map_mod.LANG_IDS:
            self.lang_map_mod.LANG_IDS.discard(language)

        if self.wav_fn is not None:
            wav = self.wav_fn(call)
        else:
            # 1.2s leading silence + speech + 0.6s pause + speech + 1.5s trailing silence
            speech = _synth_tonal_utterance([210.0, 150.0, 220.0, 145.0], sr=24000)
            wav = np.concatenate(
                [
                    np.zeros(int(1.2 * 24000), dtype=np.float32),
                    speech,
                    np.zeros(int(0.6 * 24000), dtype=np.float32),
                    speech,
                    np.zeros(int(1.5 * 24000), dtype=np.float32),
                ]
            )
        return [_FakeTensor(wav, is_bf16=True)]


def _make_locked30_eval_fixture(root: Path) -> tuple[Path, Path, Path, dict[str, tuple[Path, Path]]]:
    """Create a complete 30-clip fixture using the real Locked 30 clip IDs from eval_sentences_30.json."""
    real_sents = B.load_sentences(W1.DEFAULT_SENTENCES)
    sents_path = root / "eval_sentences_30.json"
    B.write_json_atomic(sents_path, real_sents)

    real_dir = root / "real_wavs"
    real_dir.mkdir(parents=True, exist_ok=True)
    tonal_ref = _synth_tonal_utterance([220.0, 145.0, 225.0, 140.0, 215.0, 142.0], sr=24000)
    for s in real_sents:
        k = int(s["k"])
        sf.write(real_dir / f"{k:03d}.wav", tonal_ref, 24000)

    # Synthetic dual-baseline CSV matching stage3_eval_gate / stage3_bakeoff contract
    rows = []
    for bset, base_val in (("f5v2_ref_bible", 0.518), ("f5v2_ref_waxal_s4", 0.499)):
        for s in real_sents:
            rows.append({"set": bset, "k": int(s["k"]), "id": str(s["id"]), "tone_bacc": base_val})
    base_csv = root / "baseline_f5v2_per_clip.csv"
    pd.DataFrame(rows).to_csv(base_csv, index=False)

    # Create 3 reference WAV+TXT pairs (waxal_s4, twi_968, bible)
    refs_dir = root / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    ref_wav_sig = np.concatenate(
        [np.zeros(4800, dtype=np.float32), _tone_burst(1.2, sr=24000, amp=0.05), np.zeros(4800, dtype=np.float32)]
    )
    refs: dict[str, tuple[Path, Path]] = {}
    for name, txt in (
        ("waxal_s4", "Wiem nsakraeɛ ho nkaebɔ a ɛfa da a wiem bɛyɛ hye."),
        ("twi_968", "Yɛn nyinaa bɛkɔ fie nnɛ anwummere."),
        ("bible", "Na Salomo kasaa kyerɛɛ Israel nyinaa."),
    ):
        wp = refs_dir / f"{name}.wav"
        tp = refs_dir / f"{name}.txt"
        sf.write(wp, ref_wav_sig, 24000)
        tp.write_text(txt + "\n", encoding="utf-8")
        refs[name] = (wp, tp)

    return sents_path, real_dir, base_csv, refs


# ---------------------------------------------------------------------------
# 1. Constants & Venv-Split Import Hygiene
# ---------------------------------------------------------------------------
def test_constants_and_venv_split_import_hygiene():
    assert W1.SCREEN_10_KS == (41, 45, 58, 61, 86, 100, 125, 172, 189, 194)
    assert W1.CLEAN_EAR_6_KS == (100, 102, 106, 172, 182, 189)
    assert W1.EAR_TEST_EXPORT_KS == (100, 102, 106, 172, 182, 189, 137, 153, 211)
    assert W1.MULTISEED_SEEDS == (42, 137, 2026)
    assert set(W1.SCREEN_10_KS).isdisjoint(set(W1.FANTE_KS))

    locked_ks = {int(s["k"]) for s in B.load_sentences(W1.DEFAULT_SENTENCES)}
    assert set(W1.SCREEN_10_KS).issubset(locked_ks)
    assert set(W1.CLEAN_EAR_6_KS).issubset(locked_ks)
    assert set(W1.EAR_TEST_EXPORT_KS).issubset(locked_ks)

    # Verify top-level import stays clean for BOTH OmniVoice venv and base Colab Python
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r}); "
        "import stage3_wave1_omnivoice_eval; "
        "banned = [m for m in ('torch', 'omnivoice', 'peft', 'parselmouth', 'librosa', 'pandas') if m in sys.modules]; "
        "assert not banned, f'Unexpected top-level imports: {banned}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. trim_generated_audio_f32 (Wave 0 18.3s duration bloat fix)
# ---------------------------------------------------------------------------
def test_trim_generated_audio_f32_edges_noise_floor_and_internal_pause():
    sr = 24000
    # -46 dBFS noise floor at edges (upstream -50 dBFS fails to trim this; -40 dBFS must strip it)
    rng = np.random.default_rng(123)
    noise_amp = 10.0 ** (-46.0 / 20.0)
    lead_noise = (noise_amp * rng.standard_normal(int(1.0 * sr))).astype(np.float32)
    trail_noise = (noise_amp * rng.standard_normal(int(1.2 * sr))).astype(np.float32)
    seg1 = _tone_burst(0.50, sr=sr, freq_hz=220.0, amp=0.25)
    long_pause = np.zeros(int(0.70 * sr), dtype=np.float32)   # 700 ms > 280 ms -> compress to 200 ms
    seg2 = _tone_burst(0.40, sr=sr, freq_hz=260.0, amp=0.25)
    short_pause = np.zeros(int(0.20 * sr), dtype=np.float32)  # 200 ms <= 280 ms -> keep untouched
    seg3 = _tone_burst(0.30, sr=sr, freq_hz=190.0, amp=0.25)

    raw = np.concatenate([lead_noise, seg1, long_pause, seg2, short_pause, seg3, trail_noise])
    assert abs(len(raw) / sr - 4.30) < 1e-3

    trimmed = W1.trim_generated_audio_f32(
        raw,
        sr,
        edge_thresh_db=-40.0,
        lead_pad_ms=40.0,
        trail_pad_ms=60.0,
        max_internal_pause_ms=280.0,
        target_internal_pause_ms=200.0,
        frame_ms=10.0,
    )
    assert trimmed.dtype == np.float32
    assert trimmed.ndim == 1
    assert np.isfinite(trimmed).all()

    # Expected: 0.04 (lead) + 0.50 + 0.20 (compressed) + 0.40 + 0.20 (short kept) + 0.30 + 0.06 (trail) = 1.70 s
    trimmed_dur = len(trimmed) / sr
    assert abs(trimmed_dur - 1.70) < 0.03, f"Expected ~1.70s, got {trimmed_dur:.3f}s"

    # 10 ms edge fade-in / fade-out keeps endpoints smooth near zero
    assert abs(float(trimmed[0])) < 1e-6
    assert abs(float(trimmed[-1])) < 1e-6


def test_trim_generated_audio_f32_edge_cases():
    sr = 24000
    # Empty waveform
    empty = W1.trim_generated_audio_f32(np.zeros(0, dtype=np.float32), sr)
    assert len(empty) == 0 and empty.dtype == np.float32

    # All-silent waveform: preserved cleanly without collapsing to 0 samples
    silent = np.zeros(int(0.5 * sr), dtype=np.float32)
    out_sil = W1.trim_generated_audio_f32(silent, sr)
    assert len(out_sil) == len(silent) and out_sil.dtype == np.float32

    # Stereo (N, 2) and non-finite cleanup
    mono = np.concatenate([np.zeros(int(0.4 * sr), dtype=np.float32), _tone_burst(0.3, sr=sr), np.zeros(int(0.4 * sr), dtype=np.float32)])
    stereo = np.stack([mono, mono], axis=1)
    stereo[10, 0] = np.nan
    out_st = W1.trim_generated_audio_f32(stereo, sr)
    assert out_st.ndim == 1 and np.isfinite(out_st).all()
    assert abs(len(out_st) / sr - 0.40) < 0.03  # 0.04 + 0.30 + 0.06 = 0.40 s


# ---------------------------------------------------------------------------
# 3. LANG_IDS Registration + torch.inference_mode() + Model Loaders
# ---------------------------------------------------------------------------
def test_lang_ids_registration_and_inference_mode_enforced_every_generate():
    fake_torch = _FakeTorch(cuda_available=True)
    lang_map = types.SimpleNamespace(LANG_IDS={"tw", "en"})
    # Clear language after each generate() call to prove we re-register before EVERY call
    model = _FakeOmniVoiceModel(
        fake_torch=fake_torch,
        lang_map_mod=lang_map,
        clear_lang_after_call=True,
    )

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ref_wav = root / "twi_968.wav"
        sf.write(ref_wav, _tone_burst(1.0, sr=24000, amp=0.05), 24000)

        sents = [
            {"k": 41, "id": "s41", "text": "Nnipa nnan bi gyinagyina baabi."},
            {"k": 100, "id": "s100", "text": "Nipakuo a wɔgyina sinitwabea."},
        ]
        cond_clean = {
            "condition": "zs_twi968_denoise_off",
            "stage": "phase0_ablate_zs",
            "eval_split": "screen_10",
            "mode": "zero_shot",
            "ckpt_tag": "zs_s45000",
            "checkpoint_dir": "/fake/checkpoint-45000",
            "ref_name": "waxal_s4_twi_968",
            "ref_wav": str(ref_wav),
            "ref_text": "Yɛn nyinaa bɛkɔ fie.",
            "ref_target_dbfs": -20.0,
            "language": "twi-asante",
            "denoise": False,
            "clean_trim": True,
            "speed": 1.0,
            "num_step": 32,
            "guidance_scale": 2.0,
            "t_shift": 0.1,
            "seed": 42,
        }
        meta = W1.synthesize_condition_with_model(
            model=model,
            sr=24000,
            cond=cond_clean,
            sentences=sents,
            cond_dir=root / "cond_clean",
            device="cuda",
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )

        # 1 warmup + 2 sentences = 3 generate calls, 1 voice_clone_prompt call
        assert len(model.vc_calls) == 1
        assert len(model.gen_calls) == 3
        assert all(c["in_inference_mode"] for c in model.vc_calls)
        assert all(c["in_inference_mode"] for c in model.gen_calls)
        assert fake_torch.inference_mode_entries == 4  # 1 prompt + 3 generates

        # clean_trim=True passed postprocess_output=False, pad_duration=0.0, fade_duration=0.0
        for c in model.gen_calls:
            assert c["language"] == "twi-asante"
            assert c["denoise"] is False
            assert c["postprocess_output"] is False
            assert c["pad_duration"] == 0.0
            assert c["fade_duration"] == 0.0

        # Reference WAV was normalized to -20 dBFS
        assert abs(meta["ref_actual_dbfs"] - (-20.0)) < 0.25
        # Trimmed duration significantly shorter than raw bloated duration
        assert meta["mean_duration_secs"] < meta["mean_raw_duration_secs"] - 2.5
        assert meta["peak_vram_gb"] == 4.5
        assert meta["seed"] == 42
        assert meta["status"] == "ok"
        assert (root / "cond_clean" / "gen_meta.json").is_file()
        assert (root / "cond_clean" / "wavs" / "041.wav").is_file()
        assert (root / "cond_clean" / "wavs" / "100.wav").is_file()

        # Now test clean_trim=False (Wave 0 repro) passes postprocess_output=True and skips trimming
        model_raw = _FakeOmniVoiceModel(fake_torch=fake_torch, lang_map_mod=lang_map)
        cond_raw = {**cond_clean, "condition": "zs_waxal_s4_raw", "denoise": True, "clean_trim": False, "ref_target_dbfs": None}
        meta_raw = W1.synthesize_condition_with_model(
            model=model_raw,
            sr=24000,
            cond=cond_raw,
            sentences=sents,
            cond_dir=root / "cond_raw",
            device="cuda",
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        assert all(c["postprocess_output"] is True and c["denoise"] is True for c in model_raw.gen_calls)
        assert abs(meta_raw["mean_duration_secs"] - meta_raw["mean_raw_duration_secs"]) < 1e-4


def test_load_omnivoice_model_full_sft_zero_shot_and_lora_merge():
    fake_torch = _FakeTorch(cuda_available=True)
    lang_map = types.SimpleNamespace(LANG_IDS={"tw"})
    from_pretrained_calls: list[dict[str, Any]] = []
    lora_calls: list[dict[str, Any]] = []

    class FakeOmniVoiceCls:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs):
            from_pretrained_calls.append({"path": path, **kwargs})
            return types.SimpleNamespace(tag="base_model", path=path, sampling_rate=24000)

    def fake_load_lora(base: Any, lora_dir: str, merge: bool = False):
        lora_calls.append({"base_path": base.path, "lora_dir": lora_dir, "merge": merge})
        return types.SimpleNamespace(tag="merged_lora_model", lora_dir=lora_dir, sampling_rate=24000)

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        base_dir = root / "checkpoint-45000"
        sft_dir = root / "sft_snapshots" / "checkpoint-600"
        lora_dir = root / "lora_snapshots" / "checkpoint-750"
        for p in (base_dir, sft_dir, lora_dir):
            p.mkdir(parents=True)

        # Zero-shot / Full SFT loads directly with bfloat16 and load_asr=False
        m_sft, sr_sft, _ = W1.load_omnivoice_model(
            sft_dir,
            mode="full",
            device="cuda",
            omnivoice_cls=FakeOmniVoiceCls,
            lang_map_mod=lang_map,
            torch_mod=fake_torch,
        )
        assert m_sft.tag == "base_model"
        assert sr_sft == 24000
        assert "twi-asante" in lang_map.LANG_IDS
        assert from_pretrained_calls[-1] == {
            "path": str(sft_dir),
            "device_map": "cuda",
            "dtype": fake_torch.bfloat16,
            "load_asr": False,
        }

        # LoRA loads base checkpoint-45000 + load_lora_adapter(base, lora_dir, merge=True)
        m_lora, sr_lora, _ = W1.load_omnivoice_model(
            lora_dir,
            mode="lora",
            base_ckpt_dir=base_dir,
            device="cuda",
            omnivoice_cls=FakeOmniVoiceCls,
            load_lora_fn=fake_load_lora,
            lang_map_mod=lang_map,
            torch_mod=fake_torch,
        )
        assert m_lora.tag == "merged_lora_model"
        assert sr_lora == 24000
        assert from_pretrained_calls[-1]["path"] == str(base_dir)
        assert lora_calls[-1] == {
            "base_path": str(base_dir),
            "lora_dir": str(lora_dir),
            "merge": True,
        }


def test_generate_config_fallback_path():
    """If an OmniVoice version accepts only `generation_config`, `_call_omnivoice_generate` adapts."""
    captured: dict[str, Any] = {}

    class FakeGenConfig:
        def __init__(self, num_step=32, guidance_scale=2.0, denoise=True, postprocess_output=True, pad_duration=0.1, fade_duration=0.1):
            self.num_step = num_step
            self.guidance_scale = guidance_scale
            self.denoise = denoise
            self.postprocess_output = postprocess_output
            self.pad_duration = pad_duration
            self.fade_duration = fade_duration

    class ConfigOnlyModel:
        def generate(self, text: str, language: str, voice_clone_prompt=None, speed: float = 1.0, generation_config=None):
            captured.update({"text": text, "language": language, "speed": speed, "cfg": generation_config})
            return [np.zeros(2400, dtype=np.float32)]

    W1._call_omnivoice_generate(
        ConfigOnlyModel(),
        text="Akwaaba.",
        language="twi-asante",
        voice_clone_prompt=None,
        num_step=24,
        guidance_scale=1.8,
        speed=1.5,
        t_shift=0.1,
        denoise=False,
        clean_trim=True,
        gen_config_cls=FakeGenConfig,
    )
    assert captured["speed"] == 1.5
    assert captured["cfg"].denoise is False
    assert captured["cfg"].postprocess_output is False
    assert captured["cfg"].pad_duration == 0.0
    assert captured["cfg"].fade_duration == 0.0


# ---------------------------------------------------------------------------
# 4. Checkpoint Discovery & Grouping
# ---------------------------------------------------------------------------
def test_checkpoint_discovery_and_grouping():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        lora_root = root / "lora_snapshots"
        sft_root = root / "sft_snapshots"
        base_dir = root / "checkpoint-45000"
        base_dir.mkdir()

        # LoRA subdirs (out of lexicographical order to test numeric step sort + junk dir ignore)
        for name in ("checkpoint-1000", "checkpoint-250", "checkpoint-500"):
            p = lora_root / name
            p.mkdir(parents=True)
            (p / "adapter_config.json").write_text("{}", encoding="utf-8")
        (lora_root / "incomplete_dir").mkdir(parents=True)
        (lora_root / ".hidden_ckpt").mkdir(parents=True)
        (lora_root / ".hidden_ckpt" / "adapter_config.json").write_text("{}", encoding="utf-8")

        # Full SFT subdirs + unpruned LoRA trap (must NOT be classified as Full SFT!)
        for name in ("checkpoint-600", "checkpoint-200"):
            p = sft_root / name
            p.mkdir(parents=True)
            (p / "model.safetensors").write_bytes(b"weights")
            (p / "config.json").write_text("{}", encoding="utf-8")
        trap = sft_root / "checkpoint-999-lora-trap"
        trap.mkdir(parents=True)
        (trap / "model.safetensors").write_bytes(b"weights")
        (trap / "config.json").write_text("{}", encoding="utf-8")
        (trap / "adapter_config.json").write_text("{}", encoding="utf-8")

        loras = W1.discover_checkpoints(lora_root, mode="lora")
        sfts = W1.discover_checkpoints(sft_root, mode="full")

        assert [c["step"] for c in loras] == [250, 500, 1000]
        assert [c["ckpt_tag"] for c in loras] == ["lora_s250", "lora_s500", "lora_s1000"]
        assert [c["step"] for c in sfts] == [200, 600]
        assert [c["ckpt_tag"] for c in sfts] == ["sft_s200", "sft_s600"]

        # Build Stage A plan & verify checkpoint grouping
        plan = W1.build_screen_plan(
            out_dir=root / "stage_a",
            base_ckpt_dir=base_dir,
            twi968_wav=root / "twi968.wav",
            twi968_text="Twi 968.",
            bible_wav=root / "bible.wav",
            bible_text="Bible.",
            lora_snapshots_dir=lora_root,
            sft_snapshots_dir=sft_root,
            zs_ablation_summary={"recommended_denoise": True},
        )
        assert plan["recommended_denoise"] is True
        assert len(plan["conditions"]) == (3 + 2) * 2  # 5 ckpts x 2 refs = 10 conditions
        assert all(c["denoise"] is True and c["clean_trim"] is True for c in plan["conditions"])
        assert all(c["ks"] == list(W1.SCREEN_10_KS) for c in plan["conditions"])

        groups = W1.group_conditions_by_checkpoint(plan["conditions"])
        assert len(groups) == 5
        assert all(len(g_conds) == 2 for _, g_conds in groups)
        assert [key[0] for key, _ in groups] == ["lora", "lora", "lora", "full", "full"]


# ---------------------------------------------------------------------------
# 5. ablate-zs Denoise Selection & Duration Reduction Stats
# ---------------------------------------------------------------------------
def test_ablate_zs_denoise_selection_and_cer_guardrail():
    # Case A: denoise_off has higher 2-cl tone_bacc and passes CER <= 15%
    rec_d, reason, _ = W1.select_recommended_denoise(
        {
            "zs_twi968_denoise_off": {"status": "ok", "v2_tone_bacc_2class": 0.74, "v2_unit_r": 0.42, "cer_pct": 8.1},
            "zs_twi968_denoise_on": {"status": "ok", "v2_tone_bacc_2class": 0.71, "v2_unit_r": 0.45, "cer_pct": 7.9},
        }
    )
    assert rec_d is False
    assert "denoise_off" in reason

    # Case B: denoise_on has higher 2-cl tone_bacc and passes CER <= 15% -> chooses True
    rec_d, reason, _ = W1.select_recommended_denoise(
        {
            "zs_twi968_denoise_off": {"status": "ok", "v2_tone_bacc_2class": 0.70, "v2_unit_r": 0.40, "cer_pct": 8.5},
            "zs_twi968_denoise_on": {"status": "ok", "v2_tone_bacc_2class": 0.75, "v2_unit_r": 0.44, "cer_pct": 9.2},
        }
    )
    assert rec_d is True
    assert "denoise_on" in reason

    # Case C: denoise_on has higher tone_bacc BUT violates CER > 15% guardrail -> denoise_off wins!
    rec_d, reason, _ = W1.select_recommended_denoise(
        {
            "zs_twi968_denoise_off": {"status": "ok", "v2_tone_bacc_2class": 0.70, "v2_unit_r": 0.40, "cer_pct": 11.2},
            "zs_twi968_denoise_on": {"status": "ok", "v2_tone_bacc_2class": 0.82, "v2_unit_r": 0.55, "cer_pct": 18.4},
        }
    )
    assert rec_d is False
    assert "CER <= 15.0%" in reason

    # Case D: exact tie on both tone_bacc & unit_r prefers denoise=False (clean SFT parity)
    rec_d, _, _ = W1.select_recommended_denoise(
        {
            "zs_twi968_denoise_off": {"status": "ok", "v2_tone_bacc_2class": 0.72, "v2_unit_r": 0.40, "cer_pct": 9.0},
            "zs_twi968_denoise_on": {"status": "ok", "v2_tone_bacc_2class": 0.72, "v2_unit_r": 0.40, "cer_pct": 9.0},
        }
    )
    assert rec_d is False

    # Build full zs_ablation_summary and check duration reduction math
    results_obj = {
        "eval_split": "screen_10",
        "ks": list(W1.SCREEN_10_KS),
        "base_ckpt_dir": "/ckpts/checkpoint-45000",
        "winner": {"condition": "zs_twi968_denoise_off", "v2_tone_bacc_2class": 0.74},
        "counts": {"total": 5, "ok": 5, "errored": 0, "skipped": 0, "cer_guardrail_passed": 5},
        "conditions": [],
        "conditions_by_name": {
            "zs_waxal_s4_raw": {"status": "ok", "v2_tone_bacc_2class": 0.70, "v2_unit_r": 0.35, "cer_pct": 8.5, "mean_duration_secs": 18.30, "median_duration_secs": 17.90},
            "zs_waxal_s4_speed1p5_clean": {"status": "ok", "v2_tone_bacc_2class": 0.71, "v2_unit_r": 0.36, "cer_pct": 9.0, "mean_duration_secs": 9.40, "median_duration_secs": 9.10},
            "zs_twi968_denoise_off": {"status": "ok", "v2_tone_bacc_2class": 0.74, "v2_unit_r": 0.42, "cer_pct": 7.8, "mean_duration_secs": 7.32, "median_duration_secs": 7.16},
            "zs_twi968_denoise_on": {"status": "ok", "v2_tone_bacc_2class": 0.72, "v2_unit_r": 0.41, "cer_pct": 8.2, "mean_duration_secs": 7.50, "median_duration_secs": 7.30},
            "zs_bible_denoise_off": {"status": "ok", "v2_tone_bacc_2class": 0.69, "v2_unit_r": 0.33, "cer_pct": 8.9, "mean_duration_secs": 7.80, "median_duration_secs": 7.60},
        },
    }
    zs_sum = W1.build_zs_ablation_summary(results_obj)
    assert zs_sum["recommended_denoise"] is False
    assert zs_sum["recommended_ref"] == "waxal_s4_twi_968"
    assert abs(zs_sum["duration_reduction"]["mean_reduction_secs"] - 10.98) < 1e-3
    assert abs(zs_sum["duration_reduction"]["mean_reduction_pct"] - 60.0) < 0.1


# ---------------------------------------------------------------------------
# 6. build-promote-plan (Stage B) & build-multiseed-plan (Stage C)
# ---------------------------------------------------------------------------
def test_build_promote_plan_and_build_multiseed_plan_ranking_and_guardrail():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # 3 LoRA checkpoints + 3 Full SFT checkpoints on both refs; includes CER > 15% trap & unit_r tie-break
        screen_conds = [
            # LoRA s250: highest tone_bacc=0.85 BUT CER=21.0% (>15%) -> MUST NOT beat compliant LoRA!
            {"condition": "lora_s250_twi968", "status": "ok", "mode": "lora", "ckpt_tag": "lora_s250", "checkpoint_dir": "/ck/lora250", "base_ckpt_dir": "/ck/base", "step": 250, "ref_name": "waxal_s4_twi_968", "ref_wav": "/r/968.wav", "ref_text": "T968.", "denoise": False, "v2_tone_bacc_2class": 0.85, "v2_unit_r": 0.50, "cer_pct": 21.0},
            # LoRA s500 & s750 tie on tone_bacc=0.76 -> s750 wins #1 via unit_r=0.48 > 0.41
            {"condition": "lora_s500_twi968", "status": "ok", "mode": "lora", "ckpt_tag": "lora_s500", "checkpoint_dir": "/ck/lora500", "base_ckpt_dir": "/ck/base", "step": 500, "ref_name": "waxal_s4_twi_968", "ref_wav": "/r/968.wav", "ref_text": "T968.", "denoise": False, "v2_tone_bacc_2class": 0.76, "v2_unit_r": 0.41, "cer_pct": 9.1},
            {"condition": "lora_s500_bible", "status": "ok", "mode": "lora", "ckpt_tag": "lora_s500", "checkpoint_dir": "/ck/lora500", "base_ckpt_dir": "/ck/base", "step": 500, "ref_name": "bible", "ref_wav": "/r/bib.wav", "ref_text": "Bib.", "denoise": False, "v2_tone_bacc_2class": 0.73, "v2_unit_r": 0.39, "cer_pct": 9.5},
            {"condition": "lora_s750_twi968", "status": "ok", "mode": "lora", "ckpt_tag": "lora_s750", "checkpoint_dir": "/ck/lora750", "base_ckpt_dir": "/ck/base", "step": 750, "ref_name": "waxal_s4_twi_968", "ref_wav": "/r/968.wav", "ref_text": "T968.", "denoise": False, "v2_tone_bacc_2class": 0.76, "v2_unit_r": 0.48, "cer_pct": 8.4},
            # Full SFT: s400 (0.78) and s800 (0.75) beat s200 (0.71)
            {"condition": "sft_s200_twi968", "status": "ok", "mode": "full", "ckpt_tag": "sft_s200", "checkpoint_dir": "/ck/sft200", "step": 200, "ref_name": "waxal_s4_twi_968", "ref_wav": "/r/968.wav", "ref_text": "T968.", "denoise": False, "v2_tone_bacc_2class": 0.71, "v2_unit_r": 0.35, "cer_pct": 8.9},
            {"condition": "sft_s400_twi968", "status": "ok", "mode": "full", "ckpt_tag": "sft_s400", "checkpoint_dir": "/ck/sft400", "step": 400, "ref_name": "waxal_s4_twi_968", "ref_wav": "/r/968.wav", "ref_text": "T968.", "denoise": False, "v2_tone_bacc_2class": 0.78, "v2_unit_r": 0.46, "cer_pct": 7.9},
            {"condition": "sft_s800_twi968", "status": "ok", "mode": "full", "ckpt_tag": "sft_s800", "checkpoint_dir": "/ck/sft800", "step": 800, "ref_name": "waxal_s4_twi_968", "ref_wav": "/r/968.wav", "ref_text": "T968.", "denoise": False, "v2_tone_bacc_2class": 0.75, "v2_unit_r": 0.44, "cer_pct": 8.2},
        ]
        screen_results = {
            "base_ckpt_dir": "/ck/base",
            "recommended_denoise": False,
            "refs": {
                "waxal_s4_twi_968": {"wav": "/r/968.wav", "text": "T968."},
                "bible": {"wav": "/r/bib.wav", "text": "Bib."},
            },
            "conditions": screen_conds,
        }
        zs_summary = {
            "checkpoint_dir": "/ck/base",
            "recommended_denoise": False,
            "conditions": [
                {"condition": "zs_twi968_denoise_off", "status": "ok", "mode": "zero_shot", "checkpoint_dir": "/ck/base", "step": 45000, "denoise": False, "v2_tone_bacc_2class": 0.72, "v2_unit_r": 0.39, "cer_pct": 8.4},
            ],
        }

        prom = W1.build_promote_plan(
            screen_results=screen_results,
            zs_ablation_summary=zs_summary,
            out_dir=root / "stage_b",
            sentences_path=W1.DEFAULT_SENTENCES,
        )
        promoted_tags = [p["ckpt_tag"] for p in prom["promoted_checkpoints"]]
        assert promoted_tags == ["lora_s750", "lora_s500", "sft_s400", "sft_s800", "zs_s45000"]
        # 5 promoted checkpoints x 2 refs = 10 Locked-30 conditions
        assert len(prom["conditions"]) == 10
        assert prom["eval_split"] == "locked_30"
        assert len(prom["ks"]) == 30
        for ptag in promoted_tags:
            refs_for_tag = {c["ref_name"] for c in prom["conditions"] if c["ckpt_tag"] == ptag}
            assert refs_for_tag == {"waxal_s4_twi_968", "bible"}

        # Stage C: build-multiseed-plan from scored Stage B Locked-30 results
        promote_results = {
            "conditions": [
                {"condition": "full30_lora_s750_twi968", "status": "ok", "mode": "lora", "ckpt_tag": "lora_s750", "checkpoint_dir": "/ck/lora750", "base_ckpt_dir": "/ck/base", "step": 750, "ref_name": "waxal_s4_twi_968", "ref_wav_source": "/r/968.wav", "ref_text": "T968.", "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "v2_tone_bacc_2class": 0.81, "v2_unit_r": 0.51, "cer_pct": 18.2},
                {"condition": "full30_sft_s400_twi968", "status": "ok", "mode": "full", "ckpt_tag": "sft_s400", "checkpoint_dir": "/ck/sft400", "base_ckpt_dir": None, "step": 400, "ref_name": "waxal_s4_twi_968", "ref_wav_source": "/r/968.wav", "ref_text": "T968.", "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "v2_tone_bacc_2class": 0.79, "v2_unit_r": 0.49, "cer_pct": 7.6},
                {"condition": "full30_zs_s45000_twi968", "status": "ok", "mode": "zero_shot", "ckpt_tag": "zs_s45000", "checkpoint_dir": "/ck/base", "base_ckpt_dir": "/ck/base", "step": 45000, "ref_name": "waxal_s4_twi_968", "ref_wav_source": "/r/968.wav", "ref_text": "T968.", "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "v2_tone_bacc_2class": 0.72, "v2_unit_r": 0.39, "cer_pct": 8.4},
            ]
        }
        ms_plan = W1.build_multiseed_plan(
            promote_results=promote_results,
            out_dir=root / "stage_c",
            sentences_path=W1.DEFAULT_SENTENCES,
        )
        # sft_s400 wins because lora_s750 had CER=18.2% > 15%
        assert ms_plan["source_winner"]["condition"] == "full30_sft_s400_twi968"
        assert ms_plan["eval_split"] == "clean_ear_6"
        assert ms_plan["ks"] == list(W1.CLEAN_EAR_6_KS)
        assert ms_plan["seeds"] == [42, 137, 2026]
        assert [c["seed"] for c in ms_plan["conditions"]] == [42, 137, 2026]
        assert all(c["checkpoint_dir"] == "/ck/sft400" and c["ks"] == list(W1.CLEAN_EAR_6_KS) for c in ms_plan["conditions"])


# ---------------------------------------------------------------------------
# 7. Fail-Isolation, CU Cap, Resumability, & Checkpoint Grouping in run-plan
# ---------------------------------------------------------------------------
def test_run_plan_synth_grouping_fail_isolation_resumability_and_cu_cap():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, _, _, refs = _make_locked30_eval_fixture(root)
        twi_w, twi_t = refs["twi_968"]
        bib_w, bib_t = refs["bible"]

        ck_good = root / "ck_good"
        ck_bad_load = root / "ck_bad_load"
        ck_partial = root / "ck_partial"
        for p in (ck_good, ck_bad_load, ck_partial):
            p.mkdir()

        ks_mini = [41, 100]
        plan = {
            "plan_type": "stage_a_screen",
            "eval_split": "screen_10",
            "ks": ks_mini,
            "sentences_path": str(sents_path),
            "out_dir": str(root / "local_out"),
            "conditions": [
                {"condition": "good_twi968", "mode": "full", "checkpoint_dir": str(ck_good), "step": 200, "ref_name": "waxal_s4_twi_968", "ref_wav": str(twi_w), "ref_text": twi_t.read_text().strip(), "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "ks": ks_mini, "seed": 42},
                {"condition": "good_bible", "mode": "full", "checkpoint_dir": str(ck_good), "step": 200, "ref_name": "bible", "ref_wav": str(bib_w), "ref_text": bib_t.read_text().strip(), "ref_target_dbfs": None, "denoise": False, "clean_trim": True, "ks": ks_mini, "seed": 42},
                {"condition": "badload_twi968", "mode": "full", "checkpoint_dir": str(ck_bad_load), "step": 400, "ref_name": "waxal_s4_twi_968", "ref_wav": str(twi_w), "ref_text": twi_t.read_text().strip(), "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "ks": ks_mini, "seed": 42},
                {"condition": "partial_fail", "mode": "full", "checkpoint_dir": str(ck_partial), "step": 600, "ref_name": "waxal_s4_twi_968", "ref_wav": str(root / "nonexistent.wav"), "ref_text": "Missing.", "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "ks": ks_mini, "seed": 42},
                {"condition": "partial_ok", "mode": "full", "checkpoint_dir": str(ck_partial), "step": 600, "ref_name": "bible", "ref_wav": str(bib_w), "ref_text": bib_t.read_text().strip(), "ref_target_dbfs": None, "denoise": False, "clean_trim": True, "ks": ks_mini, "seed": 42},
            ],
        }

        fake_torch = _FakeTorch(cuda_available=True)
        lang_map = types.SimpleNamespace(LANG_IDS={"tw"})
        loaded_ckpts: list[str] = []

        def fake_loader(ckpt_dir: str, **kwargs):
            loaded_ckpts.append(str(ckpt_dir))
            if Path(ckpt_dir).name == "ck_bad_load":
                raise RuntimeError("corrupted safetensors checkpoint")
            return _FakeOmniVoiceModel(fake_torch=fake_torch, lang_map_mod=lang_map), 24000, 0.05

        drive_out = root / "drive_out"
        m1 = W1.run_plan_synth(
            plan,
            drive_out_dir=drive_out,
            device="cuda",
            cu_cap=22.0,
            model_loader_fn=fake_loader,
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        # 2 successful checkpoint loads (ck_good loaded ONCE for 2 conds; ck_partial loaded ONCE for 2 conds; ck_bad_load raised)
        assert m1["n_model_loads"] == 2
        assert len(loaded_ckpts) == 3
        assert m1["counts"] == {"total": 5, "ok": 3, "errored": 2, "skipped": 0}
        assert fake_torch.empty_cache_calls >= 3  # Freed between every checkpoint group

        by_name = {c["condition"]: c for c in m1["conditions"]}
        assert by_name["good_twi968"]["status"] == "ok"
        assert by_name["good_bible"]["status"] == "ok"
        assert by_name["badload_twi968"]["status"] == "error" and by_name["badload_twi968"]["error_stage"] == "model_load"
        assert by_name["partial_fail"]["status"] == "error" and by_name["partial_fail"]["error_stage"] == "synth"
        assert by_name["partial_ok"]["status"] == "ok"

        # Resumability from Drive into a brand-new local out_dir skips all 3 completed conditions!
        loaded_before = len(loaded_ckpts)
        m_resume = W1.run_plan_synth(
            plan,
            out_dir=root / "fresh_local_out",
            drive_out_dir=drive_out,
            device="cuda",
            cu_cap=22.0,
            model_loader_fn=fake_loader,
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        assert m_resume["resumed_count"] == 3
        # Only ck_bad_load and ck_partial (for partial_fail) attempted, NOT ck_good!
        newly_loaded = loaded_ckpts[loaded_before:]
        assert str(ck_good.resolve()) not in newly_loaded

        # --force re-runs even completed conditions
        loaded_before_force = len(loaded_ckpts)
        good_only_plan = {**plan, "conditions": plan["conditions"][:2]}
        m_force = W1.run_plan_synth(
            good_only_plan,
            out_dir=root / "local_out",
            device="cuda",
            force=True,
            model_loader_fn=fake_loader,
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        assert m_force["resumed_count"] == 0
        assert m_force["n_model_loads"] == 1
        assert len(loaded_ckpts) == loaded_before_force + 1

        # CU cap guard skips all pending checkpoints with 0 model loads
        loaded_before_cap = len(loaded_ckpts)
        m_cap = W1.run_plan_synth(
            good_only_plan,
            out_dir=root / "cap_out",
            device="cuda",
            cu_cap=22.0,
            cu_spent_before=22.5,
            model_loader_fn=fake_loader,
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        assert m_cap["n_model_loads"] == 0
        assert len(loaded_ckpts) == loaded_before_cap
        assert m_cap["counts"]["skipped"] == 2
        assert all(c["status"] == "skipped_cu_cap" for c in m_cap["conditions"])


def test_run_plan_score_fail_isolation_and_ablate_zs_full_30():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, real_dir, base_csv, refs = _make_locked30_eval_fixture(root)
        s4_w, s4_t = refs["waxal_s4"]
        r968_w, r968_t = refs["twi_968"]
        bib_w, bib_t = refs["bible"]

        # Verify ablate-zs --full-30 covers all 30 locked clips
        p30 = W1.build_ablate_zs_plan(
            ckpt_dir=root / "ck45k",
            out_dir=root / "ab30",
            waxal_s4_wav=s4_w,
            waxal_s4_text=s4_t.read_text().strip(),
            twi968_wav=r968_w,
            twi968_text=r968_t.read_text().strip(),
            bible_wav=bib_w,
            bible_text=bib_t.read_text().strip(),
            sentences_path=sents_path,
            full_30=True,
        )
        assert p30["eval_split"] == "locked_30"
        assert len(p30["ks"]) == 30
        assert len(p30["conditions"]) == 5

        # Fail-isolation during --phase score:
        #   cond_synth_err: propagated synth error
        #   cond_score_boom: raises inside eval_gate
        #   cond_ok: succeeds cleanly
        ks = [41, 100]
        out_dir = root / "score_iso"
        tonal = _synth_tonal_utterance([220.0, 145.0, 225.0, 140.0, 215.0, 142.0], sr=24000)

        # 1. synth error
        B.write_json_atomic(
            out_dir / "cond_synth_err" / "gen_meta.json",
            {"condition": "cond_synth_err", "status": "error", "error_stage": "synth", "error": "CUDA OOM"},
        )
        # 2. valid wavs for both cond_score_boom and cond_ok
        for cname in ("cond_score_boom", "cond_ok"):
            wdir = out_dir / cname / "wavs"
            wdir.mkdir(parents=True)
            for k in ks:
                sf.write(wdir / f"{k:03d}.wav", tonal, 24000)
            B.write_json_atomic(
                out_dir / cname / "gen_meta.json",
                {"condition": cname, "status": "ok", "n_clips": 2, "mean_duration_secs": 1.1, "median_duration_secs": 1.1, "rtf": 0.1, "seed": 42},
            )

        plan = {
            "plan_type": "stage_a_screen",
            "eval_split": "screen_10",
            "ks": ks,
            "sentences_path": str(sents_path),
            "out_dir": str(out_dir),
            "conditions": [
                {"condition": "cond_synth_err", "mode": "lora", "checkpoint_dir": "/ck/1", "ref_name": "waxal_s4_twi_968", "ks": ks},
                {"condition": "cond_score_boom", "mode": "lora", "checkpoint_dir": "/ck/2", "ref_name": "waxal_s4_twi_968", "ks": ks},
                {"condition": "cond_ok", "mode": "full", "checkpoint_dir": "/ck/3", "ref_name": "waxal_s4_twi_968", "ks": ks},
            ],
        }

        import stage3_eval_gate as G

        def selective_gate(**kwargs):
            if kwargs["set_name"] == "cond_score_boom":
                raise RuntimeError("Injected scorer crash")
            return G.run_eval(**kwargs)

        res = W1.run_plan_score(
            plan,
            baseline_csv=base_csv,
            real_dir=real_dir,
            workers=1,
            eval_gate_fn=selective_gate,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
        )
        assert res["counts"]["total"] == 3
        assert res["counts"]["ok"] == 1
        assert res["counts"]["errored"] == 2
        assert res["winner"]["condition"] == "cond_ok"
        assert res["conditions_by_name"]["cond_synth_err"]["status"] == "error"
        assert res["conditions_by_name"]["cond_synth_err"]["error_stage"] == "synth"
        assert res["conditions_by_name"]["cond_score_boom"]["status"] == "error"
        assert res["conditions_by_name"]["cond_score_boom"]["error_stage"] == "score"
        assert res["conditions_by_name"]["cond_ok"]["status"] == "ok"


# ---------------------------------------------------------------------------
# 8. End-to-End Integration (Real stage3_eval_gate + stage3_eval_v2 + Finalize)
# ---------------------------------------------------------------------------
def test_end_to_end_live_eval_v2_gate_multiseed_and_finalize_with_ear_test_copy():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, real_dir, base_csv, refs = _make_locked30_eval_fixture(root)
        twi_w, twi_t = refs["twi_968"]
        bib_w, bib_t = refs["bible"]

        # Create 3 distinct checkpoints: zero-shot, LoRA, Full SFT
        ck_zs = root / "checkpoint-45000"
        ck_lora = root / "lora_snapshots" / "checkpoint-750"
        ck_sft = root / "sft_snapshots" / "checkpoint-600"
        for p in (ck_zs, ck_lora, ck_sft):
            p.mkdir(parents=True)
        (ck_lora / "adapter_config.json").write_text("{}", encoding="utf-8")
        (ck_sft / "model.safetensors").write_bytes(b"sft")
        (ck_sft / "config.json").write_text("{}", encoding="utf-8")

        # Synthesize 3 different quality waveforms so rankings are crisp & deterministic:
        #   Full SFT (matches target contour closely) > LoRA > Zero-Shot
        tonal_best = _synth_tonal_utterance([220.0, 145.0, 225.0, 140.0, 215.0, 142.0], sr=24000)
        tonal_mid = _synth_tonal_utterance([205.0, 160.0, 200.0, 165.0, 195.0, 160.0], sr=24000)
        tonal_flat = _synth_tonal_utterance([175.0, 174.0, 176.0, 175.0, 174.0, 176.0], sr=24000)

        fake_torch = _FakeTorch(cuda_available=True)
        lang_map = types.SimpleNamespace(LANG_IDS={"tw"})

        def make_loader(ckpt_dir: str, **kwargs):
            name = Path(ckpt_dir).name
            if name == "checkpoint-600":
                w = tonal_best
            elif name == "checkpoint-750":
                w = tonal_mid
            else:
                w = tonal_flat
            padded = np.concatenate([np.zeros(12000, dtype=np.float32), w, np.zeros(14400, dtype=np.float32)])
            return _FakeOmniVoiceModel(fake_torch=fake_torch, lang_map_mod=lang_map, wav_fn=lambda _c, arr=padded: arr), 24000, 0.02

        # Stage B Locked-30 plan (3 checkpoints x 1 ref = 3 Locked-30 runs so all 9 ear-test clips exist)
        all_30_ks = [int(s["k"]) for s in B.load_sentences(sents_path)]
        prom_plan = {
            "plan_type": "stage_b_promote",
            "eval_split": "locked_30",
            "ks": all_30_ks,
            "sentences_path": str(sents_path),
            "out_dir": str(root / "stage_b"),
            "base_ckpt_dir": str(ck_zs),
            "conditions": [
                {"condition": "full30_zs_s45000_twi968", "stage": "stage_b_promote", "eval_split": "locked_30", "ks": all_30_ks, "mode": "zero_shot", "ckpt_tag": "zs_s45000", "checkpoint_dir": str(ck_zs), "base_ckpt_dir": str(ck_zs), "step": 45000, "ref_name": "waxal_s4_twi_968", "ref_wav": str(twi_w), "ref_text": twi_t.read_text().strip(), "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "seed": 42},
                {"condition": "full30_lora_s750_twi968", "stage": "stage_b_promote", "eval_split": "locked_30", "ks": all_30_ks, "mode": "lora", "ckpt_tag": "lora_s750", "checkpoint_dir": str(ck_lora), "base_ckpt_dir": str(ck_zs), "step": 750, "ref_name": "waxal_s4_twi_968", "ref_wav": str(twi_w), "ref_text": twi_t.read_text().strip(), "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "seed": 42},
                {"condition": "full30_sft_s600_twi968", "stage": "stage_b_promote", "eval_split": "locked_30", "ks": all_30_ks, "mode": "full", "ckpt_tag": "sft_s600", "checkpoint_dir": str(ck_sft), "base_ckpt_dir": None, "step": 600, "ref_name": "waxal_s4_twi_968", "ref_wav": str(twi_w), "ref_text": twi_t.read_text().strip(), "ref_target_dbfs": -20.0, "denoise": False, "clean_trim": True, "seed": 42},
            ],
        }

        # Phase 1: synth (OmniVoice venv side)
        synth_b = W1.run_plan_synth(
            prom_plan,
            device="cuda",
            model_loader_fn=make_loader,
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        assert synth_b["counts"]["ok"] == 3
        assert synth_b["n_model_loads"] == 3

        # Phase 2: score (base Python side) using REAL stage3_eval_gate & REAL stage3_eval_v2!
        prom_results = W1.run_plan_score(
            prom_plan,
            baseline_csv=base_csv,
            real_dir=real_dir,
            asr_device="cpu",
            workers=1,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
        )
        assert prom_results["counts"] == {"total": 3, "ok": 3, "errored": 0, "skipped": 0, "cer_guardrail_passed": 3}
        assert prom_results["winner"]["condition"] == "full30_sft_s600_twi968"

        win = prom_results["winner"]
        for metric_key in (
            "v2_tone_bacc_2class",
            "v2_unit_r",
            "asante_clean_18_tone_bacc_2class",
            "asante_normal_9_tone_bacc_2class",
            "clean_ear_6_tone_bacc_2class",
            "strict_clean_4_tone_bacc_2class",
            "hnr_db",
            "tier4_clip_pass_rate",
            "pitch_glitch_rate",
            "mean_duration_secs",
            "median_duration_secs",
            "rtf",
            "cer_pct",
            "wer_pct",
        ):
            assert win[metric_key] is not None and math.isfinite(float(win[metric_key])), f"Missing/non-finite {metric_key}: {win[metric_key]}"
        assert win["cer_pct"] == 0.0
        assert win["cer_guardrail_passed"] is True

        # Score resumability check: calling run_plan_score again without --force reuses cached condition_result.json
        score_calls = 0

        def boom_eval_gate(**kwargs):
            nonlocal score_calls
            score_calls += 1
            raise AssertionError("Should not re-score completed conditions without force=True")

        prom_resumed = W1.run_plan_score(
            prom_plan,
            baseline_csv=base_csv,
            real_dir=real_dir,
            workers=1,
            eval_gate_fn=boom_eval_gate,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
        )
        assert score_calls == 0
        assert prom_resumed["counts"]["ok"] == 3

        # Stage C: 3-seed stability check on #1 Locked-30 winner (clean_ear_6)
        ms_plan = W1.build_multiseed_plan(
            promote_results=prom_results,
            out_dir=root / "stage_c",
            sentences_path=sents_path,
        )
        assert ms_plan["source_winner"]["condition"] == "full30_sft_s600_twi968"
        synth_c = W1.run_plan_synth(
            ms_plan,
            device="cuda",
            model_loader_fn=make_loader,
            torch_mod=fake_torch,
            lang_map_mod=lang_map,
        )
        # All 3 seeds share 1 checkpoint -> loaded ONCE!
        assert synth_c["n_model_loads"] == 1
        assert synth_c["counts"]["ok"] == 3

        ms_results = W1.run_plan_score(
            ms_plan,
            baseline_csv=base_csv,
            real_dir=real_dir,
            workers=1,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
        )
        assert ms_results["counts"]["ok"] == 3
        assert ms_results["multiseed_stats"]["n_seeds_ok"] == 3
        assert ms_results["multiseed_stats"]["seeds"] == [42, 137, 2026]
        assert ms_results["multiseed_stats"]["metrics"]["v2_tone_bacc_2class"]["mean"] is not None

        # Finalize via CLI `main(["finalize", ...])` and verify ALL outputs + 27 ear-test WAVs!
        fin_out = root / "final_out"
        ear_out = root / "ear_test_bundle"
        drive_fin = root / "drive_final"
        rc = W1.main(
            [
                "finalize",
                "--out",
                str(fin_out),
                "--ear-test-dir",
                str(ear_out),
                "--drive-out",
                str(drive_fin),
                "--promote-results",
                str(root / "stage_b" / "promote_results.json"),
                "--multiseed-results",
                str(root / "stage_c" / "multiseed_results.json"),
            ]
        )
        assert rc == 0
        assert (fin_out / "wave1_summary.json").is_file()
        assert (fin_out / "wave1_summary.md").is_file()
        assert (fin_out / "best_model_export.json").is_file()
        assert (drive_fin / "wave1_summary.json").is_file()
        assert (drive_fin / "best_model_export.json").is_file()

        export = json.loads((fin_out / "best_model_export.json").read_text(encoding="utf-8"))
        assert export["best_overall"]["condition"] == "full30_sft_s600_twi968"
        assert export["best_overall"]["mode"] == "full"
        assert export["best_overall"]["step"] == 600
        assert export["best_overall"]["checkpoint_dir"] == str(ck_sft)

        assert export["best_full_sft"]["condition"] == "full30_sft_s600_twi968"
        assert export["best_lora"]["condition"] == "full30_lora_s750_twi968"
        assert export["best_lora"]["mode"] == "lora"
        assert export["best_lora"]["step"] == 750
        assert export["best_zero_shot"]["condition"] == "full30_zs_s45000_twi968"
        assert export["best_zero_shot"]["mode"] == "zero_shot"
        assert export["best_zero_shot"]["step"] == 45000

        # Verify all 9 ear-test WAVs copied for best_zero_shot, best_lora, and best_full_sft
        for tag in ("best_zero_shot", "best_lora", "best_full_sft"):
            assert export["ear_test_export"]["tags"][tag]["missing"] == []
            assert len(export["ear_test_export"]["tags"][tag]["exported"]) == 9
            for k in W1.EAR_TEST_EXPORT_KS:
                assert (ear_out / f"{k}_{tag}.wav").is_file()
                assert (drive_fin / "ear_test_wavs" / f"{k}_{tag}.wav").is_file()
        assert (ear_out / "ear_test_manifest.json").is_file()

        md_text = (fin_out / "wave1_summary.md").read_text(encoding="utf-8")
        assert "best_overall" in md_text
        assert "best_lora" in md_text
        assert "best_full_sft" in md_text
        assert "best_zero_shot" in md_text
        assert "3-Seed Stability Summary" in md_text


# ---------------------------------------------------------------------------
# 9. CLI Subcommand Dispatch Tests (ablate-zs, build-plan, build-promote-plan, build-multiseed-plan, run-plan)
# ---------------------------------------------------------------------------
def test_cli_subcommands_plan_builders_and_score_phase():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, real_dir, base_csv, refs = _make_locked30_eval_fixture(root)
        s4_w, s4_t = refs["waxal_s4"]
        r968_w, r968_t = refs["twi_968"]
        bib_w, bib_t = refs["bible"]

        base_dir = root / "checkpoint-45000"
        lora_dir = root / "lora_snaps" / "checkpoint-250"
        sft_dir = root / "sft_snaps" / "checkpoint-200"
        for p in (base_dir, lora_dir, sft_dir):
            p.mkdir(parents=True)
        (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (sft_dir / "model.safetensors").write_bytes(b"x")
        (sft_dir / "config.json").write_text("{}", encoding="utf-8")

        # Prepare pre-synthesized Phase 0 ablate-zs output to test `ablate-zs --phase score` via CLI
        ab_out = root / "phase0_zs"
        ab_plan = W1.build_ablate_zs_plan(
            ckpt_dir=base_dir,
            out_dir=ab_out,
            waxal_s4_wav=s4_w,
            waxal_s4_text=s4_t.read_text().strip(),
            twi968_wav=r968_w,
            twi968_text=r968_t.read_text().strip(),
            bible_wav=bib_w,
            bible_text=bib_t.read_text().strip(),
            sentences_path=sents_path,
            full_30=False,
        )
        assert [c["condition"] for c in ab_plan["conditions"]] == [
            "zs_waxal_s4_raw",
            "zs_waxal_s4_speed1p5_clean",
            "zs_twi968_denoise_off",
            "zs_twi968_denoise_on",
            "zs_bible_denoise_off",
        ]
        B.write_json_atomic(ab_out / "ablate_zs_plan.json", ab_plan)
        tonal = _synth_tonal_utterance([220.0, 145.0, 225.0, 140.0, 215.0, 142.0], sr=24000)
        for cond in ab_plan["conditions"]:
            cdir = ab_out / cond["condition"]
            wdir = cdir / "wavs"
            wdir.mkdir(parents=True)
            for k in W1.SCREEN_10_KS:
                sf.write(wdir / f"{k:03d}.wav", tonal, 24000)
            dur = 18.3 if cond["condition"] == "zs_waxal_s4_raw" else 7.2
            B.write_json_atomic(
                cdir / "gen_meta.json",
                {
                    "condition": cond["condition"],
                    "status": "ok",
                    "n_clips": len(W1.SCREEN_10_KS),
                    "mean_duration_secs": dur,
                    "median_duration_secs": dur,
                    "rtf": 0.13,
                    "seed": 42,
                },
            )

        rc = W1.main(
            [
                "ablate-zs",
                "--phase",
                "score",
                "--out",
                str(ab_out),
                "--baseline-csv",
                str(base_csv),
                "--real-dir",
                str(real_dir),
                "--skip-asr",
                "--workers",
                "1",
            ]
        )
        assert rc == 0
        zs_sum = json.loads((ab_out / "zs_ablation_summary.json").read_text(encoding="utf-8"))
        assert zs_sum["recommended_ref"] == "waxal_s4_twi_968"
        assert isinstance(zs_sum["recommended_denoise"], bool)
        assert abs(zs_sum["duration_reduction"]["mean_reduction_secs"] - 11.1) < 0.05

        # CLI: build-plan
        screen_plan_path = root / "screen_plan.json"
        rc = W1.main(
            [
                "build-plan",
                "--out-plan",
                str(screen_plan_path),
                "--out-dir",
                str(root / "stage_a"),
                "--base-ckpt-dir",
                str(base_dir),
                "--lora-snapshots-dir",
                str(root / "lora_snaps"),
                "--sft-snapshots-dir",
                str(root / "sft_snaps"),
                "--zs-ablation-summary",
                str(ab_out / "zs_ablation_summary.json"),
                "--twi968-wav",
                str(r968_w),
                "--twi968-txt",
                str(r968_t),
                "--bible-wav",
                str(bib_w),
                "--bible-txt",
                str(bib_t),
                "--sentences",
                str(sents_path),
            ]
        )
        assert rc == 0
        sp = json.loads(screen_plan_path.read_text(encoding="utf-8"))
        assert len(sp["conditions"]) == 4  # 1 LoRA + 1 Full SFT x 2 refs

        # Populate Stage A WAVs & run `run-plan --phase score` via CLI
        for cond in sp["conditions"]:
            cdir = root / "stage_a" / cond["condition"]
            wdir = cdir / "wavs"
            wdir.mkdir(parents=True)
            for k in W1.SCREEN_10_KS:
                sf.write(wdir / f"{k:03d}.wav", tonal, 24000)
            B.write_json_atomic(
                cdir / "gen_meta.json",
                {"condition": cond["condition"], "status": "ok", "n_clips": 10, "mean_duration_secs": 7.0, "median_duration_secs": 7.0, "rtf": 0.12, "seed": 42},
            )
        rc = W1.main(
            [
                "run-plan",
                "--plan",
                str(screen_plan_path),
                "--phase",
                "score",
                "--baseline-csv",
                str(base_csv),
                "--real-dir",
                str(real_dir),
                "--skip-asr",
                "--workers",
                "1",
            ]
        )
        assert rc == 0
        screen_res_path = root / "stage_a" / "screen_results.json"
        assert screen_res_path.is_file()

        # CLI: build-promote-plan
        prom_plan_path = root / "promote_plan.json"
        rc = W1.main(
            [
                "build-promote-plan",
                "--screen-results",
                str(screen_res_path),
                "--zs-ablation-summary",
                str(ab_out / "zs_ablation_summary.json"),
                "--out-plan",
                str(prom_plan_path),
                "--out-dir",
                str(root / "stage_b"),
                "--sentences",
                str(sents_path),
            ]
        )
        assert rc == 0
        pp = json.loads(prom_plan_path.read_text(encoding="utf-8"))
        assert len(pp["promoted_checkpoints"]) == 3  # 1 LoRA + 1 Full SFT + 1 Zero-Shot
        assert len(pp["conditions"]) == 6
        assert len(pp["ks"]) == 30

        # CLI: build-multiseed-plan (passing screen_res as stand-in results JSON with ok rows)
        ms_plan_path = root / "multiseed_plan.json"
        rc = W1.main(
            [
                "build-multiseed-plan",
                "--promote-results",
                str(screen_res_path),
                "--out-plan",
                str(ms_plan_path),
                "--out-dir",
                str(root / "stage_c"),
                "--sentences",
                str(sents_path),
            ]
        )
        assert rc == 0
        mp = json.loads(ms_plan_path.read_text(encoding="utf-8"))
        assert mp["seeds"] == [42, 137, 2026]
        assert mp["ks"] == list(W1.CLEAN_EAR_6_KS)
        assert len(mp["conditions"]) == 3


def test_asr_error_fails_cer_guardrail_and_allows_score_resume(tmp_path: Path):
    """A condition with `asr_error` must NOT pass CER guardrail and must be retried on resume."""
    err_rec = {
        "condition": "cand_asr_err",
        "status": "ok",
        "n_scored": 10,
        "v2_tone_bacc_2class": 0.90,
        "v2_unit_r": 0.60,
        "cer_pct": None,
        "asr_error": "RuntimeError('HF download timeout')",
    }
    clean_rec = {
        "condition": "cand_clean",
        "status": "ok",
        "n_scored": 10,
        "v2_tone_bacc_2class": 0.72,
        "v2_unit_r": 0.40,
        "cer_pct": 9.5,
        "asr_error": "",
    }
    assert W1._cer_guardrail_passed(err_rec) is False
    assert W1._cer_guardrail_passed(clean_rec) is True
    assert W1.rank_key_wave1(clean_rec) < W1.rank_key_wave1(err_rec)

    # In denoise selection, an ASR-errored denoise_on must lose to clean denoise_off
    rec_d, _, details = W1.select_recommended_denoise(
        {"zs_twi968_denoise_off": clean_rec, "zs_twi968_denoise_on": err_rec}
    )
    assert rec_d is False
    assert details["denoise_on"]["cer_pass"] is False

    # _is_score_complete returns None for asr_error when skip_asr=False so resume retries it
    cond_dir = tmp_path / "cand_asr_err"
    cond_dir.mkdir()
    (cond_dir / "condition_result.json").write_text(json.dumps(err_rec), encoding="utf-8")
    assert W1._is_score_complete(cond_dir, list(range(10)), skip_asr=False) is None
    assert W1._is_score_complete(cond_dir, list(range(10)), skip_asr=True) is not None


def test_run_plan_score_enforces_cu_cap(tmp_path: Path):
    sents_path = tmp_path / "sents.json"
    sents = [{"k": k, "text": f"Maakye {k}.", "gold_tones": "HL"} for k in W1.SCREEN_10_KS]
    sents_path.write_text(json.dumps(sents), encoding="utf-8")

    out_dir = tmp_path / "score_cap_out"
    plan = {
        "plan_type": "stage_a_screen",
        "eval_split": "screen_10",
        "ks": list(W1.SCREEN_10_KS),
        "out_dir": str(out_dir),
        "sentences_path": str(sents_path),
        "conditions": [
            {
                "condition": "c1",
                "mode": "lora",
                "ckpt_tag": "lora_s250",
                "checkpoint_dir": "/tmp/fake",
                "ref_name": "waxal_s4_twi_968",
                "ks": list(W1.SCREEN_10_KS),
            }
        ],
    }
    res = W1.run_plan_score(
        plan,
        out_dir=out_dir,
        sentences_path=sents_path,
        skip_asr=True,
        cu_cap=22.0,
        cu_spent_before=22.5,
    )
    assert res["counts"]["skipped"] == 1
    assert res["conditions"][0]["status"] == "skipped_cu_cap"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
