"""Pure-CPU unit tests for Stage 3 Wave 0 Colab L4 Probe Suite
(`scripts/stage3_wave0_probes.py` and `stage3_wave0_probes_colab.ipynb`).

Run: pytest tests/test_stage3_wave0_probes.py -v
"""
from __future__ import annotations

import ast
import io
import json
import math
import sys
import tempfile
import types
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
import stage3_wave0_probes as W0  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic waveform helpers (fast, deterministic, pure CPU)
# ---------------------------------------------------------------------------
def _synth_tonal_utterance(
    f0_targets_hz: list[float],
    sr: int = 16000,
    syl_dur: float = 0.16,
    gap: float = 0.05,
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


def _wav_bytes(wav: np.ndarray, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _make_speech_with_silence(sr: int = 16000, active_amp: float = 0.08, dur_speech: float = 1.0) -> np.ndarray:
    sil = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.arange(int(dur_speech * sr), dtype=np.float64) / sr
    tone = (active_amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return np.concatenate([sil, tone, sil])


# ---------------------------------------------------------------------------
# 1. SCREEN_10_KS Fante exclusion & ear-test clip sets
# ---------------------------------------------------------------------------
def test_screen_10_ks_excludes_all_fante_and_exists_in_locked_30():
    assert W0.SCREEN_10_KS == (41, 45, 58, 61, 86, 100, 125, 172, 189, 194)
    assert len(W0.SCREEN_10_KS) == 10
    assert len(set(W0.SCREEN_10_KS)) == 10
    assert set(W0.SCREEN_10_KS).isdisjoint(set(W0.FANTE_KS))

    locked_30 = B.load_sentences(W0.DEFAULT_SENTENCES)
    locked_ks = {int(s["k"]) for s in locked_30}
    assert set(W0.SCREEN_10_KS).issubset(locked_ks)
    assert set(W0.FANTE_KS).issubset(locked_ks)

    screen = W0.filter_sentences_by_ks(locked_30, W0.SCREEN_10_KS)
    assert [int(s["k"]) for s in screen] == list(W0.SCREEN_10_KS)

    with pytest.raises(ValueError):
        W0.filter_sentences_by_ks(locked_30, (9999,))

    # Ear-test sets: clean Asante 6 + legacy 4 -> 9 unique clips
    assert W0.EAR_TEST_CLEAN_ASANTE_KS == (100, 102, 106, 172, 182, 189)
    assert W0.EAR_TEST_LEGACY_KS == (137, 153, 172, 211)
    assert W0.EAR_TEST_WAVE0_KS == (100, 102, 106, 137, 153, 172, 182, 189, 211)
    assert set(W0.EAR_TEST_WAVE0_KS).issubset(locked_ks)


# ---------------------------------------------------------------------------
# 2. Hugging Face ignore_patterns enforcement
# ---------------------------------------------------------------------------
def test_hf_ignore_patterns_unconditionally_enforced():
    pats = W0.build_hf_ignore_patterns()
    assert "*optimizer*" in pats
    assert "*scheduler*" in pats
    assert "*random_states*" in pats

    pats_extra = W0.build_hf_ignore_patterns(("*.gguf", "*optimizer*", "samples/*"))
    assert pats_extra.count("*optimizer*") == 1
    assert "*.gguf" in pats_extra
    assert "samples/*" in pats_extra

    calls: list[dict] = []

    def fake_snapshot_download(repo_id: str, **kwargs) -> str:
        calls.append({"repo_id": repo_id, **kwargs})
        return "/tmp/fake_model_dir"

    out = W0.download_hf_snapshot(
        W0.VOXCPM2_GHANA_REPO,
        allow_patterns=["*.safetensors", "*.json"],
        extra_ignore_patterns=("samples/*",),
        snapshot_download_fn=fake_snapshot_download,
    )
    assert str(out) == "/tmp/fake_model_dir"
    assert len(calls) == 1
    assert calls[0]["repo_id"] == W0.VOXCPM2_GHANA_REPO
    for req in ("*optimizer*", "*scheduler*", "*random_states*", "samples/*"):
        assert req in calls[0]["ignore_patterns"]

    # Local directory bypasses Hub download completely
    with tempfile.TemporaryDirectory() as d:
        local_out = W0.download_hf_snapshot(d, snapshot_download_fn=fake_snapshot_download)
        assert local_out == Path(d)
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# 3. Active-RMS loudness normalization (-16 / -20 / -23 / -24 dBFS)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target_db", [-16.0, -20.0, -23.0, -24.0])
def test_active_rms_normalization_targets_and_peak_guard(target_db: float):
    sr = 16000
    wav = _make_speech_with_silence(sr=sr, active_amp=0.04, dur_speech=1.0)
    norm = W0.normalize_active_rms(wav, sr=sr, target_rms_dbfs=target_db, peak_limit_dbfs=-1.0)
    measured = W0.measure_active_rms_dbfs(norm, sr=sr)
    assert abs(measured - target_db) < 0.15
    assert float(np.max(np.abs(norm))) <= 10.0 ** (-1.0 / 20.0) + 1e-5

    # Verify leading/trailing silence stayed silent
    assert float(np.max(np.abs(norm[: int(0.4 * sr)]))) < 1e-6


def test_write_loudness_matched_wav_resamples_and_caps_duration():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src = root / "long_16k.wav"
        dst = root / "norm_24k_7s.wav"
        wav_10s = _make_speech_with_silence(sr=16000, active_amp=0.05, dur_speech=9.0)
        sf.write(src, wav_10s, 16000)

        info = W0.write_loudness_matched_wav(
            src,
            dst,
            target_rms_dbfs=-23.0,
            target_sr=24000,
            max_duration_secs=7.0,
        )
        assert dst.exists()
        assert info["sample_rate"] == 24000
        assert abs(info["duration_secs"] - 7.0) < 0.02
        assert abs(info["out_active_rms_dbfs"] - (-23.0)) < 0.25


# ---------------------------------------------------------------------------
# 4. Prompt formatting (use_lang_tag, bible trailing period, prompt-free)
# ---------------------------------------------------------------------------
def test_prompt_formatting_lang_tag_bible_period_and_prompt_free():
    # Prompted + lang_tag=True
    tgt, pwav, ptxt = W0.format_voxcpm_wave0b_prompt(
        "  Nnipa nnan bi gyina hɔ. ",
        lang_tag="twi-asante",
        use_lang_tag=True,
        ref_name="waxal_s4",
        ref_wav="/tmp/s4.wav",
        ref_text="Wiem nsakraeɛ ho nkaebɔ.",
    )
    assert tgt == "Nnipa nnan bi gyina hɔ."
    assert pwav == "/tmp/s4.wav"
    assert ptxt == "<|lang:twi-asante|> Wiem nsakraeɛ ho nkaebɔ. "

    # Prompted + lang_tag=False
    tgt_nt, pwav_nt, ptxt_nt = W0.format_voxcpm_wave0b_prompt(
        "Nnipa nnan bi gyina hɔ.",
        lang_tag="twi-asante",
        use_lang_tag=False,
        ref_name="waxal_s4",
        ref_wav="/tmp/s4.wav",
        ref_text="Wiem nsakraeɛ ho nkaebɔ.",
    )
    assert tgt_nt == "Nnipa nnan bi gyina hɔ."
    assert pwav_nt == "/tmp/s4.wav"
    assert ptxt_nt == "Wiem nsakraeɛ ho nkaebɔ. "
    assert "<|lang:" not in ptxt_nt

    # Prompt-free + lang_tag=True vs False
    tgt_pf_on, pwav_pf_on, ptxt_pf_on = W0.format_voxcpm_wave0b_prompt(
        "Me daase pii.",
        lang_tag="twi-asante",
        use_lang_tag=True,
        ref_name="none",
    )
    assert tgt_pf_on == "<|lang:twi-asante|> Me daase pii."
    assert pwav_pf_on is None and ptxt_pf_on is None

    tgt_pf_off, pwav_pf_off, ptxt_pf_off = W0.format_voxcpm_wave0b_prompt(
        "Me daase pii.",
        lang_tag="twi-asante",
        use_lang_tag=False,
        ref_name="none",
    )
    assert tgt_pf_off == "Me daase pii."
    assert pwav_pf_off is None and ptxt_pf_off is None

    # Bible trailing-period enforcement
    raw_bible = "Na Salomo kasaa kyerɛɛ Israel nyinaa"
    assert W0.format_bible_ref_text(raw_bible, with_period=True) == "Na Salomo kasaa kyerɛɛ Israel nyinaa."
    assert W0.format_bible_ref_text(raw_bible + ".", with_period=False) == "Na Salomo kasaa kyerɛɛ Israel nyinaa"
    assert W0.ensure_trailing_punctuation("Wo ho te sɛn?") == "Wo ho te sɛn?"
    assert W0.ensure_trailing_punctuation("Akwaaba,") == "Akwaaba."


# ---------------------------------------------------------------------------
# 5. Wave 0B 14-Ref manifest builder (WAXAL 9 + Kumawood 3 + Spk17 + Native)
# ---------------------------------------------------------------------------
def test_build_wave0b_ref_manifest_14_refs_and_kumawood_filtering():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        wav_blob = _wav_bytes(_make_speech_with_silence(sr=24000, active_amp=0.12, dur_speech=0.8), sr=24000)

        # Synthetic WAXAL twi-test parquet containing all 9 target IDs
        waxal_rows = []
        for spec in W0.WAXAL_WAVE0B_REF_SPECS:
            waxal_rows.append(
                {
                    "id": spec["waxal_id"],
                    "speaker_id": spec["speaker"],
                    # Intentionally omit period on half to verify punctuation enforcement
                    "text": f"Asante Twi studio sample {spec['waxal_id']}",
                    "audio": {"bytes": wav_blob, "path": None},
                }
            )
        waxal_pq = root / "twi-test-00000.parquet"
        pq.write_table(pa.Table.from_pylist(waxal_rows), waxal_pq)

        # Synthetic ghana-audio-prompts parquet with Fante + Gemini traps + human Asante Kumawood rows
        prompt_rows = [
            {
                "id": "0043",
                "language": "Fante",
                "source": "google/WaxalNLP",
                "source_file": "fat_0043.wav",
                "transcription": "Fante trap should be excluded.",
                "transcription_source": "human",
                "label": "adult male - calm",
                "audio": {"bytes": wav_blob, "path": None},
            },
            {
                "id": "0007",
                "language": "Asante Twi",
                "source": "ghanaopenai/kumawood-speech-transcriptions",
                "source_file": "kuma_0007_gemini.wav",
                "transcription": "Gemini transcription must be excluded.",
                "transcription_source": "gemini",
                "label": "adult male - calm",
                "audio": {"bytes": wav_blob, "path": None},
            },
            {
                "id": "kuma_0043",
                "language": "Asante Twi",
                "source": "ghanaopenai/kumawood-speech-transcriptions",
                "source_file": "kumawood_0043.wav",
                "transcription": "Me ne wo bɛkɔ fie nnɛ",
                "transcription_source": "human",
                "label": "adult female - certain",
                "audio": {"bytes": wav_blob, "path": None},
            },
            {
                "id": "kuma_0007",
                "language": "Asante Twi",
                "source": "ghanaopenai/kumawood-speech-transcriptions",
                "source_file": "kumawood_0007.wav",
                "transcription": "Fa aduane no bra ha",
                "transcription_source": "human",
                "label": "adult male - stern",
                "audio": {"bytes": wav_blob, "path": None},
            },
            {
                "id": "kuma_0016",
                "language": "Asante Twi",
                "source": "ghanaopenai/kumawood-speech-transcriptions",
                "source_file": "kumawood_0016.wav",
                "transcription": "Yɛn nyinaa bɛyɛ adwuma no.",
                "transcription_source": "human",
                "label": "adult female - calm",
                "audio": {"bytes": wav_blob, "path": None},
            },
        ]
        prompts_pq = root / "prompts.parquet"
        pq.write_table(pa.Table.from_pylist(prompt_rows), prompts_pq)

        # Synthetic speaker17, native_asante, and bible refs
        spk17_wav = root / "speaker17_golden_anchor.wav"
        native_wav = root / "native_asante.wav"
        native_txt = root / "native_asante.txt"
        bible_wav = root / "bible.wav"
        bible_txt = root / "bible.txt"
        sf.write(spk17_wav, _make_speech_with_silence(sr=16000, active_amp=0.10, dur_speech=0.8), 16000)
        sf.write(native_wav, _make_speech_with_silence(sr=16000, active_amp=0.22, dur_speech=0.8), 16000)
        native_txt.write_text("Dawid pagyaa n'ani hwɛɛ soro.", encoding="utf-8")
        sf.write(bible_wav, _make_speech_with_silence(sr=24000, active_amp=0.15, dur_speech=0.8), 24000)
        bible_txt.write_text("Na Salomo kasaa kyerɛɛ Israel nyinaa", encoding="utf-8")  # intentionally no trailing "."

        manifest = W0.build_wave0b_ref_manifest(
            out_dir=root / "manifest_out",
            target_rms_dbfs=-20.0,
            waxal_twi_parquet=waxal_pq,
            prompts_parquet=prompts_pq,
            speaker17_wav=spk17_wav,
            native_asante_wav=native_wav,
            native_asante_txt=native_txt,
            bible_wav=bible_wav,
            bible_txt=bible_txt,
            allow_network=False,
        )
        assert manifest["n_refs"] == 14
        assert manifest["warnings"] == []
        assert (root / "manifest_out" / "ref_manifest.json").exists()

        ref_ids = [r["ref_id"] for r in manifest["refs"]]
        assert len(set(ref_ids)) == 14
        assert "waxal_s4_twi_898" in ref_ids
        assert "kumawood_0043" in ref_ids
        assert "kumawood_0007" in ref_ids
        assert "kumawood_0016" in ref_ids
        assert "speaker17_anchor" in ref_ids
        assert "native_asante" in ref_ids

        # Every ref ends with proper punctuation and is loudness-matched to -20 dBFS
        for r in manifest["refs"]:
            assert r["text"][-1] in ".?!…"
            assert Path(r["raw_wav"]).exists()
            assert Path(r["norm_wav"]).exists()
            assert abs(r["out_active_rms_dbfs"] - (-20.0)) < 0.2
            if r["group"] == "kumawood_human_asante":
                assert r["transcription_source"].lower() == "human"
                assert "fante" not in r["language"].lower()

        spk17_entry = next(r for r in manifest["refs"] if r["ref_id"] == "speaker17_anchor")
        assert spk17_entry["text"] == W0.SPEAKER17_ANCHOR_TEXT

        bible_extra = manifest["extra_refs"]["bible"]
        assert bible_extra["text_no_period"] == "Na Salomo kasaa kyerɛɛ Israel nyinaa"
        assert bible_extra["text_with_period"] == "Na Salomo kasaa kyerɛɛ Israel nyinaa."


def test_select_kumawood_fallback_when_target_ids_absent():
    rows = [
        {"id": "x1", "language": "Fante", "source": "kumawood", "transcription_source": "human", "transcription": "Fante."},
        {"id": "x2", "language": "Asante Twi", "source": "kumawood", "transcription_source": "gemini", "transcription": "Gemini."},
        {"id": "row_a", "language": "Asante Twi", "source": "ghanaopenai/kumawood-speech-transcriptions", "transcription_source": "human", "transcription": "First human."},
        {"id": "row_b", "language": "Asante Twi", "source": "ghanaopenai/kumawood-speech-transcriptions", "transcription_source": "human", "transcription": "Second human."},
        {"id": "row_c", "language": "Asante Twi", "source": "ghanaopenai/kumawood-speech-transcriptions", "transcription_source": "human", "transcription": "Third human."},
        {"id": "row_d", "language": "Asante Twi", "source": "ghanaopenai/kumawood-speech-transcriptions", "transcription_source": "human", "transcription": "Fourth human."},
    ]
    picked = W0.select_kumawood_human_asante_rows(rows, target_ids=("0043", "0007", "0016"), limit=3)
    assert len(picked) == 3
    assert [r["id"] for _, r in picked] == ["row_a", "row_b", "row_c"]


# ---------------------------------------------------------------------------
# 6. Wave 0A pure helpers (G2P, OmniVoice lang_map, Hypa-Orpheus SNAC, ZipVoice)
# ---------------------------------------------------------------------------
def test_wave0a_adapter_pure_helpers():
    # 1. ghana-g2p space-separated IPA
    class FakeGhanaG2P:
        def ipa(self, text: str, sep: str = "") -> str:
            assert sep == " "
            return "a kʷ a a b a"

    assert W0.phonemize_twi_ghana_g2p("  Akwaaba ", g2p_instance=FakeGhanaG2P()) == "a kʷ a a b a"

    # 2. OmniVoice dynamic LANG_IDS registration (set, dict, list)
    m_set = types.SimpleNamespace(LANG_IDS={"tw", "en"})
    assert W0.register_omnivoice_language("twi-asante", lang_map_mod=m_set) is True
    assert "twi-asante" in m_set.LANG_IDS

    m_dict = types.SimpleNamespace(LANG_IDS={"tw": "tw"})
    assert W0.register_omnivoice_language("twi-asante", lang_map_mod=m_dict) is True
    assert "twi-asante" in m_dict.LANG_IDS

    # 3. Hypa-Orpheus SNAC interleave / dedup / deinterleave & m2 continue-speaking prompt
    c0 = [10, 10, 25]
    c1 = [1, 2, 3, 4, 5, 6]
    c2 = [11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34]
    inter = W0.interleave_snac_codes(c0, c1, c2)
    assert len(inter) == 21
    deduped = W0.dedup_snac_frames(inter)
    assert len(deduped) == 14  # frame 1 duplicated coarse code 10 -> dropped
    l1, l2, l3, resyncs = W0.deinterleave_snac_codes(deduped)
    assert resyncs == 0
    assert l1 == [10, 25]
    assert l2 == [1, 2, 5, 6]
    assert l3 == [11, 12, 13, 14, 31, 32, 33, 34]

    prompt_m2 = W0.build_hypa_orpheus_vc_prompt_ids([100, 101], [200, 201], inter, method="m2")
    assert prompt_m2[:2] == [W0.ORPHEUS_START_OF_HUMAN, W0.ORPHEUS_START_OF_TEXT]
    assert prompt_m2[2:6] == [100, 101, 200, 201]
    assert prompt_m2[6:10] == [
        W0.ORPHEUS_END_OF_TEXT,
        W0.ORPHEUS_END_OF_HUMAN,
        W0.ORPHEUS_START_OF_AI,
        W0.ORPHEUS_START_OF_SPEECH,
    ]
    assert prompt_m2[10:] == deduped

    # 4. ghana-voice short-sentence merging & long-passage splitting
    chunks = W0.split_and_merge_sentences_for_ghana_voice(
        "Medɔ wo. Wo ho te sɛn? Yɛbɛkɔ sukuu ɔkyena anɔpa ntɛm paa.",
        min_chars=40,
        max_chars=180,
    )
    assert len(chunks) == 1 and len(chunks[0]) >= 40

    # 5. ZipVoice test-list TSV
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        pwav = root / "ref.wav"
        pwav.write_bytes(b"RIFF")
        tsv = W0.build_zipvoice_test_list_tsv(
            [{"k": 41, "text": "Nnipa nnan bi!"}],
            prompt_wav=pwav,
            prompt_text_univ="wiem nsakrae",
            text_converter_fn=lambda t: W0.convert_twi_africa_g2p_universal(
                t, strict_simple_ascii=True, converter_fn=lambda s: s
            ),
            out_tsv=root / "test.tsv",
        )
        line = tsv.read_text(encoding="utf-8").strip()
        parts = line.split("\t")
        assert len(parts) == 4
        assert parts[0] == "041"
        assert parts[1] == "wiem nsakrae"
        assert parts[3] == "nnipa nnan bi"

    # 6. Build all 6 Wave 0A conditions & verify exact model IDs / params
    conds = W0.build_wave0a_conditions(waxal_s4_wav=Path("/tmp/s4.wav"), waxal_s4_txt=None)
    assert [c.name for c in conds] == list(W0.WAVE0A_ADAPTER_NAMES)
    by_name = {c.name: c for c in conds}
    assert by_name["voxcpm2_ghana"].model_id == W0.VOXCPM2_GHANA_REPO
    assert by_name["voxcpm2_ghana"].params["normalize"] is False
    assert by_name["omnivoice_ghana"].params["subfolder"] == "checkpoint-45000"
    assert by_name["omnivoice_ghana"].params["language"] == "twi-asante"
    assert by_name["audiodit_twi_prompted"].params["ref_target_dbfs"] == -23.0
    assert by_name["hypa_orpheus_ext"].model_id == W0.HYPA_ORPHEUS_EXT_REPO
    assert by_name["ghana_voice_asante"].params["weights_format"] == "pytorch_safetensors"
    assert by_name["ghana_fast_voice_base"].model_id == W0.GHANA_FAST_VOICE_BASE_REPO


# ---------------------------------------------------------------------------
# 7. Wave 0A mock dry-run: screen -> auto-promote, fail-isolation, resume, CU cap
# ---------------------------------------------------------------------------
def _make_mini_eval_fixture(root: Path):
    """Build a fast 12-clip fixture covering all 9 ear-test ks + 3 screen ks."""
    tonal = _synth_tonal_utterance([210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0], sr=16000)
    flat = _synth_tonal_utterance([150.0] * 9, sr=16000)

    # 4 screen ks (all in SCREEN_10_KS) + remaining ear-test ks = 10 total clips
    ks = (41, 100, 102, 106, 137, 153, 172, 182, 189, 211)
    screen_ks = (41, 100, 172, 189)
    sents = [{"k": k, "row": i, "id": f"c_{k:03d}", "text": f"Asante Twi sentence {k}."} for i, k in enumerate(ks)]
    sents_path = B.write_json_atomic(root / "eval_mini.json", sents)

    real_dir = root / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    for s in sents:
        k = s["k"]
        sf.write(real_dir / f"{k:03d}.wav", flat if k == 153 else tonal, 16000)

    base_rows = []
    for s in sents:
        base_rows.append({"set": "f5v2_ref_bible", "k": s["k"], "tone_bacc": 0.50})
        base_rows.append({"set": "f5v2_ref_waxal_s4", "k": s["k"], "tone_bacc": 0.48})
    base_csv = root / "baseline.csv"
    pd.DataFrame(base_rows).to_csv(base_csv, index=False)
    return sents_path, real_dir, base_csv, screen_ks, tonal, flat


def test_wave0a_orchestration_fail_isolation_promotion_resume_eval_v2_and_cu_cap():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, real_dir, base_csv, screen_ks, tonal, flat = _make_mini_eval_fixture(root)

        conds = [
            B.ConditionSpec(name="voxcpm2_ghana", backend="good_b", ref_name="waxal_s4", model_id="m/good"),
            B.ConditionSpec(name="ghana_fast_voice_base", backend="k2_fail", ref_name="waxal_s4", model_id="m/k2"),
            B.ConditionSpec(name="omnivoice_ghana", backend="flat_b", ref_name="waxal_s4", model_id="m/flat"),
        ]
        calls = {"good_b": 0, "k2_fail": 0, "flat_b": 0}
        fail_flag = {"k2": True}

        def synth_good(cond, sentences, out_wav_dir, device, cu_per_hour, seed):
            calls["good_b"] += 1
            return B.run_timed_synthesis(
                sentences=sentences,
                synth_one_fn=lambda s, i, sd: (flat if s["k"] == 153 else tonal, 16000),
                out_wav_dir=out_wav_dir,
                device="cpu",
                cu_per_hour=cu_per_hour,
                seed=seed,
            )

        def synth_k2(cond, sentences, out_wav_dir, device, cu_per_hour, seed):
            calls["k2_fail"] += 1
            if fail_flag["k2"]:
                raise RuntimeError("zipvoice/k2 wheel incompatible on Colab Python 3.13")
            # Return flat audio so voxcpm2_ghana stays the sole Top-1 promoted winner on resume
            return B.run_timed_synthesis(
                sentences=sentences,
                synth_one_fn=lambda s, i, sd: (flat, 16000),
                out_wav_dir=out_wav_dir,
                device="cpu",
                cu_per_hour=cu_per_hour,
                seed=seed,
            )

        def synth_flat(cond, sentences, out_wav_dir, device, cu_per_hour, seed):
            calls["flat_b"] += 1
            return B.run_timed_synthesis(
                sentences=sentences,
                synth_one_fn=lambda s, i, sd: (flat, 16000),
                out_wav_dir=out_wav_dir,
                device="cpu",
                cu_per_hour=cu_per_hour,
                seed=seed,
            )

        def mock_eval_v2(cand_dir, out_dir, sentences_path, ref_dir=None, real_parquet=None, set_name="", workers=1, baseline_csv=None):
            return {
                "overall": {"tone_bacc_2class_mean": 0.88, "unit_r_mean": 0.77, "trans_r_mean": 0.72},
                "slices": {"asante_clean_18": {"tone_bacc_2class_mean": 0.90, "unit_r_mean": 0.80}},
                "tier4_guardrail": {
                    "on_means": {"tier4_pass_count": 6, "tier4_all_pass": True},
                    "clip_mean_pass_count": 5.8,
                },
            }

        out_dir = root / "local_0a"
        drive_dir = root / "drive_0a"
        synths = {"good_b": synth_good, "k2_fail": synth_k2, "flat_b": synth_flat}

        # Run 1: k2 fails cleanly (fail-isolated), good_b wins screen & auto-promotes to full set
        res1 = W0.run_wave0a_probes(
            conditions=conds,
            sentences_path=sents_path,
            out_dir=out_dir,
            drive_out_dir=drive_dir,
            baseline_csv=base_csv,
            real_dir=real_dir,
            full_30=False,
            promote_top=1,
            screen_ks=screen_ks,
            device="cpu",
            cu_cap=5.0,
            eval_workers=1,
            synthesizers=synths,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
            eval_v2_fn=mock_eval_v2,
        )
        assert res1["counts"]["errored"] == 1
        assert res1["promoted_conditions"] == ["voxcpm2_ghana_full30"]
        assert calls == {"good_b": 2, "k2_fail": 1, "flat_b": 1}
        assert (drive_dir / "ghana_fast_voice_base" / "error.json").exists()
        assert (drive_dir / "wave0a_summary.json").exists()

        # Verify all 9 ear-test WAVs exported for promoted full run!
        for k in W0.EAR_TEST_WAVE0_KS:
            assert (drive_dir / "ear_test_wavs" / f"{k}_voxcpm2_ghana_full30.wav").exists()

        # Verify Eval v2 metrics attached cleanly
        prom_rec = res1["promoted_results"][0]
        assert prom_rec["v2_tone_bacc_2class"] == pytest.approx(0.88)
        assert prom_rec["cer_pct"] == pytest.approx(0.0)

        # Run 2 (Resume): completed runs MUST be skipped; previously errored k2 retries and succeeds!
        fail_flag["k2"] = False
        res2 = W0.run_wave0a_probes(
            conditions=conds,
            sentences_path=sents_path,
            out_dir=root / "fresh_local_0a",  # fresh local SSD simulates Colab reconnect!
            drive_out_dir=drive_dir,
            baseline_csv=base_csv,
            real_dir=real_dir,
            full_30=False,
            promote_top=1,
            screen_ks=screen_ks,
            device="cpu",
            cu_cap=5.0,
            eval_workers=1,
            synthesizers=synths,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
            eval_v2_fn=mock_eval_v2,
        )
        assert calls["good_b"] == 2   # skipped both screen & promoted_full30 from Drive!
        assert calls["flat_b"] == 1   # skipped screen from Drive!
        assert calls["k2_fail"] == 2  # retried failed run!
        assert res2["counts"]["errored"] == 0

        # Run 3 (CU cap guard): cu_spent_before >= cu_cap skips all runs without invoking synthesizers
        calls_before = dict(calls)
        res3 = W0.run_wave0a_probes(
            conditions=conds,
            sentences_path=sents_path,
            out_dir=root / "cap_local_0a",
            baseline_csv=base_csv,
            real_dir=real_dir,
            full_30=False,
            promote_top=1,
            screen_ks=screen_ks,
            device="cpu",
            cu_cap=5.0,
            cu_spent_before=5.2,
            eval_workers=1,
            synthesizers=synths,
            skip_asr=True,
        )
        assert calls == calls_before
        assert res3["counts"]["skipped"] == 3
        assert all(r["status"] == "skipped_cu_cap" for r in res3["conditions"])


# ---------------------------------------------------------------------------
# 8. Wave 0B mock dry-run: Stage 1 -> Stage 2 ablations -> Stage 3 + Combine
# ---------------------------------------------------------------------------
def test_wave0b_stage2_ablation_matrix_and_end_to_end_dry_run():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, real_dir, base_csv, screen_ks, tonal, flat = _make_mini_eval_fixture(root)

        # Create a 3-ref manifest (including native_asante) + bible extra ref + fake r3_s750 LoRA dir
        r3_lora_dir = root / "r3_model_best"
        r3_lora_dir.mkdir()
        (r3_lora_dir / "lora_weights.safetensors").write_bytes(b"mock")

        refs = []
        for rid, amp in (("waxal_s4_twi_898", 0.08), ("speaker17_anchor", 0.12), ("native_asante", 0.25)):
            raw_p = root / f"{rid}_raw.wav"
            norm_p = root / f"{rid}_n20.wav"
            sf.write(raw_p, _make_speech_with_silence(sr=16000, active_amp=amp, dur_speech=0.6), 16000)
            W0.write_loudness_matched_wav(raw_p, norm_p, target_rms_dbfs=-20.0)
            refs.append(
                {
                    "ref_id": rid,
                    "group": "baseline_control" if rid == "native_asante" else "waxal_studio",
                    "raw_wav": str(raw_p),
                    "norm_wav": str(norm_p),
                    "target_rms_dbfs": -20.0,
                    "text": f"Reference transcript for {rid}.",
                }
            )
        bible_raw = root / "bible_raw.wav"
        sf.write(bible_raw, _make_speech_with_silence(sr=16000, active_amp=0.14, dur_speech=0.6), 16000)
        manifest = {
            "refs": refs,
            "extra_refs": {
                "bible": {
                    "ref_id": "bible",
                    "raw_wav": str(bible_raw),
                    "norm_wav": str(bible_raw),
                    "text": "Na Salomo kasaa kyerɛɛ Israel nyinaa",
                    "text_no_period": "Na Salomo kasaa kyerɛɛ Israel nyinaa",
                    "text_with_period": "Na Salomo kasaa kyerɛɛ Israel nyinaa.",
                }
            },
        }

        # Verify Stage 2 ablation coverage directly
        s2_runs = W0.build_wave0b_stage2_runs(
            top_refs=refs[:2],
            ref_manifest=manifest,
            base_model_id="mock/ghana-tts-72k",
            r3_lora_path=r3_lora_dir,
            out_runs_dir=root / "s2_check",
            loudness_cache_dir=root / "loud_cache",
        )
        top0_runs = [r for r in s2_runs if r["ref_name"] == "waxal_s4_twi_898" and r["model_tag"] == "r3_s750"]
        assert {r["params"]["cfg_value"] for r in top0_runs} == {1.4, 2.0, 2.4, 3.0}
        assert {r["params"]["inference_timesteps"] for r in top0_runs} == {10, 20, 26}
        assert {r["params"]["use_lang_tag"] for r in top0_runs} == {True, False}
        assert {"raw", "n16db", "n20db", "n24db"}.issubset({r["loudness_tag"] for r in top0_runs})

        # Verify bible trailing-period ablation (with & without period)
        bible_runs = [r for r in s2_runs if r["ref_name"] == "bible"]
        assert any(r["ref_text"].endswith(".") for r in bible_runs)
        assert any(not r["ref_text"].endswith(".") for r in bible_runs)

        # Verify prompt-free control on BOTH r3_s750 and zs_72k
        pf_runs = [r for r in s2_runs if r["ref_name"] == "none"]
        assert {r["model_tag"] for r in pf_runs} == {"r3_s750", "zs_72k"}

        # Verify native_asante raw control included
        assert any(r["ref_name"] == "native_asante" and r["loudness_tag"] == "raw" for r in s2_runs)

        # Now run end-to-end Wave 0B dry-run (Stage 1 -> Stage 2 -> Stage 3) + resume + combine!
        batch_calls: list[int] = []

        def mock_batch_synth(batch_spec: dict) -> dict:
            batch_calls.append(len(batch_spec["runs"]))
            sents = B.load_sentences(Path(batch_spec["sentences_path"]))
            runs_out = {}
            for r in batch_spec["runs"]:
                rid = r["run_id"]
                wdir = Path(r["out_wav_dir"])
                use_good = ("waxal_s4_twi_898" in rid) or ("speaker17_anchor" in rid)
                meta = B.run_timed_synthesis(
                    sentences=sents,
                    synth_one_fn=(
                        (lambda s, i, sd: (flat if s["k"] == 153 else tonal, 16000))
                        if use_good
                        else (lambda s, i, sd: (flat, 16000))
                    ),
                    out_wav_dir=wdir,
                    device="cpu",
                    cu_per_hour=2.73,
                    seed=0,
                    extra_meta={"run_id": rid, "optimize_used": True},
                )
                runs_out[rid] = meta
            return {"n_model_loads": 1, "n_runs": len(runs_out), "runs": runs_out}

        out_root = root / "wave0_local"
        drive_root = root / "wave0_drive"
        wb_sum = W0.run_wave0b_sweep(
            ref_manifest=manifest,
            base_model_id="mock/ghana-tts-72k",
            r3_lora_path=r3_lora_dir,
            sentences_path=sents_path,
            out_dir=out_root / "wave0b",
            drive_out_dir=drive_root / "wave0b",
            baseline_csv=base_csv,
            real_dir=real_dir,
            screen_ks=screen_ks,
            stage1_models=("r3_s750", "zs_72k"),
            top_refs_k=2,
            promote_top=2,
            device="cpu",
            optimize=True,
            cu_cap=5.0,
            eval_workers=1,
            batch_synth_fn=mock_batch_synth,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
            run_eval_v2_flag=False,
        )
        assert len(batch_calls) == 3  # Stage 1, Stage 2, Stage 3 (1 single-load batch per stage)
        assert wb_sum["counts"]["stage1"] == 6
        assert wb_sum["counts"]["stage3_full30"] == 2
        assert wb_sum["counts"]["errored"] == 0
        assert set(wb_sum["top_stage1_refs"]) == {"waxal_s4_twi_898", "speaker17_anchor"}

        # Resume on fresh local dir skips ALL 3 stages without invoking batch_synth_fn!
        calls_before = list(batch_calls)
        wb_resume = W0.run_wave0b_sweep(
            ref_manifest=manifest,
            base_model_id="mock/ghana-tts-72k",
            r3_lora_path=r3_lora_dir,
            sentences_path=sents_path,
            out_dir=root / "wave0b_fresh_local",
            drive_out_dir=drive_root / "wave0b",
            baseline_csv=base_csv,
            real_dir=real_dir,
            screen_ks=screen_ks,
            stage1_models=("r3_s750", "zs_72k"),
            top_refs_k=2,
            promote_top=2,
            device="cpu",
            optimize=True,
            cu_cap=5.0,
            eval_workers=1,
            batch_synth_fn=mock_batch_synth,
            asr_transcribe_fn=lambda wav, sent: sent["text"],
            run_eval_v2_flag=False,
        )
        assert batch_calls == calls_before
        assert wb_resume["counts"]["stage3_full30"] == 2

        # Combine Wave 0B (+ absent Wave 0A) into unified leaderboard & ear-test bundle
        combined = W0.combine_wave0_outputs(
            out_dir=out_root,
            drive_out_dir=drive_root,
        )
        assert (drive_root / "wave0_summary.json").exists()
        assert (drive_root / "wave0_summary.md").exists()
        assert combined["counts"]["locked_30_ok"] == 2
        prom0 = wb_sum["promoted_stage3_runs"][0]
        for k in W0.EAR_TEST_WAVE0_KS:
            assert (drive_root / "ear_test_wavs" / f"{k}_{prom0}.wav").exists()

        # Verify Wave 0B CU cap guard skips all pending runs with zero batch calls
        calls_cap: list[int] = []
        wb_cap = W0.run_wave0b_sweep(
            ref_manifest=manifest,
            base_model_id="mock/ghana-tts-72k",
            r3_lora_path=r3_lora_dir,
            sentences_path=sents_path,
            out_dir=root / "wave0b_cap_local",
            baseline_csv=base_csv,
            real_dir=real_dir,
            screen_ks=screen_ks,
            stage1_models=("r3_s750",),
            top_refs_k=1,
            promote_top=1,
            device="cpu",
            cu_cap=5.0,
            cu_spent_before=5.5,
            eval_workers=1,
            batch_synth_fn=lambda spec: calls_cap.append(len(spec["runs"])) or {"runs": {}},
            skip_asr=True,
            run_eval_v2_flag=False,
        )
        assert calls_cap == []
        assert wb_cap["counts"]["skipped"] > 0
        assert all(r["status"] == "skipped_cu_cap" for r in wb_cap["conditions"])


def test_zipvoice_missing_k2_raises_clear_fail_isolated_error():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ref_wav = root / "s4.wav"
        sf.write(ref_wav, np.zeros(1600, dtype=np.float32), 16000)
        cond = B.ConditionSpec(
            name="ghana_fast_voice_base",
            backend="ghana_fast_voice_base",
            ref_name="waxal_s4",
            model_id=W0.GHANA_FAST_VOICE_BASE_REPO,
            ref_wav=str(ref_wav),
            ref_text="Wiem nsakraeɛ ho nkaebɔ.",
        )
        with pytest.raises(RuntimeError, match="zipvoice / k2 runtime unavailable"):
            W0.synthesize_ghana_fast_voice_base(
                cond=cond,
                sentences=[{"k": 41, "id": "c41", "text": "Nnipa nnan bi."}],
                out_wav_dir=root / "out" / "wavs",
                device="cpu",
                cu_per_hour=2.73,
                seed=0,
            )


def test_maybe_run_eval_v2_live_integration_when_present():
    v2_script = REPO_ROOT / "scripts" / "stage3_eval_v2.py"
    if not v2_script.exists():
        pytest.skip("scripts/stage3_eval_v2.py not present")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sents_path, real_dir, base_csv, _, tonal, flat = _make_mini_eval_fixture(root)
        cand_dir = root / "cand"
        cand_dir.mkdir()
        for s in B.load_sentences(sents_path):
            k = int(s["k"])
            sf.write(cand_dir / f"{k:03d}.wav", flat if k == 153 else tonal, 16000)

        out = W0.maybe_run_eval_v2(
            cond_name="live_v2_check",
            cand_wav_dir=cand_dir,
            cond_out_dir=root / "cond_out",
            sentences_path=sents_path,
            baseline_csv=base_csv,
            real_dir=real_dir,
            workers=1,
        )
        assert out is not None
        assert math.isfinite(out["v2_tone_bacc_2class"])
        assert math.isfinite(out["v2_unit_r"])
        assert out["v2_tier4_pass_count"] is not None
        assert (root / "cond_out" / "eval_v2" / "eval_v2_summary.json").exists()


# ---------------------------------------------------------------------------
# 9. Notebook schema (`nbformat == 4`) & AST syntax validation
# ---------------------------------------------------------------------------
def test_wave0_colab_notebook_valid_schema_ast_and_contracts():
    nb_path = REPO_ROOT / "stage3_wave0_probes_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "L4"

    try:
        import nbformat

        nbformat.validate(nb)
    except ImportError:
        pass

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7

    all_code: list[str] = []
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"stage3_wave0_probes_colab.ipynb:cell_{i}")
        # Never import or reference google.colab.userdata (causes Colab Web UI modal/timeout crashes)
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
    assert ns["BRANCH"] == "stage3-wave0-probes"
    assert ns["CU_CAP"] == 5.0
    assert ns["DRIVE_OUT_DIR"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/wave0_probes"
    assert ns["EAR_TEST_DRIVE_DIR"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/wave0_probes/ear_test_wavs"
    assert ns["RUN_WAVE0B"] is True
    assert ns["RUN_WAVE0A"] is True
    assert ns["WAVE0A_FULL_30"] is False
    assert ns["FORCE_RERUN"] is False

    # Verify essential Wave 0 contracts across notebook cells
    for token in (
        "nvidia-smi",
        "2.73",
        "drive.mount",
        ".hf_token",
        "300e4260b5",
        "--system-site-packages",
        "--without-pip",
        "torch_constraints.txt",
        ".ready",
        "stage3_wave0_probes.py",
        "prepare-refs",
        "run-wave0b",
        "run-wave0a",
        "combine",
        "--voxcpm-python",
        "--voxcpm2-python",
        "--omnivoice-python",
        "--audiodit-python",
        "--hypa-orpheus-python",
        "--ghana-voice-python",
        "--zipvoice-python",
        "ghana-g2p",
        "omnivoice>=0.2.1",
        "ghana-audiodit",
        "snac",
        "neucodec",
        "ZipVoice",
        "wave0_summary.json",
        "ear_test_wavs",
    ):
        assert token in joined, f"Missing expected contract token in notebook: {token!r}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
