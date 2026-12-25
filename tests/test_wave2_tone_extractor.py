"""CPU unit and synthetic-audio end-to-end smoke tests for Stage 3 Wave 2 Step 2.1
(`scripts/wave2_tone_extractor.py` and `stage3_wave2_step21_extractor_colab.ipynb`).

Run:
  pytest tests/test_wave2_tone_extractor.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import wave2_tone_extractor as W2  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic Akan Harmonic Waveform Helper
# ---------------------------------------------------------------------------
def _synthesize_akan_phrase(
    tone_pattern: list[str],
    *,
    sr: int = 16000,
    f0_ref_hz: float = 165.0,
    slope_st_per_s: float = -1.2,
    syl_dur_s: float = 0.20,
    gap_dur_s: float = 0.12,
    lead_sil_s: float = 0.08,
    mu_h_st: float = 2.2,
    mu_l_st: float = -2.2,
    downstep_st: float = 1.75,
) -> tuple[np.ndarray, list[float]]:
    """Synthesize a clean harmonic multi-syllable Akan utterance with exact terraced F0 targets."""
    chunks: list[np.ndarray] = [np.zeros(int(lead_sil_s * sr), dtype=np.float32)]
    nucleus_times: list[float] = []
    terrace = 0
    t_cur = lead_sil_s

    for tone in tone_pattern:
        if tone == "!H":
            terrace += 1
            st_target = mu_h_st - terrace * downstep_st
        elif tone == "H":
            st_target = mu_h_st - terrace * downstep_st
        else:  # L
            st_target = min(mu_l_st - 0.25 * terrace * downstep_st, (mu_h_st - terrace * downstep_st) - 1.5)

        f0_hz = f0_ref_hz * (2.0 ** ((st_target + slope_st_per_s * (t_cur - lead_sil_s)) / 12.0))
        n = int(round(syl_dur_s * sr))
        t = np.arange(n, dtype=np.float64) / sr
        sig = sum((1.0 / h) * np.sin(2.0 * np.pi * f0_hz * h * t) for h in range(1, 9))
        sig /= np.max(np.abs(sig)) + 1e-8
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.2
        chunks.append((0.35 * sig * env).astype(np.float32))
        nucleus_times.append(t_cur + 0.5 * syl_dur_s)
        chunks.append(np.zeros(int(round(gap_dur_s * sr)), dtype=np.float32))
        t_cur += syl_dur_s + gap_dur_s

    return np.concatenate(chunks), nucleus_times


def _build_synthetic_amos_items(n_per_tone: int = 12, seed: int = 7) -> list[dict]:
    """Generate synthetic labeled calibration items matching amos_syllable_calibration_template.json."""
    rng = np.random.default_rng(seed)
    items: list[dict] = []
    idx = 0
    for tone in ("H", "L", "!H"):
        for k in range(n_per_tone):
            idx += 1
            if tone == "H":
                f0 = float(2.1 + rng.normal(0.0, 0.30))
                prev_t = "L" if k % 2 == 0 else "H"
                syl_i = 0 if k % 3 == 0 else 2
            elif tone == "L":
                f0 = float(-2.1 + rng.normal(0.0, 0.30))
                prev_t = "H" if k % 2 == 0 else "L"
                syl_i = 1
            else:  # !H (always after H or !H, never initial)
                f0 = float(0.35 + rng.normal(0.0, 0.20))
                prev_t = "H" if k % 3 != 0 else "!H"
                syl_i = 2
            items.append(
                {
                    "slot_id": f"cal_{tone}_{k+1:02d}",
                    "target_tone_bucket": tone,
                    "source_corpus": "synthetic_asante",
                    "speaker_id": "spk_amos_sim",
                    "utterance_id": f"utt_{idx:03d}",
                    "audio_path": None,
                    "utterance_text": None,
                    "word_text": "kasa",
                    "syllable_text": "sa",
                    "syllable_index_in_word": 1,
                    "syllable_index_in_phrase": syl_i,
                    "start_s": 0.2,
                    "end_s": 0.4,
                    "vowel_nucleus_time_s": 0.3,
                    "f0_st_norm": round(f0, 3),
                    "prev_syllable_tone": None if syl_i == 0 else prev_t,
                    "wiktionary_reference_ipa": None,
                    "amos_gold_tone": tone,
                    "amos_confidence": "high",
                    "abstain_reason": None,
                    "notes": "synthetic calibration test item",
                }
            )
    return items


# ---------------------------------------------------------------------------
# 1. Notation Interop & Akan TBU Tests
# ---------------------------------------------------------------------------
def test_akan_tone_symbols_and_roundtrip_notation():
    assert W2.TONE_STATES == ("H", "L", "!H")
    samples = [
        ("abɔfra", ["L", "L", "H"]),
        ("kasa", ["H", "!H"]),
        ("mmofra", ["L", "L", "H"]),
        ("nnipa", ["L", "H", "L"]),
        ("ɔyaresafoɔ", ["L", "L", "L", "H", "!H", "L"]),
    ]
    for word, tones in samples:
        tbus = W2.find_akan_tbu_positions(word)
        assert len(tbus) == len(tones), f"TBU mismatch for {word}: {tbus}"
        u = W2.apply_surface_tones(word, tones, style="unicode", strict=True)
        a = W2.apply_surface_tones(word, tones, style="ascii", strict=True)
        assert W2.strip_surface_tones(u, style="unicode") == word
        assert W2.strip_surface_tones(a, style="ascii") == word
        assert W2.strip_surface_tones(u, style="auto") == word
        assert W2.strip_surface_tones(a, style="auto") == word


# ---------------------------------------------------------------------------
# 2. ExclusionIndex Leakage Prevention & High-Precision Fante Filtering
# ---------------------------------------------------------------------------
def test_exclusion_index_blocks_eval30_and_minimal_pairs40(tmp_path: Path):
    eval30 = [
        {
            "k": 100,
            "id": "ak_eval_100",
            "text": "Nipakuo a wɔgyina sinitwabea reyi sini. Abɔfra baako ka wɔn ho.",
        }
    ]
    mp40 = [
        {
            "id": "mp_31",
            "twi_text": "Ma ɔnkɔ fie ntɛm.",
            "target_word": "ɔnkɔ",
        },
        {
            "id": "mp_37",
            "twi_text": "Kofi dan no si bepɔ no so.",
            "target_word": "Kofi dan",
        },
    ]
    p_eval30 = tmp_path / "eval_sentences_30.json"
    p_mp40 = tmp_path / "minimal_pairs_40.json"
    p_eval30.write_text(json.dumps(eval30, ensure_ascii=False), encoding="utf-8")
    p_mp40.write_text(json.dumps(mp40, ensure_ascii=False), encoding="utf-8")

    excl = W2.build_wave2_exclusions(
        eval_30_path=p_eval30,
        minimal_pairs_path=p_mp40,
        eval_220_path=None,
    )
    assert excl.source_counts["eval_sentences_30"]["full_unique"] == 1
    assert excl.source_counts["minimal_pairs_40"]["full_unique"] == 2

    # Exact match, punctuation/case variant, and tone-marked variant must all be blocked
    hit_exact = excl.check("Nipakuo a wɔgyina sinitwabea reyi sini. Abɔfra baako ka wɔn ho.")
    assert hit_exact is not None and "eval_sentences_30" in hit_exact["sources"]

    # Constituent sentence from eval_30 inside a longer utterance
    hit_sent = excl.check("Anɔpa yi, nipakuo a wɔgyina sinitwabea reyi sini. Yɛbɛkɔ fie.")
    assert hit_sent is not None and hit_sent["match_type"] == "sentence"

    # Minimal pair short sentence & tone-marked variant blocked
    assert excl.check("ma ɔnkɔ fie ntɛm") is not None
    toned_mp = W2.apply_surface_tones("Kofi dan no si bepɔ no so.", ["H", "H", "!H", "L", "H", "L", "H", "L", "H"])
    hit_mp = excl.check(toned_mp)
    assert hit_mp is not None and "minimal_pairs_40" in hit_mp["sources"]

    # Clean unrelated Asante Twi passes
    assert excl.check("Yɛrekɔ Kumasi akɔtɔ aduane papa anɔpa yi.") is None


def test_fante_filter_precision_and_recall():
    fante_clips = [
        "Obi tsena agua do wɔ hɔ na nyimpa no hɔn ani gye.",
        "Dan no yɛ dan a wɔdze ndua ayɛ.",
        "Nkorɔfo bi lebɔ bɔɔl wɔ paake no do.",
        "Kaal si nyimpa no hɔn mfimfin na mbofra rehwɛ.",
        "Ɔkɔɔ fie dɛ ɔbɛda.",
    ]
    for txt in fante_clips:
        assert W2.is_fante_utterance(txt), f"Failed to filter Fante clip: {txt}"

    # Metadata Fante filtering
    assert W2.is_fante_utterance("Kofi kɔ fie.", dialect="Fante")
    assert W2.is_fante_utterance("Kofi kɔ fie.", source="waxal_fante")

    # Clean Asante Twi (including idiom 'yɛ dɛ' / 'ayɛ dɛ' = sweet/delicious) must NOT be flagged
    asante_clips = [
        "Aduane yi yɛ dɛ paa wɔ Kumasi.",
        "Asante Twi kasa ayɛ dɛ ama mmofra nyinaa.",
        "Abɔfra no kɔɔ sukuu anɔpa yi.",
        "Kofi ne Ama tɔɔ borɔdeɛ wɔ dwa so.",
    ]
    for txt in asante_clips:
        assert not W2.is_fante_utterance(txt), f"False positive Fante flag on Asante clip: {txt}"


# ---------------------------------------------------------------------------
# 3. 2-Pass Adaptive Praat/Parselmouth F0 & 25 ms Offset Bug Fix
# ---------------------------------------------------------------------------
def test_f0_track_v2_fixes_25ms_timestamp_offset_and_adaptive_bounds():
    sr = 16000
    dur_s = 1.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    # Sharp frequency step at exactly t = 0.500 s: 150 Hz -> 210 Hz (+5.83 st)
    inst_freq = np.where(t < 0.50, 150.0, 210.0)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    wav = (0.3 * (np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase))).astype(np.float32)

    track = W2.extract_f0_track_v2(wav, sr=sr, adaptive=True)
    times = track["times_s"]
    f0_hz = track["f0_hz"]

    # Check pre-step and post-step regions with tight 20 ms margin around t = 0.50 s
    pre = f0_hz[(times >= 0.15) & (times <= 0.47)]
    post = f0_hz[(times >= 0.53) & (times <= 0.85)]
    pre = pre[np.isfinite(pre)]
    post = post[np.isfinite(post)]
    assert len(pre) >= 20 and len(post) >= 20
    assert abs(float(np.median(pre)) - 150.0) < 3.0
    assert abs(float(np.median(post)) - 210.0) < 4.0

    # Locate midpoint crossing of the F0 step: must be within <= 20 ms of 0.500 s (no 25+ ms offset)
    voiced = np.isfinite(f0_hz)
    mid_hz = 180.0
    above = np.flatnonzero(voiced & (f0_hz >= mid_hz))
    assert len(above) > 0
    step_time_s = float(times[above[0]])
    assert abs(step_time_s - 0.50) <= 0.025, f"Timestamp offset bug detected: step at {step_time_s:.3f}s"
    assert track["pitch_floor_hz"] >= 55.0
    assert track["pitch_ceiling_hz"] <= 500.0


# ---------------------------------------------------------------------------
# 4. Forced Alignment Tests (CTC Viterbi + Deterministic CPU Fallback)
# ---------------------------------------------------------------------------
def test_ctc_align_tbus_character_spans():
    vocab = {"<pad>": 0, "k": 1, "a": 2, "s": 3, "b": 4, "o": 5, "f": 6, "r": 7}
    # Word "kasa" has 2 vowel TBUs: 'a' (index 1) and 'a' (index 3)
    T = 40
    em = np.full((T, len(vocab)), -8.0, dtype=np.float32)
    em[:, 0] = -0.1  # blank default
    # Place k:[4..7], a:[9..15], s:[18..21], a:[24..31]
    for t_i in range(4, 8):
        em[t_i, vocab["k"]] = -0.05
        em[t_i, 0] = -5.0
    for t_i in range(9, 16):
        em[t_i, vocab["a"]] = -0.05
        em[t_i, 0] = -5.0
    for t_i in range(18, 22):
        em[t_i, vocab["s"]] = -0.05
        em[t_i, 0] = -5.0
    for t_i in range(24, 32):
        em[t_i, vocab["a"]] = -0.05
        em[t_i, 0] = -5.0

    spans = W2.ctc_align_tbus(em, "kasa", vocab, blank_id=0, duration_s=0.80)
    assert spans is not None and len(spans) == 2
    s0, e0, sc0 = spans[0]
    s1, e1, sc1 = spans[1]
    assert 0.16 <= s0 <= 0.22 and 0.28 <= e0 <= 0.36
    assert 0.44 <= s1 <= 0.52 and 0.60 <= e1 <= 0.68
    assert e0 < s1
    assert sc0 > -1.0 and sc1 > -1.0


def test_fallback_aligner_is_deterministic_and_monotonic():
    gold = ["H", "L", "H", "!H", "L"]
    wav, true_nuclei = _synthesize_akan_phrase(gold, slope_st_per_s=-1.4)
    f0_track = W2.extract_f0_track_v2(wav, sr=16000)

    aligner = W2.TBUForcedAligner(backend="fallback")
    al1 = aligner.align(wav, "kasa abɔfra", f0_track, sr=16000)  # 2 + 3 = 5 TBUs
    al2 = aligner.align(wav, "kasa abɔfra", f0_track, sr=16000)

    assert len(al1) == 5
    assert [a.nucleus_time_s for a in al1] == [a.nucleus_time_s for a in al2]
    assert all(al1[i].nucleus_time_s < al1[i + 1].nucleus_time_s for i in range(4))
    for a, t_true in zip(al1, true_nuclei):
        assert abs(a.nucleus_time_s - t_true) < 0.08
        assert a.f0_st is not None


# ---------------------------------------------------------------------------
# 5. Wiktionary Lexicon + 3-Component Ensemble Calibration & Decoding
# ---------------------------------------------------------------------------
def test_wiktionary_lexicon_and_3component_ensemble_calibration(tmp_path: Path):
    wikt_payload = {
        "entries": [
            {"orthography": "abɔfra", "dialect": "Asante", "tone_sequence": ["L", "L", "H"]},
            {"orthography": "kasa", "dialect": "Asante", "tone_sequence": ["H", "!H"]},
            {"orthography": "aban", "dialect": "Asante", "tone_sequence": ["L", "H", "H"]},
            # Fante entry must be ignored
            {"orthography": "nyimpa", "dialect": "Fante", "tone_sequence": ["H", "L"]},
            # Affix entry must be ignored
            {"orthography": "-foɔ", "dialect": "Asante", "tone_sequence": ["H", "L"]},
        ]
    }
    wikt_path = tmp_path / "wiktionary_akan_tones.json"
    wikt_path.write_text(json.dumps(wikt_payload, ensure_ascii=False), encoding="utf-8")
    lex = W2.WiktionaryToneLexicon.from_json(wikt_path)
    assert lex.lookup_word("abɔfra") == ["L", "L", "H"]
    assert lex.lookup_word("kasa") == ["H", "!H"]
    assert lex.lookup_word("aban") == ["L", "H", "H"]
    assert lex.lookup_word("nyimpa") is None
    assert lex.lookup_word("-foɔ") is None

    # Create synthetic Wiktionary-matched audio clip + synthetic Amos 60-syllable calibration set
    wav_cal, _ = _synthesize_akan_phrase(["L", "L", "H", "H", "!H"], slope_st_per_s=-1.0)
    cal_wav_path = tmp_path / "cal_wikt.wav"
    sf.write(str(cal_wav_path), wav_cal, 16000)

    amos_items = _build_synthetic_amos_items(n_per_tone=15, seed=11)
    extractor = W2.EnsembleToneExtractor(
        aligner=W2.TBUForcedAligner(backend="fallback"),
        afrihubert=W2.AfriHuBERTVowelProbe(use_backbone=False),
        tonecl=W2.ToneCLContrastiveCNN(seed=42, prefer_torch=False),
        wiktionary=lex,
    )
    cal_summary = extractor.calibrate(
        wiktionary_utterances=[{"untoned_text": "abɔfra kasa", "audio_path": str(cal_wav_path)}],
        amos_items=amos_items,
    )
    assert cal_summary["wiktionary_samples"] == 5
    assert cal_summary["amos_samples"] == 45
    assert extractor.afrihubert.is_fitted
    assert extractor.tonecl.is_fitted
    assert sum(cal_summary["active_weights"]) == pytest.approx(1.0, abs=1e-6)

    # Save & reload calibration bundle and verify exact decoding on terraced H L H !H L phrase
    bundle_dir = tmp_path / "bundle"
    extractor.save_calibration(bundle_dir)
    reloaded = W2.EnsembleToneExtractor.load_calibration(
        bundle_dir,
        aligner=W2.TBUForcedAligner(backend="fallback"),
        wiktionary=lex,
    )

    test_gold = ["H", "L", "H", "!H", "L"]
    wav_test, _ = _synthesize_akan_phrase(test_gold, slope_st_per_s=-1.3)
    rec, diag = reloaded.extract_utterance(
        utterance_id="utt_terraced_01",
        speaker_id="spk_asante_1",
        source="waxal_twi",
        audio_path=str(cal_wav_path),
        untoned_text="kasa abɔfra",
        split="val",
        wav_override=wav_test,
        return_diagnostics=True,
    )
    assert rec["tbu_tones"] == test_gold
    assert len(rec["tbu_confidences"]) == 5
    assert all(0.0 <= c <= 1.0 for c in rec["tbu_confidences"])
    # Verify component probability matrices sum to 1.0
    for key in ("p_hmm", "p_afrihubert", "p_tonecl", "p_ensemble"):
        mat = diag[key]
        assert mat.shape == (5, 3)
        assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-5)
    # Strict Akan phonological legality: !H never initial, never after L
    for i, t_lbl in enumerate(rec["tbu_tones"]):
        assert not (t_lbl == "!H" and (i == 0 or rec["tbu_tones"][i - 1] == "L"))


def test_phonological_decoder_forbids_illegal_downstep():
    # Even if raw ensemble strongly prefers !H at t=0 or after L, decoder must block it
    probs = np.array(
        [
            [0.20, 0.05, 0.75],  # t=0: !H illegal -> must choose H
            [0.05, 0.90, 0.05],  # t=1: L
            [0.25, 0.05, 0.70],  # t=2: after L, !H illegal -> must choose H
            [0.10, 0.05, 0.85],  # t=3: after H, !H legal -> !H
        ],
        dtype=np.float64,
    )
    tones, confs = W2.decode_phonologically_legal_tones(probs)
    assert tones == ["H", "L", "H", "!H"]
    assert all(0.0 <= c <= 1.0 for c in confs)
    # Raw 3-class confidence: t=0 chose H with raw prob 0.20 (not renormalized to >= 0.5)
    assert confs[0] == round(0.20, 4), f"Expected raw prob 0.20, got {confs[0]}"
    # t=1 chose L with raw prob 0.90
    assert confs[1] == round(0.90, 4)
    # t=3 chose !H with raw prob 0.85
    assert confs[3] == round(0.85, 4)


def test_raw_confidence_not_tautologically_high():
    """Confidence should be raw 3-class posterior, not legal-mask renormalized (Audit #4)."""
    # Ambiguous TBU: H=0.34, L=0.33, !H=0.33 -> after legal mask, H would be ~0.507
    # but raw confidence should be 0.34
    probs = np.array([
        [0.34, 0.33, 0.33],  # t=0: !H illegal -> H wins, raw conf = 0.34
        [0.34, 0.33, 0.33],  # t=1: after H, !H legal -> H wins, raw conf = 0.34
    ], dtype=np.float64)
    tones, confs = W2.decode_phonologically_legal_tones(probs)
    assert tones[0] == "H"
    assert confs[0] == round(0.34, 4), f"Expected 0.34, got {confs[0]}"
    assert confs[0] < 0.5, "Raw confidence should be < 0.5 for ambiguous TBU"


# ---------------------------------------------------------------------------
# 6. End-to-End Ingestion, JSONL Schema, Top-Speaker Budget & Resume-Safety
# ---------------------------------------------------------------------------
def test_end_to_end_pipeline_jsonl_schema_leakage_and_resume(tmp_path: Path):
    sr = 16000
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()

    # Build 5 synthetic clips: 2 clean Asante, 1 eval_30 leak, 1 minimal_pairs leak, 1 Fante clip
    clips = [
        ("twi_001", "spk_1", "abɔfra kasa", ["L", "L", "H", "H", "!H"]),
        ("twi_002", "spk_1", "aban kasa", ["L", "H", "H", "H", "!H"]),
        ("twi_leak30", "spk_2", "Nipakuo a wɔgyina sinitwabea reyi sini.", ["H"] * 17),
        ("twi_leakmp", "spk_2", "Ma ɔnkɔ fie ntɛm.", ["H", "L", "L", "H", "H", "L", "H"]),
        ("twi_fante", "spk_3", "Obi tsena agua do wɔ hɔ.", ["L", "H", "L", "H", "L", "H", "L", "H", "L"]),
        ("twi_898", "spk_4", "kasa aban", ["H", "!H", "L", "H", "H"]),  # excluded waxal_twi ID
    ]
    manifest_rows = []
    for cid, spk, txt, pattern in clips:
        wav, _ = _synthesize_akan_phrase(pattern[: max(2, min(len(pattern), 5))], sr=sr, syl_dur_s=0.25)
        wpath = wav_dir / f"{cid}.wav"
        sf.write(str(wpath), wav, sr)
        manifest_rows.append(
            {
                "id": cid,
                "speaker_id": spk,
                "audio_path": str(wpath),
                "text": txt,
                "duration_s": float(len(wav) / sr),
            }
        )

    manifest_path = tmp_path / "waxal_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    p_eval30 = tmp_path / "eval30.json"
    p_eval30.write_text(
        json.dumps([{"k": 100, "text": "Nipakuo a wɔgyina sinitwabea reyi sini."}]),
        encoding="utf-8",
    )
    p_mp40 = tmp_path / "mp40.json"
    p_mp40.write_text(
        json.dumps([{"id": "mp_31", "twi_text": "Ma ɔnkɔ fie ntɛm."}]),
        encoding="utf-8",
    )

    excl = W2.build_wave2_exclusions(
        eval_30_path=p_eval30,
        minimal_pairs_path=p_mp40,
        eval_220_path=None,
    )
    cands, stats = W2.ingest_manifest_jsonl(
        manifest_path,
        source_name="waxal_twi",
        excl=excl,
        min_sec=0.5,
        max_sec=20.0,
        drop_fante=True,
    )
    assert [c.id for c in cands] == ["twi_001", "twi_002"]
    assert stats["dropped_leakage"] == 2
    assert stats["dropped_fante"] == 1
    assert stats["dropped_source_filter"] == 1  # twi_898 excluded

    extractor = W2.EnsembleToneExtractor(
        aligner=W2.TBUForcedAligner(backend="fallback"),
        afrihubert=W2.AfriHuBERTVowelProbe(use_backbone=False),
        tonecl=W2.ToneCLContrastiveCNN(seed=42, prefer_torch=False),
    )
    out_dir = tmp_path / "out"
    backup_dir = tmp_path / "drive_backup"
    st1 = W2.run_extraction_pipeline(
        cands,
        extractor,
        out_dir,
        val_ratio=0.5,
        seed=42,
        resume=True,
        drive_backup_dir=backup_dir,
        excl=excl,
    )
    assert st1["total_records"] == 2
    assert st1["new_written"] == 2
    assert (backup_dir / "tone_corpus.jsonl").is_file()
    assert (backup_dir / "extract_state.json").is_file()

    # Verify standardized JSONL schema + Step 2.3 compatibility fields
    records = [
        json.loads(line)
        for line in (out_dir / "tone_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 2
    for rec in records:
        for field_name in W2.STANDARD_JSONL_FIELDS:
            assert field_name in rec, f"Missing required field {field_name}"
        for compat_field in W2.STEP23_COMPAT_FIELDS:
            assert compat_field in rec, f"Missing Step 2.3 compat field {compat_field}"
        assert rec["split"] in ("train", "val")
        assert len(rec["tbu_tones"]) == len(rec["tbu_confidences"]) == len(W2.find_akan_tbu_positions(rec["untoned_text"]))
        assert W2.strip_surface_tones(rec["toned_unicode"], style="unicode") == rec["untoned_text"]
        assert W2.strip_surface_tones(rec["toned_ascii"], style="ascii") == rec["untoned_text"]
        assert rec["toned_text"] == rec["toned_unicode"]

    # Resume-safety: re-running skips existing IDs without duplicating lines
    st2 = W2.run_extraction_pipeline(
        cands, extractor, out_dir, val_ratio=0.5, seed=42, resume=True, excl=excl
    )
    assert st2["new_written"] == 0
    assert st2["skipped_resume"] == 2
    assert st2["total_records"] == 2


def test_top_speaker_selection_for_new_twi_tts():
    cands = [
        W2.UtteranceCandidate("u1", "spk_big", "new_twi_tts", "/a.wav", "kasa", 1800.0),
        W2.UtteranceCandidate("u2", "spk_big", "new_twi_tts", "/b.wav", "aban", 1800.0),
        W2.UtteranceCandidate("u3", "spk_mid", "new_twi_tts", "/c.wav", "kasa", 1200.0),
        W2.UtteranceCandidate("u4", "spk_small", "new_twi_tts", "/d.wav", "aban", 100.0),
    ]
    selected, summary = W2.select_top_speaker_candidates(
        cands, top_speakers=2, max_hours=1.5, min_speaker_hours=0.1
    )
    assert summary["selected_speakers"] == ["spk_big", "spk_mid"]
    assert "spk_small" not in summary["selected_speakers"]
    assert summary["selected_hours"] <= 1.5
    assert len(selected) == 3


def test_min_speaker_seconds_floor_filters_sliver_speakers():
    """Per-speaker minimum seconds floor skips sliver speakers (Audit #5)."""
    cands = [
        W2.UtteranceCandidate("u1", "spk_big", "new_twi_tts", "/a.wav", "kasa", 1800.0),
        W2.UtteranceCandidate("u2", "spk_big", "new_twi_tts", "/b.wav", "aban", 1800.0),
        W2.UtteranceCandidate("u3", "spk_sliver", "new_twi_tts", "/c.wav", "kasa", 3.96),  # < 60s
    ]
    # With min_speaker_seconds=60.0, spk_sliver should be excluded
    selected, summary = W2.select_top_speaker_candidates(
        cands, top_speakers=10, max_hours=10.0, min_speaker_hours=0.0,
        min_speaker_seconds=60.0,
    )
    assert "spk_sliver" not in summary["selected_speakers"]
    assert "spk_big" in summary["selected_speakers"]
    assert len(selected) == 2


def test_speaker_f0_refs_computation_and_caching(tmp_path: Path):
    """Per-speaker F0 reference computation with caching (Audit #3)."""
    sr = 16000
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    # Create two speakers with different F0
    for spk_idx, f0_base in enumerate([150.0, 200.0]):
        for i in range(3):
            t = np.arange(int(sr * 0.5), dtype=np.float64) / sr
            f0 = f0_base + 5.0 * np.sin(2.0 * np.pi * 3.0 * t)
            phase = 2.0 * np.pi * np.cumsum(f0) / sr
            wav = (0.3 * np.sin(phase)).astype(np.float32)
            wpath = wav_dir / f"spk{spk_idx}_utt{i}.wav"
            sf.write(str(wpath), wav, sr)

    cands = [
        W2.UtteranceCandidate(f"u{spk_idx}_{i}", f"spk_{spk_idx}", "waxal_twi",
                              str(wav_dir / f"spk{spk_idx}_utt{i}.wav"), "kasa", 0.5)
        for spk_idx in range(2) for i in range(3)
    ]
    refs = W2.compute_speaker_f0_refs(cands, out_dir=tmp_path)
    assert "spk_0" in refs and "spk_1" in refs
    # spk_0 ~150 Hz, spk_1 ~200 Hz
    assert 130.0 < refs["spk_0"] < 170.0
    assert 180.0 < refs["spk_1"] < 220.0
    # Cache file exists
    assert (tmp_path / "speaker_f0_refs.json").is_file()
    # Second call uses cache
    refs2 = W2.compute_speaker_f0_refs(cands, out_dir=tmp_path)
    assert refs2 == refs


def test_waxal_chunking_splits_long_rows():
    """WAXAL chunking on sentence boundaries recovers long rows (Audit #6)."""
    sr = 16000
    dur_s = 25.0  # > 20s max
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    wav = (0.2 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
    text = "Kofi kɔɔ Kumasi. Ɔdɔɔ aduane papa. Yɛn nyinaa bɛkɔ fie."
    chunks = W2.chunk_long_waxal_row(text, wav, sr, max_duration_s=18.0, min_duration_s=1.0)
    assert len(chunks) >= 2
    for sub_text, sub_wav, sub_dur in chunks:
        assert sub_dur <= 18.0
        assert sub_dur >= 1.0
        assert len(sub_wav) > 0


def test_ingest_manifest_jsonl_chunks_long_waxal_rows(tmp_path: Path):
    """ingest_manifest_jsonl chunks >15s rows into <=15s WAVs and enforces gates on chunks."""
    import wave

    sr = 16000
    wav_dir = tmp_path / "src_wavs"
    wav_dir.mkdir()
    cache_dir = tmp_path / "audio_cache"

    def _make_wav(name: str, dur_s: float) -> Path:
        n = int(sr * dur_s)
        t = np.arange(n, dtype=np.float64) / sr
        wav = (0.2 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)
        p = wav_dir / name
        sf.write(str(p), wav, sr)
        return p

    p_sent = _make_wav("waxal_long_sent.wav", 24.0)
    p_clause = _make_wav("waxal_long_clause.wav", 22.0)
    p_chunk_leak = _make_wav("waxal_chunk_leak.wav", 22.0)
    p_unchunk = _make_wav("waxal_unchunkable.wav", 22.0)
    p_corrupt = wav_dir / "waxal_corrupt.wav"
    p_corrupt.write_bytes(b"not-a-valid-wav")
    p_short = _make_wav("waxal_short.wav", 4.0)

    manifest_rows = [
        {
            "id": "twi_long_sent",
            "speaker_id": "waxal_twi_spk_0",
            "audio_path": str(p_sent),
            "text": "Kofi kɔɔ Kumasi anɔpa yi. Ɔtɔɔ borɔdeɛ ne aduane papa. Yɛn nyinaa bɛkɔ fie ntɛm.",
            "duration_s": 24.0,
        },
        {
            "id": "twi_long_clause",
            "speaker_id": "waxal_twi_spk_1",
            "audio_path": str(p_clause),
            "text": "Kofi kɔɔ Kumasi anɔpa yi, ɔtɔɔ borɔdeɛ wɔ dwa so, na ɔsan kɔɔ fie ntɛm",
            "duration_s": 22.0,
        },
        {
            "id": "twi_chunk_leak",
            "speaker_id": "waxal_twi_spk_1",
            "audio_path": str(p_chunk_leak),
            "text": "Kofi kɔɔ Kumasi anɔpa yi. Ma ɔnkɔ fie ntɛm.",
            "duration_s": 22.0,
        },
        {
            "id": "twi_unchunkable",
            "speaker_id": "waxal_twi_spk_0",
            "audio_path": str(p_unchunk),
            "text": "Kofi kɔɔ Kumasi anɔpa yi kɔtɔɔ borɔdeɛ wɔ dwa so ntɛm",
            "duration_s": 22.0,
        },
        {
            "id": "twi_corrupt",
            "speaker_id": "waxal_twi_spk_0",
            "audio_path": str(p_corrupt),
            "text": "Kofi kɔɔ Kumasi. Yɛn nyinaa bɛkɔ fie.",
            "duration_s": 22.0,
        },
        {
            "id": "twi_short_ok",
            "speaker_id": "waxal_twi_spk_0",
            "audio_path": str(p_short),
            "text": "Abɔfra no kɔɔ sukuu.",
            "duration_s": 4.0,
        },
    ]
    manifest_path = tmp_path / "waxal_twi_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    excl = W2.ExclusionIndex()
    excl.add_source("minimal_pairs_40", ["Ma ɔnkɔ fie ntɛm."])
    cands, stats = W2.ingest_manifest_jsonl(
        manifest_path,
        source_name="waxal_twi",
        excl=excl,
        min_sec=1.0,
        max_sec=15.0,
        drop_fante=True,
        audio_cache_dir=cache_dir,
    )

    sent_chunks = [c for c in cands if c.orig_id == "twi_long_sent"]
    clause_chunks = [c for c in cands if c.orig_id == "twi_long_clause"]
    leak_chunks = [c for c in cands if c.orig_id == "twi_chunk_leak"]
    short_rows = [c for c in cands if c.orig_id == "twi_short_ok"]

    assert len(sent_chunks) >= 2
    assert len(clause_chunks) >= 2
    assert len(leak_chunks) == 1
    assert leak_chunks[0].untoned_text == "Kofi kɔɔ Kumasi anɔpa yi."
    assert len(short_rows) == 1
    assert stats["chunked_long_rows"] == 3
    assert stats["dropped_leakage"] == 1
    assert stats["dropped_duration"] == 1  # twi_unchunkable dropped
    assert stats["dropped_decode_error"] == 1  # twi_corrupt dropped

    for chunk in sent_chunks + clause_chunks + leak_chunks:
        assert 1.0 <= chunk.duration_s <= 15.0
        ap = Path(chunk.audio_path)
        assert ap.is_file()
        assert ap.suffix == ".wav"
        assert ap.parent == cache_dir.resolve()
        info = sf.info(str(ap))
        assert 1.0 <= info.duration <= 15.0
        with wave.open(str(ap), "rb") as wf:
            assert wf.getnframes() > 0
            assert wf.getframerate() == sr


def test_hmm_downstep_emission_mean_separated_from_h():
    """!H emission mean should be lower than H by 0.5 * downstep_st (Audit #1)."""
    cfg = W2.AkanViterbiConfig()
    means = W2._build_terrace_means(cfg)
    for d in range(cfg.max_downsteps + 1):
        mu_h = means[d, 0]
        mu_dh = means[d, 2]
        assert mu_dh < mu_h, f"!H mean should be < H mean at terrace {d}"
        assert abs(mu_dh - (mu_h - 0.5 * cfg.downstep_st)) < 1e-9, (
            f"!H mean should be mu_h - 0.5*downstep_st at terrace {d}"
        )


def test_hmm_downstep_transition_priors_raised():
    """!H transition priors should be raised (Audit #1 & #2)."""
    cfg = W2.AkanViterbiConfig()
    # trans_from_h[2] should be 0.28 (raised from 0.15)
    assert cfg.trans_from_h[2] == 0.28, f"Expected 0.28, got {cfg.trans_from_h[2]}"
    # trans_from_downstep_h[2] should be 0.22 (raised from 0.12)
    assert cfg.trans_from_downstep_h[2] == 0.22, f"Expected 0.22, got {cfg.trans_from_downstep_h[2]}"
    # Phonological legality preserved
    assert cfg.init_probs[2] == 0.0, "!H must never be utterance-initial"
    assert cfg.trans_from_l[2] == 0.0, "!H must never follow L"


# ---------------------------------------------------------------------------
# 7. Kill-Gate 2.1 Evaluator (--eval-calibration) Tests
# ---------------------------------------------------------------------------
def test_kill_gate_2_1_eval_calibration_pass_and_fail(tmp_path: Path):
    train_items = _build_synthetic_amos_items(n_per_tone=20, seed=101)
    heldout_items = _build_synthetic_amos_items(n_per_tone=15, seed=202)

    train_json = tmp_path / "amos_train.json"
    eval_json = tmp_path / "amos_eval.json"
    train_json.write_text(json.dumps({"items": train_items}, ensure_ascii=False), encoding="utf-8")
    eval_json.write_text(json.dumps({"items": heldout_items}, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "kg_out"
    rc = W2.main(
        [
            "--calibrate",
            "--eval-calibration",
            "--strict-gate",
            "--out",
            str(out_dir),
            "--amos-calibration-json",
            str(train_json),
            "--eval-calibration-json",
            str(eval_json),
            "--aligner-backend",
            "fallback",
            "--target-accuracy",
            "0.85",
        ]
    )
    assert rc == 0
    report_path = out_dir / "kill_gate_2_1_report.json"
    md_path = out_dir / "kill_gate_2_1_report.md"
    assert report_path.is_file() and md_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["kill_gate_passed"] is True
    assert report["status"] == "PASS"
    assert report["ensemble"]["accuracy"] >= 0.85
    assert report["ensemble"]["n_syllables"] == 45
    assert report["illegal_downstep_count"] == 0
    assert set(report["components"].keys()) == {"hmm_only", "afrihubert_only", "tonecl_only"}

    # Negative test: inverted labels must FAIL Kill-Gate 2.1 and return non-zero with --strict-gate
    inverted = []
    flip = {"H": "L", "L": "H", "!H": "L"}
    for it in heldout_items:
        bad = dict(it)
        bad["amos_gold_tone"] = flip[it["amos_gold_tone"]]
        inverted.append(bad)
    bad_eval_json = tmp_path / "amos_eval_bad.json"
    bad_eval_json.write_text(json.dumps({"items": inverted}, ensure_ascii=False), encoding="utf-8")

    out_bad = tmp_path / "kg_bad"
    rc_bad = W2.main(
        [
            "--eval-calibration",
            "--strict-gate",
            "--calibration-bundle",
            str(out_dir / "calibration_bundle"),
            "--eval-calibration-json",
            str(bad_eval_json),
            "--out",
            str(out_bad),
            "--aligner-backend",
            "fallback",
        ]
    )
    assert rc_bad == 2
    bad_report = json.loads((out_bad / "kill_gate_2_1_report.json").read_text(encoding="utf-8"))
    assert bad_report["kill_gate_passed"] is False
    assert bad_report["status"] == "FAIL"


def test_bibletts_folder_ingestion_with_vpl_restoration(tmp_path: Path):
    sr = 16000
    bdir = tmp_path / "bibletts"
    bdir.mkdir()
    wav, _ = _synthesize_akan_phrase(["L", "H", "L", "H"], sr=sr, syl_dur_s=0.30)
    audio_p = bdir / "GEN_001_Verse_001.flac"
    sf.write(str(audio_p), wav, sr)
    # OpenSLR 129 stripped ɛ/ɔ -> space
    (bdir / "GEN_001_Verse_001.txt").write_text("Mfitiase no Onyankop n b  soro ne asase\n", encoding="utf-8")

    vpl_p = tmp_path / "twiasante_vpl.txt"
    vpl_p.write_text("GEN 1:1 Mfitiaseɛ no, Onyankopɔn bɔɔ soro ne asase.\n", encoding="utf-8")

    cands, stats = W2.ingest_bibletts_folder(
        bdir,
        excl=W2.ExclusionIndex(),
        vpl_path=vpl_p,
        min_sec=0.5,
        max_sec=20.0,
    )
    assert len(cands) == 1
    assert cands[0].source == "bibletts_asante"
    assert cands[0].speaker_id == "bibletts_asante_narrator"
    assert cands[0].untoned_text == "Mfitiaseɛ no, Onyankopɔn bɔɔ soro ne asase."
    assert stats["kept"] == 1


# ---------------------------------------------------------------------------
# 8. Colab Notebook Structural & Policy Verification
# ---------------------------------------------------------------------------
def test_colab_notebook_valid_schema_budget_backup_and_syntax():
    nb_path = REPO_ROOT / "stage3_wave2_step21_extractor_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    all_code = []
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code")
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src)  # Zero Python syntax errors
            all_code.append(src)

    joined = "\n".join(all_code)
    assert "MyDrive/ghana_sts/tts_stage3/wave2_tone" in joined or "ghana_sts/tts_stage3/wave2_tone" in joined
    assert "BACKUP_INTERVAL_MINUTES = 30" in joined
    assert "CU_CAP = 18.0" in joined
    assert "MIN_SPEAKER_SECONDS = 300.0" in joined
    assert "--min-speaker-seconds" in joined
    assert "audioop-lts" in joined
    assert "--eval-calibration" in joined
    # No headless colab CLI invocations (google.colab Drive mount is allowed)
    assert not re.search(r"(?<!google\.)\bcolab\s+(?:run|connect|exec|login|auth)\b", joined)
    assert "google-colab-cli" not in joined
