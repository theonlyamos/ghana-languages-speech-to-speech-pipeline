"""CPU unit and smoke tests for Stage 3 Wave 2 Step 2.3 (100%-Toned Twi TTS & Kill-Gate 2.3)."""
from __future__ import annotations

import ast
import csv
import json
import math
import sys
import tarfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_toned_tts as W2  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: Synthetic Harmonic Waveforms & Mock Tokenizers
# ---------------------------------------------------------------------------
def _synth_harmonic_contour(
    f0_segments: list[tuple[float, float]],
    sr: int = 16000,
    amp: float = 0.25,
) -> np.ndarray:
    """Synthesize a clean multi-harmonic voiced waveform with piecewise-constant F0 segments.

    Args:
        f0_segments: list of `(duration_s, f0_hz)` pairs. `f0_hz <= 0` yields silence.
    """
    pieces: list[np.ndarray] = []
    phase = 0.0
    for dur_s, f0_hz in f0_segments:
        n = max(1, int(round(dur_s * sr)))
        if f0_hz <= 0.0:
            pieces.append(np.zeros(n, dtype=np.float32))
            continue
        inc = 2.0 * math.pi * float(f0_hz) / float(sr)
        ph = phase + inc * np.arange(n, dtype=np.float64)
        phase = float((ph[-1] + inc) % (2.0 * math.pi))
        sig = (
            0.55 * np.sin(ph)
            + 0.28 * np.sin(2.0 * ph)
            + 0.12 * np.sin(3.0 * ph)
            + 0.05 * np.sin(4.0 * ph)
        )
        # Smooth 8 ms fade at segment edges to avoid click artifacts
        fade = min(int(0.008 * sr), n // 4)
        if fade >= 2:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade)))
            sig[:fade] *= ramp
            sig[-fade:] *= ramp[::-1]
        pieces.append((amp * sig).astype(np.float32))
    return np.concatenate(pieces)


def _synth_counterfactual_wav_pair(
    flip_dirs: list[int],
    *,
    mode: str = "follow",
    shift_st: float = 3.5,
    base_hz: float = 160.0,
    carrier_shift_st: float = 0.0,
    sr: int = 16000,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Generate `(orig_wav, cf_wav, target_window_s)` for counterfactual F0-flip testing.

    Layout: 0.40s carrier | K * 0.22s target syllables | 0.40s carrier.
    """
    lead_s = 0.40
    syll_s = 0.22
    trail_s = 0.40
    carrier_cf_hz = base_hz * (2.0 ** (carrier_shift_st / 12.0))

    orig_segs: list[tuple[float, float]] = [(lead_s, base_hz)]
    cf_segs: list[tuple[float, float]] = [(lead_s, carrier_cf_hz)]

    for fdir in flip_dirs:
        # Original syllable: if fdir == +1 (orig L -> cf H), orig is low; else orig is high
        orig_st = -0.5 * shift_st if fdir > 0 else +0.5 * shift_st
        if mode == "follow":
            cf_st = orig_st + fdir * shift_st
        elif mode == "flat":
            cf_st = orig_st
        elif mode == "invert":
            cf_st = orig_st - fdir * shift_st
        else:
            raise ValueError(mode)
        orig_segs.append((syll_s, base_hz * (2.0 ** (orig_st / 12.0))))
        cf_segs.append((syll_s, carrier_cf_hz * (2.0 ** (cf_st / 12.0))))

    orig_segs.append((trail_s, base_hz))
    cf_segs.append((trail_s, carrier_cf_hz))

    target_win = (lead_s, lead_s + len(flip_dirs) * syll_s)
    return _synth_harmonic_contour(orig_segs, sr=sr), _synth_harmonic_contour(cf_segs, sr=sr), target_win


class _ByteLevelMockTokenizer:
    """Mock byte-level BPE tokenizer (like Qwen3 / OmniVoice): lossless UTF-8, zero <unk>."""

    unk_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i - 1 for i in ids if i > 0).decode("utf-8", errors="replace")


class _UnkDroppingMockTokenizer:
    """Mock tokenizer whose vocab lacks toned Twi Unicode chars (drops combining marks/ꜜ to <unk>)."""

    unk_token_id = 0

    def __init__(self) -> None:
        # Supports printable ASCII + untoned Akan ɛ/ɔ, but drops accents and ꜜ to <unk>
        allowed = [chr(c) for c in range(32, 127)] + ["ɛ", "Ɛ", "ɔ", "Ɔ"]
        self._ch2id = {ch: idx + 1 for idx, ch in enumerate(allowed)}
        self._id2ch = {idx: ch for ch, idx in self._ch2id.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._ch2id.get(ch, self.unk_token_id) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._id2ch.get(i, "<unk>") for i in ids)


class _AccentStrippingMockTokenizer:
    """Mock tokenizer with StripAccents normalizer: silently collapses pápá == pàpà!"""

    unk_token_id = 0

    def _strip(self, text: str) -> str:
        t = text.replace(W2.DOWNSTEP_SIGN, "")
        nfd = unicodedata.normalize("NFD", t)
        return unicodedata.normalize("NFC", "".join(c for c in nfd if c not in W2.TONE_COMBINING_MARKS))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        cleaned = self._strip(text)
        return [b + 1 for b in cleaned.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i - 1 for i in ids if i > 0).decode("utf-8", errors="replace")


class _BrokenTokenizer:
    """Mock tokenizer that drops everything including ':' and '!' to <unk>."""

    unk_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0 for _ in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "<unk>" * len(ids)


# ---------------------------------------------------------------------------
# 1. 100%-Consistency Validator & Tone-Stripping G2P Guard Tests
# ---------------------------------------------------------------------------
def test_validate_toned_records_passes_unicode_and_ascii():
    uni_rows = [
        {"id": "u1", "audio_path": "/a/1.wav", "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá."},
        {"id": "u2", "audio_path": "/a/2.wav", "toned_text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."},
        {"id": "u3", "audio_path": "/a/3.wav", "toned_text": "Kòfí dáꜜǹ nó sì bèpɔ́ nó só."},
    ]
    rep_u = W2.validate_toned_records(uni_rows, kind="train_uni")
    assert rep_u["ok"] is True
    assert rep_u["detected_style"] == "unicode"
    assert rep_u["toned_record_fraction"] == 1.0
    assert rep_u["min_tbu_coverage"] >= 0.9

    asc_rows = [
        {"id": r["id"], "audio_path": r["audio_path"], "toned_text": W2.convert_tone_notation(r["toned_text"], "ascii")}
        for r in uni_rows
    ]
    rep_a = W2.validate_toned_records(asc_rows, kind="train_asc", expected_style="ascii")
    assert rep_a["ok"] is True
    assert rep_a["detected_style"] == "ascii"
    assert rep_a["toned_record_fraction"] == 1.0

    # Step 2.1 / 2.2 schema compatibility: toned_unicode + toned_ascii + speaker_id
    step21_rows = [
        {
            "id": "s21_1",
            "speaker_id": "spk_4",
            "audio_path": "/a/s21_1.wav",
            "untoned_text": "Saa aduane yi yɛ papa paa.",
            "toned_unicode": "Sàá àdùàné yí yɛ̀ pápá páá.",
            "toned_ascii": W2.convert_tone_notation("Sàá àdùàné yí yɛ̀ pápá páá.", "ascii"),
            "split": "train",
        }
    ]
    assert W2.validate_toned_records(step21_rows, expected_style="unicode")["detected_style"] == "unicode"
    assert W2.validate_toned_records(step21_rows, expected_style="ascii")["detected_style"] == "ascii"


def test_validate_toned_records_fails_fast_on_any_untoned_row():
    rows = [
        {"id": "u1", "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá."},
        {"id": "u2", "toned_text": "Me papa kɔɔ afuom anɔpa yi."},  # Untoned!
    ]
    with pytest.raises(W2.ToneConsistencyError, match="100%-consistency law FAILED"):
        W2.validate_toned_records(rows, kind="train_manifest")


def test_validate_toned_text_rejects_partial_mixed_and_empty():
    with pytest.raises(W2.ToneConsistencyError, match="empty"):
        W2.validate_toned_text("   ")

    with pytest.raises(W2.ToneConsistencyError, match="untoned"):
        W2.validate_toned_text("Ama tɔ borɔdeɛ wɔ dwa so.")

    # Only 1 vowel marked out of many -> violates 100%-consistency law
    with pytest.raises(W2.ToneConsistencyError, match="partial tone marking"):
        W2.validate_toned_text("Áma tɔ borɔdeɛ wɔ dwa so.")

    # Mixed Unicode diacritic + ASCII tag in the same utterance
    with pytest.raises(W2.ToneConsistencyError, match="mixes Unicode diacritics and ASCII"):
        W2.validate_toned_text("pápá tɔ:H hyɛ:L")


def test_validate_rejects_mixed_notation_across_manifest():
    rows = [
        {"id": "u1", "toned_text": "pápá tɔ\u0301 hyɛ\u0301"},
        {"id": "u2", "toned_text": "pa:Lpa:L tɔ:L hyɛ:L"},
    ]
    with pytest.raises(W2.ToneConsistencyError, match="mixed tone notations"):
        W2.validate_toned_records(rows, kind="mixed_manifest")


def test_forbids_tone_stripping_africa_g2p_and_preprocessors():
    with pytest.raises(W2.ToneConsistencyError, match="use_g2p=True"):
        W2.assert_no_tone_stripping_g2p(use_g2p=True)

    for bad_backend in ("africa-g2p", "africa_g2p", "ghana-g2p", "GhanaG2P"):
        with pytest.raises(W2.ToneConsistencyError, match="strips Akan surface tones"):
            W2.assert_no_tone_stripping_g2p(g2p_backend=bad_backend)

    # Preprocessor that strips tone marks must be caught immediately
    with pytest.raises(W2.ToneConsistencyError, match="text_preprocessor stripped"):
        W2.assert_no_tone_stripping_g2p(text_preprocessor=W2.strip_surface_tones)

    # Identity preprocessor passes cleanly
    W2.assert_no_tone_stripping_g2p(text_preprocessor=lambda s: s)


# ---------------------------------------------------------------------------
# 2. Tokenizer Coverage & Notation Round-Trip Safety Tests
# ---------------------------------------------------------------------------
def test_unicode_ascii_roundtrip_exact_preservation():
    samples = [
        ("papa", ["H", "H"]),
        ("papa", ["L", "H"]),
        ("kɔkɔɔ", ["L", "L", "H"]),
        ("ɔnkɔ", ["L", "L", "H"]),
        ("ɔnkɔ", ["L", "H", "L"]),
        ("hyɛ", ["H"]),
        ("Kofi dan", ["H", "H", "!H", "L"]),
        ("mmofra nnipa", ["L", "H", "L", "L", "H", "L"]),
    ]
    for base, tones in samples:
        uni = W2.apply_surface_tones(base, tones, style="unicode", strict=True)
        asc = W2.apply_surface_tones(base, tones, style="ascii", strict=True)
        assert W2.strip_surface_tones(uni) == base
        assert W2.strip_surface_tones(asc) == base
        assert W2.convert_tone_notation(uni, "ascii") == asc
        assert W2.convert_tone_notation(asc, "unicode") == uni


def test_tokenizer_coverage_good_vs_unk_vs_stripping():
    good_tok = _ByteLevelMockTokenizer()
    res_good = W2.resolve_tone_notation_mode(good_tok, preferred_style="auto")
    assert res_good["selected_style"] == "unicode"
    assert res_good["used_fallback"] is False
    assert res_good["checks"]["unicode"]["unk_dropped"] == []
    assert res_good["checks"]["unicode"]["minimal_pair_collisions"] == []

    # Tokenizer dropping Unicode diacritics / ꜜ to <unk> -> falls back safely to ASCII
    unk_tok = _UnkDroppingMockTokenizer()
    uni_chk = W2.check_tokenizer_tone_coverage(unk_tok, style="unicode")
    assert uni_chk["ok"] is False
    assert len(uni_chk["unk_dropped"]) > 0
    res_unk = W2.resolve_tone_notation_mode(unk_tok, preferred_style="auto")
    assert res_unk["selected_style"] == "ascii"
    assert res_unk["used_fallback"] is True
    assert res_unk["checks"]["ascii"]["ok"] is True

    # Tokenizer with StripAccents normalizer -> minimal pairs collide -> falls back to ASCII
    strip_tok = _AccentStrippingMockTokenizer()
    strip_chk = W2.check_tokenizer_tone_coverage(strip_tok, style="unicode")
    assert strip_chk["ok"] is False
    assert len(strip_chk["minimal_pair_collisions"]) > 0
    res_strip = W2.resolve_tone_notation_mode(strip_tok, preferred_style="auto")
    assert res_strip["selected_style"] == "ascii"
    assert res_strip["used_fallback"] is True

    # Completely broken tokenizer fails both styles
    with pytest.raises(W2.TokenizerToneCoverageError):
        W2.resolve_tone_notation_mode(_BrokenTokenizer(), preferred_style="auto")


# ---------------------------------------------------------------------------
# 3. Counterfactual Tone-Swap Generator + F0-Flip Scorer + Kill-Gate 2.3 Tests
# ---------------------------------------------------------------------------
SAMPLE_MINIMAL_PAIRS = [
    {
        "id": "mp_01",
        "pair_group": "lex_01_papa_good_father",
        "category": "lexical_minimal_pair",
        "twi_text": "Saa aduane yi yɛ papa paa.",
        "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá.",
        "target_word": "papa",
        "expected_tone_pattern": "H.H",
    },
    {
        "id": "mp_03",
        "pair_group": "lex_02_papa_fan_good",
        "category": "lexical_minimal_pair",
        "twi_text": "Fa papa no ma me.",
        "toned_text": "Fà pàpá nó mà mè.",
        "target_word": "papa",
        "expected_tone_pattern": "L.H",
    },
    {
        "id": "mp_09",
        "pair_group": "lex_05_to_buy_fall",
        "category": "lexical_minimal_pair",
        "twi_text": "Ama tɔ borɔdeɛ wɔ dwa so.",
        "toned_text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só.",
        "target_word": "tɔ",
        "expected_tone_pattern": "H",
    },
    {
        "id": "mp_15",
        "pair_group": "lex_08_pam_sew_chase",
        "category": "lexical_minimal_pair",
        "twi_text": "Maame no pam ntadeɛ ma mmofra no.",
        "toned_text": "Màámé nó pàm̀ ǹtàdéɛ̀ mà m̀mòfrá nó.",
        "target_word": "pam",
        "expected_tone_pattern": "L",
    },
    {
        "id": "mp_18",
        "pair_group": "gram_01_da_hab_stat",
        "category": "grammatical_aspect",
        "twi_text": "Ama da ha seesei ara.",
        "toned_text": "Àmá dà há sèèséí árá.",
        "target_word": "da",
        "expected_tone_pattern": "L",
    },
    {
        "id": "mp_31",
        "pair_group": "neg_03_onko_opt_neg",
        "category": "negation_polarity",
        "twi_text": "Ma ɔnkɔ fie ntɛm.",
        "toned_text": "Mà ɔ\u0300ǹkɔ\u0301 fíé ǹtɛ\u0301m̀.",
        "target_word": "ɔnkɔ",
        "expected_tone_pattern": "L.L.H",
    },
    {
        "id": "mp_37",
        "pair_group": "ds_02_associative_dan",
        "category": "downstep_terracing",
        "twi_text": "Kofi dan no si bepɔ no so.",
        "toned_text": "Kófí dáꜜn nó sì bèpɔ́ nó só.",
        "target_word": "Kofi dan",
        "expected_tone_pattern": "H.H.!H",
    },
]


def test_counterfactual_pair_generation_flips_target_only():
    suite = W2.build_counterfactual_suite(SAMPLE_MINIMAL_PAIRS, style="unicode")
    assert len(suite) == len(SAMPLE_MINIMAL_PAIRS)

    by_id = {p["id"]: p for p in suite}

    # mp_01: pápá [H.H] -> pàpà [L.L], carrier unchanged
    p1 = by_id["mp_01"]
    assert p1["original_target_tones"] == ["H", "H"]
    assert p1["counterfactual_target_tones"] == ["L", "L"]
    assert p1["flip_dirs"] == [-1, -1]
    assert "pápá" in p1["original_text"]
    assert "pàpà" in p1["counterfactual_text"]
    assert p1["original_text"].replace("pápá", "pàpà") == p1["counterfactual_text"]

    # mp_03: mixed L.H -> H.L
    p3 = by_id["mp_03"]
    assert p3["original_target_tones"] == ["L", "H"]
    assert p3["counterfactual_target_tones"] == ["H", "L"]
    assert p3["flip_dirs"] == [+1, -1]

    # mp_15: coda nasal `pam` vowel-level L -> H
    p15 = by_id["mp_15"]
    assert p15["original_target_tones"] == ["L"]
    assert p15["counterfactual_target_tones"] == ["H"]
    assert p15["flip_dirs"] == [+1]

    # mp_31: syllabic nasal ɔ̀ǹkɔ́ [L.L.H] -> ɔ́ńkɔ̀ [H.H.L]
    p31 = by_id["mp_31"]
    assert p31["original_target_tones"] == ["L", "L", "H"]
    assert p31["counterfactual_target_tones"] == ["H", "H", "L"]
    assert p31["flip_dirs"] == [+1, +1, -1]

    # mp_37: downstep H.H.!H -> L.L.L
    p37 = by_id["mp_37"]
    assert p37["original_target_tones"] == ["H", "H", "!H"]
    assert p37["counterfactual_target_tones"] == ["L", "L", "L"]
    assert p37["flip_dirs"] == [-1, -1, -1]

    # Untoned minimal pair without diacritized_prompts must fail fast
    with pytest.raises(W2.ToneConsistencyError):
        W2.build_counterfactual_pair(
            {"id": "mp_raw", "twi_text": "Saa aduane yi yɛ papa paa.", "target_word": "papa", "expected_tone_pattern": "H.H"}
        )


def test_counterfactual_f0_scorer_follow_vs_flat_vs_invert():
    suite = W2.build_counterfactual_suite(SAMPLE_MINIMAL_PAIRS, style="unicode")

    # 1. Tone-following TTS (+3.5 st shift in exact commanded direction, including mixed L.H -> H.L!)
    follow_rows = []
    for p in suite:
        w_o, w_c, win = _synth_counterfactual_wav_pair(p["flip_dirs"], mode="follow", shift_st=3.5)
        sc = W2.score_counterfactual_pair(
            w_o,
            w_c,
            16000,
            flip_dirs=p["flip_dirs"],
            orig_target_window_s=win,
            cf_target_window_s=win,
        )
        assert sc["valid"] is True
        assert sc["signed_delta_f0_st"] == pytest.approx(3.5, abs=0.4)
        assert abs(sc["carrier_delta_f0_st"]) < 0.25
        assert sc["flip_direction_correct"] is True
        follow_rows.append({"id": p["id"], "category": p["category"], **sc})

    agg_follow = W2.aggregate_counterfactual_scores(follow_rows)
    assert agg_follow["counterfactual_pass"] is True
    assert agg_follow["flip_accuracy"] == 1.0
    assert agg_follow["mean_signed_delta_f0_st"] == pytest.approx(3.5, abs=0.4)
    assert agg_follow["p_value"] < 0.05

    # 2. Flat (tone-ignoring) TTS -> ~0.0 st -> FAIL
    flat_rows = []
    for p in suite:
        w_o, w_c, win = _synth_counterfactual_wav_pair(p["flip_dirs"], mode="flat", shift_st=3.5)
        sc = W2.score_counterfactual_pair(
            w_o, w_c, 16000, flip_dirs=p["flip_dirs"], orig_target_window_s=win, cf_target_window_s=win
        )
        assert abs(sc["signed_delta_f0_st"]) < 0.35
        flat_rows.append({"id": p["id"], "category": p["category"], **sc})
    agg_flat = W2.aggregate_counterfactual_scores(flat_rows)
    assert agg_flat["counterfactual_pass"] is False

    # 3. Inverted-tone TTS -> ~-3.5 st -> FAIL
    inv_rows = []
    for p in suite:
        w_o, w_c, win = _synth_counterfactual_wav_pair(p["flip_dirs"], mode="invert", shift_st=3.5)
        sc = W2.score_counterfactual_pair(
            w_o, w_c, 16000, flip_dirs=p["flip_dirs"], orig_target_window_s=win, cf_target_window_s=win
        )
        assert sc["signed_delta_f0_st"] == pytest.approx(-3.5, abs=0.4)
        inv_rows.append({"id": p["id"], "category": p["category"], **sc})
    agg_inv = W2.aggregate_counterfactual_scores(inv_rows)
    assert agg_inv["counterfactual_pass"] is False
    assert agg_inv["flip_accuracy"] == 0.0


def test_kill_gate_23_combines_counterfactual_eval_v2_and_tier4_guardrail():
    suite = W2.build_counterfactual_suite(SAMPLE_MINIMAL_PAIRS, style="unicode")
    rows = []
    for p in suite:
        w_o, w_c, win = _synth_counterfactual_wav_pair(p["flip_dirs"], mode="follow", shift_st=3.2)
        sc = W2.score_counterfactual_pair(
            w_o, w_c, 16000, flip_dirs=p["flip_dirs"], orig_target_window_s=win, cf_target_window_s=win
        )
        rows.append({"id": p["id"], "category": p["category"], **sc})
    cf_ok = W2.aggregate_counterfactual_scores(rows)

    good_eval_v2 = {
        "overall": {
            "unit_r": 0.51,
            "tone_bacc_2class": 0.76,
            "hnr_db": 16.2,
            "pitch_glitch_rate": 0.0028,
            "cer_pct": 8.4,
        },
        "tier4_guardrail": {
            "on_means": {"tier4_pass_count": 5},
            "clip_all_pass_rate": 0.40,
        },
    }
    rep_pass = W2.evaluate_kill_gate_23(cf_ok, eval_v2_summary=good_eval_v2)
    assert rep_pass["verdict"] == "PASS"
    assert rep_pass["pass"] is True
    md = W2.format_kill_gate_markdown(rep_pass)
    assert "Kill-Gate 2.3 Report: **PASS**" in md

    # Degraded Tier-4 voice quality (low HNR + high glitch) MUST fail Kill-Gate 2.3
    bad_t4 = {
        "overall": {
            "unit_r": 0.51,
            "tone_bacc_2class": 0.76,
            "hnr_db": 9.1,
            "pitch_glitch_rate": 0.018,
            "cer_pct": 8.4,
        },
        "tier4_guardrail": {"on_means": {"tier4_pass_count": 2}},
    }
    rep_bad_t4 = W2.evaluate_kill_gate_23(cf_ok, eval_v2_summary=bad_t4)
    assert rep_bad_t4["verdict"] == "FAIL"
    assert rep_bad_t4["gates"]["tier4_voice_quality_guardrail"] is False

    # High CER (> 15%) MUST fail Kill-Gate 2.3
    rep_bad_cer = W2.evaluate_kill_gate_23(cf_ok, eval_v2_summary=good_eval_v2, cer_pct=18.2)
    assert rep_bad_cer["verdict"] == "FAIL"
    assert rep_bad_cer["gates"]["cer_guardrail"] is False


# ---------------------------------------------------------------------------
# 4. Manifest Prep, Loudness Matching, Backbone Configs & Py3.13 Patch Tests
# ---------------------------------------------------------------------------
def test_prepare_toned_manifests_omnivoice_and_voxcpm2_loudness(tmp_path: Path):
    # Create 6 tiny synthetic WAVs at -26 dBFS, including held-out twi_968
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    utt_ids = ["twi_001", "twi_002", "twi_003", "twi_004", "twi_005", "twi_968"]
    toned_texts = [
        "Sàá àdùàné yí yɛ̀ pápá páá.",
        "Mè pàpà kɔ̀ɔ̀ àfúóm̀ ànɔ̀pá yí.",
        "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só.",
        "Ǹsúó tɔ\u0300 wɔ\u0300 Kùmàsí àǹwùmmèrɛ́ yí.",
        "Kwàmé bɔ\u0301 twéné wɔ\u0300 àfàhyɛ́ nó àsé.",
        "Àbɔ̀frá nó kùrà kɛ̀ǹtɛ̀ǹ wɔ\u0300 nè ǹsàm̀.",
    ]
    rows = []
    for uid, txt in zip(utt_ids, toned_texts):
        wp = wav_dir / f"{uid}.wav"
        y = _synth_harmonic_contour([(0.4, 180.0)], sr=24000, amp=0.07)
        sf.write(str(wp), y, 24000, subtype="PCM_16")
        rows.append({"id": uid, "orig_id": uid, "audio_path": str(wp), "toned_text": txt, "speaker": "s4"})

    in_jsonl = tmp_path / "step21_toned.jsonl"
    W2.write_jsonl_atomic(in_jsonl, rows)

    # 1. OmniVoice prep (excludes twi_968, preserves language_id="twi-asante", converts to ascii)
    ov_res = W2.prepare_toned_training_manifests(
        train_jsonl=in_jsonl,
        out_dir=tmp_path / "prep_ov",
        backbone="omnivoice",
        target_tone_style="ascii",
        val_fraction=0.2,
    )
    assert ov_res["n_excluded_holdout"] == 1
    assert ov_res["n_train"] + ov_res["n_val"] == 5
    ov_train_rows = W2.load_jsonl(ov_res["train_jsonl"])
    assert all(r["id"] != "twi_968" for r in ov_train_rows)
    assert all(r["language_id"] == "twi-asante" for r in ov_train_rows)
    assert all(W2.extract_surface_tones(r["text"])["detected_style"] == "ascii" for r in ov_train_rows)

    # 2. VoxCPM2 prep with -16.0 dBFS loudness matching
    vx_res = W2.prepare_toned_training_manifests(
        train_jsonl=in_jsonl,
        out_dir=tmp_path / "prep_vx",
        backbone="voxcpm2",
        target_tone_style="unicode",
        normalize_audio_loudness=True,
        target_sr=24000,
        target_rms_dbfs=-16.0,
        val_fraction=0.2,
    )
    vx_train_rows = W2.load_jsonl(vx_res["train_jsonl"])
    assert len(vx_train_rows) >= 3
    for r in vx_train_rows:
        y_norm, sr_norm = sf.read(r["audio"], dtype="float32")
        assert sr_norm == 24000
        dbfs = W2.active_rms_dbfs(y_norm, sr_norm)
        assert dbfs == pytest.approx(-16.0, abs=0.6)


def test_backbone_train_configs_carry_forward_wave1_and_voxcpm2_contracts(tmp_path: Path):
    ov_cfg = W2.build_omnivoice_train_config(
        init_from_checkpoint="/ckpt/checkpoint-45000",
        mode="lora",
        tone_style="unicode",
    )
    assert ov_cfg["mixed_precision"] == "bf16"
    assert ov_cfg["attn_implementation"] == "sdpa"
    assert ov_cfg["use_lora"] is True
    assert ov_cfg["wave2_metadata"]["primary_eval_ref"] == "waxal_s4_twi_968"
    assert ov_cfg["wave2_metadata"]["eval_denoise"] is False
    assert ov_cfg["wave2_metadata"]["use_g2p"] is False

    vx_lora = W2.build_voxcpm2_train_config(
        pretrained_path="/ckpt/VoxCPM2-Ghana",
        train_manifest=tmp_path / "train.jsonl",
        save_path=tmp_path / "run",
        mode="lora",
    )
    assert vx_lora["num_iters"] == vx_lora["max_steps"]
    assert vx_lora["max_grad_norm"] == 1.0
    assert vx_lora["target_rms_dbfs"] == -16.0
    assert vx_lora["normalize"] is False
    assert vx_lora["use_g2p"] is False
    assert vx_lora["lora"]["r"] == 64
    assert vx_lora["lora"]["enable_proj"] is True

    vx_sft = W2.build_voxcpm2_train_config(
        pretrained_path="openbmb/VoxCPM2",
        train_manifest=tmp_path / "train.jsonl",
        save_path=tmp_path / "run_sft",
        mode="full_sft",
    )
    assert "lora" not in vx_sft
    assert vx_sft["target_rms_dbfs"] == -16.0

    with pytest.raises(W2.ToneConsistencyError):
        W2.build_voxcpm2_train_config(
            pretrained_path="/ckpt/VoxCPM2-Ghana",
            train_manifest=tmp_path / "train.jsonl",
            save_path=tmp_path / "run_bad",
            use_g2p=True,
        )


def test_py313_patch_and_rotating_backup_and_end_to_end_smoke(tmp_path: Path):
    # Py3.13 patch idempotency
    sp_dir = tmp_path / "site-packages"
    r1 = W2.install_py313_patch(site_packages_dir=sp_dir)
    assert r1["status"] == "installed"
    assert Path(r1["pth_path"]).is_file()
    assert Path(r1["sitecustomize_path"]).is_file()
    r2 = W2.install_py313_patch(site_packages_dir=sp_dir)
    assert r2["status"] == "already_installed"

    # Rotating Drive backup tar
    run_dir = tmp_path / "run"
    (run_dir / "checkpoint-250").mkdir(parents=True)
    (run_dir / "checkpoint-250" / "weights.bin").write_bytes(b"abc123")
    bdir = tmp_path / "drive_backups"
    t0 = W2.create_rotating_drive_backup(run_dir, bdir, slot_index=0)
    t1 = W2.create_rotating_drive_backup(run_dir, bdir, slot_index=1)
    assert t0.name == "ckpt_backup_a.tar"
    assert t1.name == "ckpt_backup_b.tar"
    with tarfile.open(t0, "r") as tf:
        assert "checkpoint-250/weights.bin" in tf.getnames()

    # End-to-end synthetic counterfactual synth + score + CLI score smoke test
    suite = W2.build_counterfactual_suite(SAMPLE_MINIMAL_PAIRS, style="unicode")
    text_to_wav: dict[str, np.ndarray] = {}
    enriched_pairs: list[dict[str, Any]] = []
    for p in suite:
        w_o, w_c, win = _synth_counterfactual_wav_pair(p["flip_dirs"], mode="follow", shift_st=3.4)
        text_to_wav[p["original_text"]] = w_o
        text_to_wav[p["counterfactual_text"]] = w_c
        enriched_pairs.append({**p, "orig_target_window_s": list(win), "cf_target_window_s": list(win)})

    eval_out = tmp_path / "kill_gate_out"
    synth_meta = W2.run_counterfactual_synth(
        enriched_pairs,
        out_dir=eval_out,
        synth_fn=lambda txt, _s: (text_to_wav[txt], 16000),
    )
    assert synth_meta["n_synthesized"] == len(enriched_pairs)

    ev2_path = tmp_path / "eval_v2_summary.json"
    W2.write_json_atomic(
        ev2_path,
        {
            "overall": {"unit_r": 0.52, "tone_bacc_2class": 0.77, "hnr_db": 16.0, "pitch_glitch_rate": 0.002},
            "tier4_guardrail": {"on_means": {"tier4_pass_count": 5}},
        },
    )

    rc = W2.main(
        [
            "eval-kill-gate",
            "--backbone",
            "omnivoice",
            "--phase",
            "score",
            "--out-dir",
            str(eval_out),
            "--eval-v2-summary",
            str(ev2_path),
            "--cer-pct",
            "8.2",
        ]
    )
    assert rc == 0
    assert (eval_out / "kill_gate_23_report.json").is_file()
    assert (eval_out / "kill_gate_23_report.md").is_file()
    assert (eval_out / "counterfactual_per_pair.csv").is_file()
    rep = json.loads((eval_out / "kill_gate_23_report.json").read_text(encoding="utf-8"))
    assert rep["verdict"] == "PASS"


def test_colab_notebook_structure_and_python_syntax():
    nb_path = REPO_ROOT / "stage3_wave2_step23_toned_tts_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])

    # Key Wave 2 Step 2.3 Capped Oracle-Tone Probe notebook invariants
    assert "ghana_sts/tts_stage3/wave2_tone/tts" in full_src
    assert "install-py313-patch" in full_src
    assert "check-tokenizer" in full_src
    assert "eval-kill-gate" in full_src
    assert "extract-oracle-tones" in full_src
    assert "synth-eval30" in full_src
    assert "summarize-probe" in full_src
    assert "CU_CAP = 15.0" in full_src
    assert "BACKUP_INTERVAL_MINUTES = 30.0" in full_src
    assert "VOXCPM2_LORA_R = 64" in full_src
    assert "VOXCPM2_TARGET_DBFS = -16.0" in full_src

    # Every code cell must be syntactically valid Python
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"cell_{idx}")


def test_fractional_window_and_autocorr_f0_fallback_and_carrier_localization():
    # Verify pure-NumPy autocorr fallback tracks a +3.5 st pitch flip cleanly
    w_o, w_c, win = _synth_counterfactual_wav_pair([+1, -1], mode="follow", shift_st=3.5, base_hz=175.0)
    t_o, f_o = W2._extract_f0_hz_autocorr(w_o, 16000)
    t_c, f_c = W2._extract_f0_hz_autocorr(w_c, 16000)
    assert np.isfinite(f_o).mean() > 0.7
    assert np.isfinite(f_c).mean() > 0.7

    # Proportional target_frac_window without explicit timestamps (0.40..0.84 out of 1.24s)
    total_s = len(w_o) / 16000.0
    frac_win = (win[0] / total_s, win[1] / total_s)
    sc_frac = W2.score_counterfactual_pair(
        w_o,
        w_c,
        16000,
        flip_dirs=[+1, -1],
        target_frac_window=frac_win,
    )
    assert sc_frac["valid"] is True
    assert sc_frac["signed_delta_f0_st"] == pytest.approx(3.5, abs=0.5)
    assert sc_frac["flip_direction_correct"] is True

    # Large global carrier pitch shift (> 1.5 st) must fail carrier localization check
    w_o2, w_c2, win2 = _synth_counterfactual_wav_pair(
        [-1, -1], mode="follow", shift_st=3.0, carrier_shift_st=3.5
    )
    sc_drift = W2.score_counterfactual_pair(
        w_o2, w_c2, 16000, flip_dirs=[-1, -1], orig_target_window_s=win2, cf_target_window_s=win2
    )
    assert abs(sc_drift["carrier_delta_f0_st"]) > 2.5
    agg_drift = W2.aggregate_counterfactual_scores([{"id": "d1", "category": "lex", **sc_drift}])
    assert agg_drift["checks"]["pass_carrier_localization"] is False
    assert agg_drift["counterfactual_pass"] is False


def test_cli_subcommands_validate_prepare_config_and_counterfactual(tmp_path: Path):
    # Prepare 2 toned WAVs + JSONL
    rows = []
    for uid, txt in (
        ("u1", "Sàá àdùàné yí yɛ̀ pápá páá."),
        ("u2", "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."),
    ):
        wp = tmp_path / f"{uid}.wav"
        sf.write(str(wp), _synth_harmonic_contour([(0.3, 170.0)], sr=24000), 24000, subtype="PCM_16")
        rows.append({"id": uid, "audio_path": str(wp), "toned_text": txt})
    train_jsonl = tmp_path / "train.jsonl"
    W2.write_jsonl_atomic(train_jsonl, rows)

    val_out = tmp_path / "val_report.json"
    assert W2.main(["validate-data", "--train-jsonl", str(train_jsonl), "--out-json", str(val_out)]) == 0
    assert json.loads(val_out.read_text(encoding="utf-8"))["train"]["ok"] is True

    prep_dir = tmp_path / "prep"
    assert (
        W2.main(
            [
                "prepare-data",
                "--backbone",
                "voxcpm2",
                "--train-jsonl",
                str(train_jsonl),
                "--out-dir",
                str(prep_dir),
                "--tone-style",
                "unicode",
            ]
        )
        == 0
    )
    assert (prep_dir / "voxcpm2_train_toned.jsonl").is_file()

    ov_cfg_out = tmp_path / "ov_train_config.json"
    assert (
        W2.main(
            [
                "build-train-config",
                "--backbone",
                "omnivoice",
                "--mode",
                "full_sft",
                "--init-model",
                "/ckpt/checkpoint-45000",
                "--out",
                str(ov_cfg_out),
            ]
        )
        == 0
    )
    assert json.loads(ov_cfg_out.read_text(encoding="utf-8"))["mixed_precision"] == "bf16"

    vx_cfg_out = tmp_path / "vx_train_config.yaml"
    assert (
        W2.main(
            [
                "build-train-config",
                "--backbone",
                "voxcpm2",
                "--mode",
                "lora",
                "--init-model",
                "ghananlpcommunity/VoxCPM2-Ghana",
                "--train-manifest",
                str(prep_dir / "voxcpm2_train_toned.jsonl"),
                "--save-path",
                str(tmp_path / "vx_run"),
                "--out",
                str(vx_cfg_out),
            ]
        )
        == 0
    )
    assert "enable_proj: true" in vx_cfg_out.read_text(encoding="utf-8")

    # build-counterfactual-prompts CLI using separate minimal_pairs + diacritized_prompts files
    raw_mp_path = tmp_path / "mp_raw.json"
    diac_path = tmp_path / "diac.json"
    W2.write_json_atomic(
        raw_mp_path,
        [{k: v for k, v in item.items() if k != "toned_text"} for item in SAMPLE_MINIMAL_PAIRS],
    )
    W2.write_json_atomic(
        diac_path,
        [{"id": item["id"], "toned_text": item["toned_text"]} for item in SAMPLE_MINIMAL_PAIRS],
    )
    cf_out = tmp_path / "cf_pairs.json"
    assert (
        W2.main(
            [
                "build-counterfactual-prompts",
                "--minimal-pairs",
                str(raw_mp_path),
                "--diacritized-prompts",
                str(diac_path),
                "--tone-style",
                "ascii",
                "--out",
                str(cf_out),
            ]
        )
        == 0
    )
    cf_doc = json.loads(cf_out.read_text(encoding="utf-8"))
    assert cf_doc["n_pairs"] == len(SAMPLE_MINIMAL_PAIRS)
    assert cf_doc["tone_style"] == "ascii"
    assert all(":H" in p["original_text"] or ":L" in p["original_text"] for p in cf_doc["pairs"])

    # Verify CLI --help formatting works cleanly on top-level parser and every subcommand
    ap = W2.build_parser()
    assert "eval-kill-gate" in ap.format_help()
    for action in ap._actions:
        if getattr(action, "choices", None) and isinstance(action.choices, dict):
            for sub_p in action.choices.values():
                assert len(sub_p.format_help()) > 0


# ---------------------------------------------------------------------------
# 5. Step 2.3 Capped Oracle-Tone Probe Unit Tests
# ---------------------------------------------------------------------------
def test_omnivoice_config_sanitize_sidecar_and_train_accelerate_args(tmp_path: Path, monkeypatch):
    # (a.1) sanitize_omnivoice_train_config strips wave2_metadata without mutating input
    raw_cfg = W2.build_omnivoice_train_config(
        init_from_checkpoint="/ckpt/checkpoint-45000",
        mode="full_sft",
        tone_style="unicode",
        steps=250,
        keep_last_n=3,
    )
    assert "wave2_metadata" in raw_cfg
    assert raw_cfg["keep_last_n_checkpoints"] == 3
    assert "keep_last_n" not in raw_cfg

    sanitized = W2.sanitize_omnivoice_train_config(raw_cfg)
    assert "wave2_metadata" not in sanitized
    assert "wave2_metadata" in raw_cfg  # original not mutated
    assert sanitized["keep_last_n_checkpoints"] == 3
    assert "keep_last_n" not in sanitized

    # (a.2) _cmd_build_train_config writes clean config + .wave2_meta.json sidecar
    out_cfg = tmp_path / "ov_train.json"
    rc = W2.main(
        [
            "build-train-config",
            "--backbone",
            "omnivoice",
            "--mode",
            "full_sft",
            "--init-model",
            "/ckpt/checkpoint-45000",
            "--steps",
            "200",
            "--keep-last-n",
            "2",
            "--out",
            str(out_cfg),
        ]
    )
    assert rc == 0
    written = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert "wave2_metadata" not in written
    assert written["keep_last_n_checkpoints"] == 2
    assert "keep_last_n" not in written

    sidecar = out_cfg.with_name(f"{out_cfg.name}.wave2_meta.json")
    assert sidecar.is_file()
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["backbone"] == "omnivoice"
    assert meta["mode"] == "full_sft"
    assert meta["require_100pct_toned"] is True

    # (a.3) _cmd_train sanitizes legacy config with wave2_metadata & passes accelerate args
    dirty_cfg_path = tmp_path / "dirty_train_config.json"
    W2.write_json_atomic(dirty_cfg_path, raw_cfg)
    data_cfg_path = tmp_path / "data_config.json"
    W2.write_json_atomic(data_cfg_path, {"train": []})
    train_out = tmp_path / "train_out"

    captured: dict[str, Any] = {}

    def _fake_run_supervised(**kwargs):
        captured.update(kwargs)
        return {"returncode": 0, "stop_reason": "completed"}

    monkeypatch.setattr(W2, "run_supervised_training", _fake_run_supervised)
    rc_tr = W2.main(
        [
            "train",
            "--backbone",
            "omnivoice",
            "--mode",
            "full_sft",
            "--train-config",
            str(dirty_cfg_path),
            "--data-config",
            str(data_cfg_path),
            "--output-dir",
            str(train_out),
        ]
    )
    assert rc_tr == 0
    cmd = list(captured["train_cmd"])
    assert "--gpu_ids" in cmd
    assert cmd[cmd.index("--gpu_ids") + 1] == "0"
    assert "--mixed_precision" not in cmd
    assert all(not arg.startswith("--mixed_precision") for arg in cmd)
    tc_idx = cmd.index("--train_config")
    effective_cfg_path = Path(cmd[tc_idx + 1])
    assert effective_cfg_path.name == "train_config_sanitized.json"
    assert effective_cfg_path.is_file()
    eff_cfg = json.loads(effective_cfg_path.read_text(encoding="utf-8"))
    assert "wave2_metadata" not in eff_cfg
    assert eff_cfg["keep_last_n_checkpoints"] == 3


def test_prepare_toned_manifests_sources_rehydrate_and_require_existing_audio(tmp_path: Path):
    # Create real rehydrated WAVs on disk
    rehyd_dir = tmp_path / "waxal_rehydrated"
    rehyd_dir.mkdir()
    real_wavs: dict[str, Path] = {}
    for uid in ("wx_1", "wx_2", "wx_3", "wx_4"):
        wp = rehyd_dir / f"{uid}.wav"
        sf.write(str(wp), _synth_harmonic_contour([(0.3, 175.0)], sr=24000), 24000, subtype="PCM_16")
        real_wavs[uid] = wp

    # Step 2.1 manifest rows:
    # - wx_1, wx_2: stale non-existent /content/... paths
    # - wx_3: NO audio key at all (rehydrated by id)
    # - wx_4: NO audio key and mismatched id (rehydrated by untoned_text)
    # - bible_1: different source (filtered out by sources_filter)
    step21_rows = [
        {
            "id": "wx_1",
            "source": "waxal_twi",
            "audio_path": "/content/stale_dir/wx_1.wav",
            "untoned_text": "Saa aduane yi yɛ papa paa.",
            "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá.",
        },
        {
            "id": "wx_2",
            "source": "waxal_twi",
            "audio_path": "/content/stale_dir/wx_2.wav",
            "untoned_text": "Ama tɔ borɔdeɛ wɔ dwa so.",
            "toned_text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só.",
        },
        {
            "id": "wx_3",
            "source": "waxal_twi",
            "untoned_text": "Me papa kɔɔ afuom anɔpa yi.",
            "toned_text": "Mè pàpà kɔ̀ɔ̀ àfúóm̀ ànɔ̀pá yí.",
        },
        {
            "id": "wx_4_renamed",
            "source": "waxal_twi",
            "untoned_text": "Nsuo tɔ wɔ Kumasi anwummerɛ yi.",
            "toned_text": "Ǹsúó tɔ\u0300 wɔ\u0300 Kùmàsí àǹwùmmèrɛ́ yí.",
        },
        {
            "id": "bible_1",
            "source": "bibletts",
            "audio_path": "/content/stale_dir/bible_1.wav",
            "untoned_text": "Kwame bɔ twene wɔ afahyɛ no ase.",
            "toned_text": "Kwàmé bɔ\u0301 twéné wɔ\u0300 àfàhyɛ́ nó àsé.",
        },
    ]
    in_jsonl = tmp_path / "step21.jsonl"
    W2.write_jsonl_atomic(in_jsonl, step21_rows)

    rehydrate_calls: list[Path] = []

    def _mock_rehydrate(rd):
        rehydrate_calls.append(Path(rd))
        cands = [
            {"id": "wx_1", "audio_path": str(real_wavs["wx_1"]), "untoned_text": "Saa aduane yi yɛ papa paa."},
            {"id": "wx_2", "audio_path": str(real_wavs["wx_2"]), "untoned_text": "Ama tɔ borɔdeɛ wɔ dwa so."},
            {"id": "wx_3", "audio_path": str(real_wavs["wx_3"]), "untoned_text": "Me papa kɔɔ afuom anɔpa yi."},
            {"id": "wx_4", "audio_path": str(real_wavs["wx_4"]), "untoned_text": "Nsuo tɔ wɔ Kumasi anwummerɛ yi."},
        ]
        return cands, {"n": len(cands)}

    res = W2.prepare_toned_training_manifests(
        train_jsonl=in_jsonl,
        out_dir=tmp_path / "prep_rehyd",
        backbone="omnivoice",
        sources_filter=["waxal_twi"],
        rehydrate_waxal_dir=rehyd_dir,
        require_existing_audio=True,
        waxal_rehydrate_fn=_mock_rehydrate,
        val_fraction=0.25,
    )
    assert len(rehydrate_calls) == 1
    assert res["n_rehydrated"] == 4
    assert res["n_train"] + res["n_val"] == 4
    assert res["sources_filter"] == ["waxal_twi"]
    exported = W2.load_jsonl(res["train_jsonl"]) + W2.load_jsonl(res["val_jsonl"])
    assert {r["id"] for r in exported} == {"wx_1", "wx_2", "wx_3", "wx_4_renamed"}
    assert all(Path(r["audio_path"]).is_file() for r in exported)

    # require_existing_audio=True must raise FileNotFoundError listing up to 5 missing files
    missing_rows = [
        {
            "id": f"m_{i}",
            "source": "waxal_twi",
            "audio_path": f"/nonexistent/missing_{i}.wav",
            "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá.",
        }
        for i in range(7)
    ]
    missing_jsonl = tmp_path / "missing.jsonl"
    W2.write_jsonl_atomic(missing_jsonl, missing_rows)
    with pytest.raises(FileNotFoundError) as exc_info:
        W2.prepare_toned_training_manifests(
            train_jsonl=missing_jsonl,
            out_dir=tmp_path / "prep_missing",
            backbone="omnivoice",
            require_existing_audio=True,
        )
    msg = str(exc_info.value)
    assert "7 audio files missing" in msg
    assert msg.count("/nonexistent/missing_") == 5


def test_extract_oracle_tones_for_eval_audio_only_parquet_and_ref_wav(tmp_path: Path, monkeypatch):
    import io
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    import wave2_tone_extractor as WTE

    def _wav_bytes(f0: float) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, _synth_harmonic_contour([(0.35, f0)], sr=16000), 16000, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    # Build a real pyarrow parquet with ONLY ["id", "audio"] columns (no "text" or "row" column!)
    table = pa.table(
        {
            "id": pa.array(["utt_a", "utt_b", "utt_c"]),
            "audio": pa.array(
                [
                    {"bytes": _wav_bytes(170.0), "path": "utt_a.wav"},
                    {"bytes": _wav_bytes(190.0), "path": "utt_b.wav"},
                    {"bytes": _wav_bytes(155.0), "path": "utt_c.wav"},
                ]
            ),
        }
    )
    pq_path = tmp_path / "real_eval.parquet"
    pq.write_table(table, pq_path, row_group_size=2)

    # Sentences match one by id, one by 0-based global row index (with non-matching id)
    sents = [
        {"k": 41, "row": 0, "id": "utt_a", "text": "Saa aduane yi yɛ papa paa."},
        {"k": 86, "row": 2, "id": "nonmatching_id_use_row", "text": "Ama tɔ borɔdeɛ wɔ dwa so."},
    ]
    sents_path = tmp_path / "sentences.json"
    W2.write_json_atomic(sents_path, sents)

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), _synth_harmonic_contour([(0.4, 180.0)], sr=16000), 16000, subtype="PCM_16")
    out_json = tmp_path / "oracle_eval30.json"
    out_ref_txt = tmp_path / "ref_toned.txt"

    wik_json = tmp_path / "wiktionary.json"
    W2.write_json_atomic(wik_json, {"entries": [{"orthography": "papa", "dialect": "Asante", "tone_sequence": ["H", "H"]}]})
    cal_bundle = tmp_path / "calibration_bundle.json"
    W2.write_json_atomic(cal_bundle, {"dummy": True})

    # Spy on WTE.WiktionaryToneLexicon.from_json, TBUForcedAligner, and EnsembleToneExtractor.load_calibration
    load_calls: dict[str, Any] = {}

    class _MockExtractor:
        def __init__(self, aligner, wiktionary):
            self.aligner = aligner
            self.wiktionary = wiktionary
            self.afrihubert = types.SimpleNamespace(device="cpu", requested_device="cpu", model_id="old")
            self.calls: list[dict[str, Any]] = []

        def extract_utterance(self, **kwargs):
            self.calls.append(kwargs)
            base = kwargs["untoned_text"]
            tbus = W2.find_akan_tbu_positions(base)
            tones = ["H" if i % 2 == 0 else "L" for i in range(len(tbus))]
            uni = W2.apply_surface_tones(base, tones, style="unicode", strict=True)
            asc = W2.apply_surface_tones(base, tones, style="ascii", strict=True)
            style = kwargs.get("tone_style", "unicode")
            return {
                "untoned_text": base,
                "toned_unicode": uni,
                "toned_ascii": asc,
                "toned_text": uni if style == "unicode" else asc,
                "mean_confidence": 0.91,
            }

    orig_from_json = WTE.WiktionaryToneLexicon.from_json

    def _spy_from_json(path):
        load_calls["wiktionary_from_json_path"] = str(path)
        return orig_from_json(path)

    def _fake_load_calibration(bundle, *, aligner=None, wiktionary=None, use_afrihubert_backbone=False):
        ext = _MockExtractor(aligner=aligner, wiktionary=wiktionary)
        load_calls["bundle"] = str(bundle)
        load_calls["aligner"] = aligner
        load_calls["wiktionary"] = wiktionary
        load_calls["use_afrihubert_backbone"] = use_afrihubert_backbone
        load_calls["extractor"] = ext
        return ext

    monkeypatch.setattr(WTE.WiktionaryToneLexicon, "from_json", staticmethod(_spy_from_json))
    monkeypatch.setattr(WTE.EnsembleToneExtractor, "load_calibration", classmethod(lambda cls, *a, **kw: _fake_load_calibration(*a, **kw)))

    res = W2.extract_oracle_tones_for_eval(
        calibration_bundle=cal_bundle,
        sentences=sents_path,
        real_parquet=pq_path,
        out_json=out_json,
        tone_style="unicode",
        ref_wav=ref_wav,
        ref_text="Kofi dan no si bepɔ no so.",
        out_ref_txt=out_ref_txt,
        aligner_backend="intensity",
        aligner_model="custom/aligner",
        afrihubert_model="custom/afrihubert",
        use_afrihubert_backbone=True,
        wiktionary_json=wik_json,
        device="cpu",
    )

    assert res["n_sentences"] == 2
    assert out_json.is_file()
    assert out_ref_txt.is_file()
    assert W2.validate_toned_text(out_ref_txt.read_text(encoding="utf-8"), expected_style="unicode")["tbu_coverage"] == 1.0

    # Verify aligner, wiktionary, and afrihubert wiring
    assert load_calls["wiktionary_from_json_path"] == str(wik_json)
    assert isinstance(load_calls["wiktionary"], WTE.WiktionaryToneLexicon)
    assert "papa" in load_calls["wiktionary"].word_tones
    assert isinstance(load_calls["aligner"], WTE.TBUForcedAligner)
    assert load_calls["aligner"].requested_backend == "fallback"
    assert load_calls["aligner"].model_id == "custom/aligner"
    assert load_calls["aligner"].requested_device == "cpu"
    assert load_calls["use_afrihubert_backbone"] is True
    assert load_calls["extractor"].afrihubert.device == "cpu"
    assert load_calls["extractor"].afrihubert.model_id == "custom/afrihubert"
    assert len(load_calls["extractor"].calls) == 3  # 2 eval sentences + 1 ref wav

    # Verify audio=None raises ValueError
    null_table = pa.table({"id": pa.array(["utt_null"]), "audio": pa.array([None], type=pa.binary())})
    null_pq = tmp_path / "null_audio.parquet"
    pq.write_table(null_table, null_pq)
    null_sents = tmp_path / "null_sents.json"
    W2.write_json_atomic(null_sents, [{"k": 1, "row": 0, "id": "utt_null", "text": "Saa aduane yi yɛ papa paa."}])
    with pytest.raises(ValueError, match="Real audio is None"):
        W2.extract_oracle_tones_for_eval(
            calibration_bundle=cal_bundle,
            sentences=null_sents,
            real_parquet=null_pq,
            out_json=tmp_path / "null_out.json",
            extractor_override=load_calls["extractor"],
        )


def test_run_eval30_synth_cache_tone_conversion_and_zero_shot(tmp_path: Path, monkeypatch):
    prompts = {
        "records": [
            {"k": 41, "id": "s41", "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá."},
            {"k": 100, "id": "s100", "toned_text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."},
        ]
    }
    prompts_path = tmp_path / "prompts.json"
    W2.write_json_atomic(prompts_path, prompts)
    ref_txt = tmp_path / "ref.txt"
    ref_txt.write_text("Mè pàpà kɔ̀ɔ̀ àfúóm̀ ànɔ̀pá yí.", encoding="utf-8")

    synth_calls: list[tuple[str, int]] = []
    factory_kwargs: dict[str, Any] = {}
    cleaned = {"count": 0}

    def _fake_factory(**kwargs):
        factory_kwargs.update(kwargs)

        def _synth(text: str, s: int):
            synth_calls.append((text, s))
            return _synth_harmonic_contour([(0.25, 180.0)], sr=24000), 24000

        def _cleanup():
            cleaned["count"] += 1

        return _synth, _cleanup

    monkeypatch.setattr(W2, "_create_backbone_synthesizer", _fake_factory)

    out_dir = tmp_path / "eval30_out"
    res1 = W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt/checkpoint-45000",
        prompts_json=prompts_path,
        out_dir=out_dir,
        ref_txt=ref_txt,
        tone_style="ascii",
        seed=100,
    )
    assert factory_kwargs["mode"] == "zero_shot"
    assert W2.extract_surface_tones(factory_kwargs["ref_text"])["detected_style"] == "ascii"
    assert res1["n_synthesized"] == 2
    assert res1["n_cached"] == 0
    assert cleaned["count"] == 1
    assert (out_dir / "wavs" / "041.wav").is_file()
    assert (out_dir / "wavs" / "100.wav").is_file()
    assert (out_dir / "synth_eval30_manifest.json").is_file()
    assert [s for _, s in synth_calls] == [100, 101]
    assert all(W2.extract_surface_tones(txt)["detected_style"] == "ascii" for txt, _ in synth_calls)

    # Second run without --force hits cache cleanly
    res2 = W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt/checkpoint-45000",
        prompts_json=prompts_path,
        out_dir=out_dir,
        tone_style="ascii",
        seed=100,
        force=False,
    )
    assert res2["n_synthesized"] == 0
    assert res2["n_cached"] == 2
    assert len(synth_calls) == 2

    # Third run with force=True re-synthesizes
    res3 = W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt/checkpoint-45000",
        prompts_json=prompts_path,
        out_dir=out_dir,
        tone_style="ascii",
        seed=100,
        force=True,
    )
    assert res3["n_synthesized"] == 2
    assert res3["n_cached"] == 0
    assert len(synth_calls) == 4


def test_summarize_oracle_probe_verdicts_zero_preservation_griot_cer_and_ear_copy(tmp_path: Path):
    # Real stage3_eval_v2 + stage3_eval_gate JSON shapes (CER lives in stage3_eval_gate.asr_griot.cer_pct!)
    ev2_pass = {
        "schema_version": "stage3_eval_v2.1",
        "overall": {
            "tone_bacc_2class_mean": 0.742,
            "unit_r_mean": 0.481,
            "frame_r_mean": 0.565,
            "locked_tone_bacc_mean": 0.701,
        },
    }
    gate_pass = {
        "candidate": {"tone_bacc_mean": 0.701},
        "gate": {"passed": True, "verdict": "PASS"},
        "asr_griot": {"cer_pct": 9.4, "wer_pct": 21.0},
    }
    byt5_ev2 = {
        "overall": {
            "tone_bacc_2class_mean": 0.695,
            "unit_r_mean": 0.415,
            "frame_r_mean": 0.520,
            "locked_tone_bacc_mean": 0.660,
        }
    }
    byt5_gate = {
        "candidate": {"tone_bacc_mean": 0.660},
        "gate": {"passed": False, "verdict": "FAIL"},
        "asr_griot": {"cer_pct": 10.2},
    }
    cf_fail = {
        "counterfactual": {
            "mean_signed_delta_f0_st": 0.10,
            "flip_accuracy": 0.50,
            "p_value": 0.50,
            "counterfactual_pass": False,
        }
    }
    cf_partial = {
        "counterfactual": {
            "mean_signed_delta_f0_st": 0.95,
            "flip_accuracy": 0.65,
            "p_value": 0.08,
            "counterfactual_pass": False,
        }
    }
    cf_pass = {
        "counterfactual": {
            "mean_signed_delta_f0_st": 2.1,
            "flip_accuracy": 0.85,
            "p_value": 0.002,
            "counterfactual_pass": True,
        }
    }

    p_ev2 = tmp_path / "ora_ev2.json"
    p_gate = tmp_path / "ora_gate.json"
    p_b_ev2 = tmp_path / "byt5_ev2.json"
    p_b_gate = tmp_path / "byt5_gate.json"
    p_cf_fail = tmp_path / "cf_fail.json"
    p_cf_partial = tmp_path / "cf_partial.json"
    p_cf_pass = tmp_path / "cf_pass.json"
    for p, obj in (
        (p_ev2, ev2_pass),
        (p_gate, gate_pass),
        (p_b_ev2, byt5_ev2),
        (p_b_gate, byt5_gate),
        (p_cf_fail, cf_fail),
        (p_cf_partial, cf_partial),
        (p_cf_pass, cf_pass),
    ):
        W2.write_json_atomic(p, obj)

    # Set up ear-test WAV dirs: flat layout for CF wavs, nested <dir>/wavs/ layout for oracle wavs
    cf_wav_dir = tmp_path / "cf_wavs"
    cf_wav_dir.mkdir()
    wav_sig = _synth_harmonic_contour([(0.2, 175.0)], sr=24000)
    sf.write(str(cf_wav_dir / "mp_01_orig.wav"), wav_sig, 24000, subtype="PCM_16")
    sf.write(str(cf_wav_dir / "mp_01_cf.wav"), wav_sig, 24000, subtype="PCM_16")

    ora_wav_root = tmp_path / "ora_eval30"
    (ora_wav_root / "wavs").mkdir(parents=True)
    sf.write(str(ora_wav_root / "wavs" / "100.wav"), wav_sig, 24000, subtype="PCM_16")
    sf.write(str(ora_wav_root / "wavs" / "189.wav"), wav_sig, 24000, subtype="PCM_16")
    ear_out = tmp_path / "ear_bundle"

    # Verdict 1: OBEYS_TONES_GO_FIX_DIACRITIZER via oracle_eval_v2 + Griot CER from legacy gate
    s1 = W2.summarize_oracle_probe(
        out_dir=tmp_path / "sum1",
        sft_cf_report=p_cf_fail,
        oracle_eval_v2=p_ev2,
        oracle_legacy_gate=p_gate,
        byt5_eval_v2=p_b_ev2,
        byt5_legacy_gate=p_b_gate,
        sft_cf_wav_dir=cf_wav_dir,
        oracle_wav_dir=ora_wav_root,
        ear_test_out_dir=ear_out,
    )
    assert s1["oracle_ev2_pass"] is True
    assert s1["sft_cf_pass"] is False
    assert s1["verdict"] == "OBEYS_TONES_GO_FIX_DIACRITIZER"
    assert s1["oracle_eval_v2"]["cer_pct"] == 9.4
    assert s1["oracle_eval_v2"]["frame_r"] == 0.565
    assert s1["oracle_eval_v2"]["locked_tone_bacc"] == 0.701
    assert s1["byt5_eval_v2"]["cer_pct"] == 10.2
    assert s1["oracle_legacy_gate"]["cer_pct"] == 9.4
    md1 = (tmp_path / "sum1" / "oracle_probe_summary.md").read_text(encoding="utf-8")
    assert "9.4" in md1
    assert "10.2" in md1

    # Ear-test copy found both flat CF wavs and nested <dir>/wavs/ oracle wavs
    assert (ear_out / "mp_01_orig.wav").is_file()
    assert (ear_out / "mp_01_cf.wav").is_file()
    assert (ear_out / "oracle_100.wav").is_file()
    assert (ear_out / "oracle_189.wav").is_file()
    ear_man = json.loads((ear_out / "ear_test_manifest.json").read_text(encoding="utf-8"))
    assert len(ear_man["files"]) == 4

    # Verdict 1b: OBEYS_TONES_GO_FIX_DIACRITIZER via CF pass alone
    s1b = W2.summarize_oracle_probe(out_dir=tmp_path / "sum1b", sft_cf_report=p_cf_pass)
    assert s1b["sft_cf_pass"] is True
    assert s1b["verdict"] == "OBEYS_TONES_GO_FIX_DIACRITIZER"

    # Verdict 2: PARTIAL_SIGNAL
    s2 = W2.summarize_oracle_probe(out_dir=tmp_path / "sum2", sft_cf_report=p_cf_partial)
    assert s2["sft_partial_signal"] is True
    assert s2["verdict"] == "PARTIAL_SIGNAL"

    # Verdict 3: IGNORES_TONES_PIVOT + 0.0 value preservation (NOT swallowed by `or`)
    zero_ev2 = tmp_path / "zero_ev2.json"
    zero_gate = tmp_path / "zero_gate.json"
    W2.write_json_atomic(
        zero_ev2,
        {
            "overall": {
                "tone_bacc_2class_mean": 0.0,
                "tone_bacc_2class": 0.99,
                "unit_r_mean": 0.0,
                "unit_r": 0.99,
                "frame_r_mean": 0.0,
                "frame_r": 0.99,
                "locked_tone_bacc_mean": 0.0,
                "locked_tone_bacc": 0.99,
            }
        },
    )
    W2.write_json_atomic(
        zero_gate,
        {
            "candidate": {"tone_bacc_mean": 0.0},
            "gate": {"passed": False, "verdict": "FAIL"},
            "asr_griot": {"cer_pct": 0.0},
            "cer_pct": 99.0,
        },
    )
    s3 = W2.summarize_oracle_probe(
        out_dir=tmp_path / "sum3",
        sft_cf_report=p_cf_fail,
        oracle_eval_v2=zero_ev2,
        oracle_legacy_gate=zero_gate,
    )
    assert s3["verdict"] == "IGNORES_TONES_PIVOT"
    assert s3["oracle_eval_v2"]["tone_bacc_2class"] == 0.0
    assert s3["oracle_eval_v2"]["unit_r"] == 0.0
    assert s3["oracle_eval_v2"]["frame_r"] == 0.0
    assert s3["oracle_eval_v2"]["locked_tone_bacc"] == 0.0
    assert s3["oracle_eval_v2"]["cer_pct"] == 0.0
    assert s3["oracle_legacy_gate"]["tone_bacc_mean"] == 0.0
    assert s3["oracle_legacy_gate"]["cer_pct"] == 0.0


def test_cli_parser_all_14_subcommands_and_mode_guards():
    ap = W2.build_parser()
    subparsers_action = next(
        a for a in ap._actions if getattr(a, "choices", None) and isinstance(a.choices, dict)
    )
    expected_cmds = {
        "install-py313-patch",
        "validate-data",
        "check-tokenizer",
        "prepare-data",
        "build-train-config",
        "train",
        "build-counterfactual-prompts",
        "eval-kill-gate",
        "extract-oracle-tones",
        "synth-eval30",
        "summarize-probe",
        "split-ref-sentence",
        "extract-backup-ckpt",
        "summarize-cer-diag",
        "export-shard-texts",
        "rewrite-token-shards",
        "summarize-exposure-v2",
        "merge-checkpoints",
    }
    assert set(subparsers_action.choices.keys()) == expected_cmds
    assert len(subparsers_action.choices) == 18

    # Parse all 3 new subcommands with required + optional flags
    ns_eo = ap.parse_args(
        [
            "extract-oracle-tones",
            "--calibration-bundle",
            "/tmp/cal.json",
            "--real-parquet",
            "/tmp/real.parquet",
            "--out-json",
            "/tmp/out.json",
            "--aligner-backend",
            "intensity",
            "--use-afrihubert-backbone",
            "--ref-wav",
            "/tmp/ref.wav",
            "--out-ref-txt",
            "/tmp/ref.txt",
        ]
    )
    assert ns_eo.cmd == "extract-oracle-tones"
    assert ns_eo.aligner_backend == "intensity"
    assert ns_eo.use_afrihubert_backbone is True
    assert ns_eo.tone_style == "unicode"
    assert ns_eo.device == "cuda"

    ns_se = ap.parse_args(
        [
            "synth-eval30",
            "--backbone",
            "omnivoice",
            "--mode",
            "zero_shot",
            "--ckpt-dir",
            "/tmp/ckpt",
            "--prompts-json",
            "/tmp/prompts.json",
            "--out-dir",
            "/tmp/out",
            "--force",
        ]
    )
    assert ns_se.cmd == "synth-eval30"
    assert ns_se.mode == "zero_shot"
    assert ns_se.seed == 42
    assert ns_se.force is True

    ns_sp = ap.parse_args(
        [
            "summarize-probe",
            "--out-dir",
            "/tmp/probe",
            "--oracle-eval-v2",
            "/tmp/ev2.json",
            "--oracle-legacy-gate",
            "/tmp/gate.json",
            "--ear-test-out-dir",
            "/tmp/ear",
        ]
    )
    assert ns_sp.cmd == "summarize-probe"
    assert ns_sp.oracle_legacy_gate == "/tmp/gate.json"

    # Parse all 3 new exposure-v2 subcommands with required + optional flags
    ns_est = ap.parse_args(
        [
            "export-shard-texts",
            "--tokens-dir",
            "/tmp/tokens",
            "--out-jsonl",
            "/tmp/untoned.jsonl",
        ]
    )
    assert ns_est.cmd == "export-shard-texts"
    assert ns_est.tokens_dir == "/tmp/tokens"
    assert ns_est.out_jsonl == "/tmp/untoned.jsonl"

    ns_rts = ap.parse_args(
        [
            "rewrite-token-shards",
            "--tokens-dir",
            "/tmp/tokens",
            "--v3-predictions-jsonl",
            "/tmp/v3.jsonl",
            "--tone-style",
            "ascii",
            "--step21-meta-jsonl",
            "/tmp/m1.jsonl",
            "--step21-meta-jsonl",
            "/tmp/m2.jsonl",
            "--out-stats-json",
            "/tmp/stats.json",
        ]
    )
    assert ns_rts.cmd == "rewrite-token-shards"
    assert ns_rts.tone_style == "ascii"
    assert ns_rts.step21_meta_jsonls == ["/tmp/m1.jsonl", "/tmp/m2.jsonl"]
    assert ns_rts.out_stats_json == "/tmp/stats.json"

    ns_sev = ap.parse_args(
        [
            "summarize-exposure-v2",
            "--arms-json",
            "/tmp/arms.json",
            "--out-dir",
            "/tmp/out",
            "--tagging-stats-json",
            "/tmp/tag.json",
            "--cu-ledger-json",
            "/tmp/cu.json",
            "--ear-test-out-dir",
            "/tmp/ear",
        ]
    )
    assert ns_sev.cmd == "summarize-exposure-v2"
    assert ns_sev.tagging_stats_json == "/tmp/tag.json"
    assert ns_sev.cu_ledger_json == "/tmp/cu.json"
    assert ns_sev.ear_test_out_dir == "/tmp/ear"
    assert ns_sev.summary_prefix == "exposure_v2"
    assert ns_sev.title is None
    assert ns_sev.include_v2_arm_baselines is False

    ns_sev_ext = ap.parse_args(
        [
            "summarize-exposure-v2",
            "--arms-json",
            "/tmp/arms.json",
            "--out-dir",
            "/tmp/out",
            "--summary-prefix",
            "sweetspot_v21",
            "--title",
            "Sweet-Spot Summary",
            "--include-v2-arm-baselines",
        ]
    )
    assert ns_sev_ext.summary_prefix == "sweetspot_v21"
    assert ns_sev_ext.title == "Sweet-Spot Summary"
    assert ns_sev_ext.include_v2_arm_baselines is True

    # Parse merge-checkpoints with defaults and all optional flags
    ns_mc_def = ap.parse_args(
        [
            "merge-checkpoints",
            "--ckpt-a",
            "/tmp/a",
            "--ckpt-b",
            "/tmp/b",
            "--out-dir",
            "/tmp/merged",
        ]
    )
    assert ns_mc_def.cmd == "merge-checkpoints"
    assert ns_mc_def.alpha == pytest.approx(0.5)
    assert ns_mc_def.method == "linear"
    assert ns_mc_def.no_verify_config is False
    assert ns_mc_def.overwrite is False

    ns_mc_opt = ap.parse_args(
        [
            "merge-checkpoints",
            "--ckpt-a",
            "/tmp/a",
            "--ckpt-b",
            "/tmp/b",
            "--out-dir",
            "/tmp/merged",
            "--alpha",
            "0.35",
            "--method",
            "slerp",
            "--no-verify-config",
            "--overwrite",
        ]
    )
    assert ns_mc_opt.alpha == pytest.approx(0.35)
    assert ns_mc_opt.method == "slerp"
    assert ns_mc_opt.no_verify_config is True
    assert ns_mc_opt.overwrite is True

    with pytest.raises(SystemExit):
        ap.parse_args(
            [
                "merge-checkpoints",
                "--ckpt-a",
                "/tmp/a",
                "--ckpt-b",
                "/tmp/b",
                "--out-dir",
                "/tmp/merged",
                "--method",
                "invalid",
            ]
        )

    # zero_shot MUST be rejected by build-train-config and train, but accepted by eval-kill-gate & synth-eval30
    with pytest.raises(SystemExit):
        ap.parse_args(
            [
                "build-train-config",
                "--backbone",
                "omnivoice",
                "--mode",
                "zero_shot",
                "--init-model",
                "/ckpt",
                "--out",
                "/tmp/cfg.json",
            ]
        )
    with pytest.raises(SystemExit):
        ap.parse_args(
            [
                "train",
                "--backbone",
                "omnivoice",
                "--mode",
                "zero_shot",
                "--train-config",
                "/tmp/cfg.json",
                "--output-dir",
                "/tmp/out",
            ]
        )
    ns_kg = ap.parse_args(
        [
            "eval-kill-gate",
            "--backbone",
            "omnivoice",
            "--mode",
            "zero_shot",
            "--out-dir",
            "/tmp/out",
        ]
    )
    assert ns_kg.mode == "zero_shot"




# ---------------------------------------------------------------------------
# 15. Wave 2 Step 2.3 CER & Truncation Diagnostic Tests
# ---------------------------------------------------------------------------
def test_evaluate_kill_gate_23_eval_v2_mean_keys():
    """evaluate_kill_gate_23 must accept *_mean suffixed keys from real stage3_eval_v2.py schema."""
    cf_ok = {
        "counterfactual_pass": True,
        "mean_signed_delta_f0_st": 2.5,
        "flip_accuracy": 0.85,
        "p_value": 0.01,
        "n_valid": 10,
        "n_total": 10,
    }
    ev2_mean = {
        "overall": {
            "unit_r_mean": 0.52,
            "tone_bacc_2class_mean": 0.78,
            "hnr_db_mean": 16.5,
            "pitch_glitch_rate_mean": 0.002,
            "cer_pct": 7.5,
        },
        "tier4_guardrail": {
            "on_means": {"tier4_pass_count": 5},
            "clip_all_pass_rate": 0.50,
        },
    }
    rep = W2.evaluate_kill_gate_23(cf_ok, eval_v2_summary=ev2_mean)
    assert rep["verdict"] == "PASS"
    assert rep["eval_v2"]["unit_r"] == 0.52
    assert rep["eval_v2"]["tone_bacc_2class"] == 0.78
    assert rep["eval_v2"]["tier4"]["hnr_db"] == 16.5
    assert rep["eval_v2"]["tier4"]["pitch_glitch_rate"] == 0.002
    assert rep["eval_v2"]["tier4"]["on_means_pass_count"] == 5
    assert rep["eval_v2"]["tier4"]["clip_all_pass_rate"] == 0.50
    assert rep["eval_v2"]["cer_pct"] == 7.5

    # Legacy flat keys still work
    ev2_flat = {
        "overall": {
            "unit_r": 0.48,
            "tone_bacc_2class": 0.74,
            "hnr_db": 14.0,
            "pitch_glitch_rate": 0.003,
            "cer_pct": 10.0,
        },
        "tier4_guardrail": {"on_means": {"tier4_pass_count": 4}},
    }
    rep2 = W2.evaluate_kill_gate_23(cf_ok, eval_v2_summary=ev2_flat)
    assert rep2["verdict"] == "PASS"
    assert rep2["eval_v2"]["unit_r"] == 0.48
    assert rep2["eval_v2"]["tone_bacc_2class"] == 0.74

    # tone_bacc fallback
    ev2_bacc = {"overall": {"tone_bacc": 0.73, "unit_r": 0.50, "hnr_db": 15.0, "pitch_glitch_rate": 0.001}}
    rep3 = W2.evaluate_kill_gate_23(cf_ok, eval_v2_summary=ev2_bacc)
    assert rep3["eval_v2"]["tone_bacc_2class"] == 0.73


def test_strip_downstep_markers():
    assert W2.strip_downstep_markers("dá" + W2.DOWNSTEP_SIGN + "n") == "dán"
    assert W2.strip_downstep_markers("pá:!H") == "pá:H"
    assert W2.strip_downstep_markers("kɔ:!H mɛ́ꜜ") == "kɔ:H mɛ́"
    # H/L marks preserved
    assert ":H" in W2.strip_downstep_markers("a:H b:L")
    assert ":L" in W2.strip_downstep_markers("a:H b:L")


def test_normalize_toned_text():
    # preserve by default
    text = "Sàá àdùàné yí yɛ̀ pápá páá."
    assert W2.normalize_toned_text(text) == text
    # strip downstep
    ds_text = "dá" + W2.DOWNSTEP_SIGN + "n"
    assert W2.normalize_toned_text(ds_text, strip_downstep=True) == "dán"
    # nfc normalization
    nfd_text = unicodedata.normalize("NFD", "Sàá")
    assert W2.normalize_toned_text(nfd_text, unicode_form="nfc") == unicodedata.normalize("NFC", nfd_text)
    # nfd normalization
    nfc_text = "Sàá"
    assert W2.normalize_toned_text(nfc_text, unicode_form="nfd") == unicodedata.normalize("NFD", nfc_text)
    # invalid form
    with pytest.raises(ValueError):
        W2.normalize_toned_text("test", unicode_form="invalid")


def test_compute_opening_drop_metrics():
    # Normal case: all opening words present
    ref = "Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀."
    hyp = "Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀."
    m = W2.compute_opening_drop_metrics(ref, hyp)
    assert m["opening_word_recall"] == 1.0
    assert m["opening_dropped"] is False
    assert m["len_ratio"] == 1.0

    # Opening dropped: hyp missing first words
    ref2 = "Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀ hɛ."
    hyp2 = "na mè kɔ́ɔ̀ hɛ."
    m2 = W2.compute_opening_drop_metrics(ref2, hyp2)
    assert m2["opening_word_recall"] <= 0.2
    assert m2["opening_dropped"] is True
    assert m2["len_ratio"] < 1.0

    # Short ref text: not flagged as dropped even with low recall
    ref3 = "Sàá pápá."
    hyp3 = "pápá."
    m3 = W2.compute_opening_drop_metrics(ref3, hyp3)
    assert m3["opening_dropped"] is False  # len(ref_words) < 6

    # Empty hyp
    m4 = W2.compute_opening_drop_metrics("Sàá àdùàné yí yɛ̀ pápá páá.", "")
    assert m4["opening_dropped"] is True
    assert m4["len_ratio"] == 0.0


def test_split_ref_first_sentence(tmp_path: Path):
    sr = 16000
    # 2 seconds of audio: 1s loud + 1s quiet (trough at ~1s)
    loud = _synth_harmonic_contour([(1.0, 200.0)], sr=sr, amp=0.3)
    quiet = _synth_harmonic_contour([(1.0, 200.0)], sr=sr, amp=0.05)
    y = np.concatenate([loud, quiet])
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), y, sr, subtype="PCM_16")

    ref_text = "Sàá àdùàné yí yɛ̀ pápá páá. Mè kɔ́ɔ̀ àfúóm̀ ànɔ̀pá yí."
    out_wav = tmp_path / "out.wav"
    out_txt = tmp_path / "out.txt"
    res = W2.split_ref_first_sentence(ref_wav, ref_text, out_wav, out_txt, target_rms_dbfs=-20.0)
    assert out_wav.is_file()
    assert out_txt.is_file()
    assert res["sent1"].endswith(".")
    assert "Mè" not in res["sent1"]
    assert res["expected_frac"] > 0.0
    assert res["expected_frac"] < 1.0
    assert res["cut_sample"] is not None
    # Read output audio
    out_data, out_sr = sf.read(str(out_wav), dtype="float32")
    assert out_sr == sr
    assert len(out_data) < len(y)  # should be shorter than full

    # Single sentence: no split needed
    ref_text_single = "Sàá àdùàné yí yɛ̀ pápá páá."
    out_wav2 = tmp_path / "out2.wav"
    out_txt2 = tmp_path / "out2.txt"
    res2 = W2.split_ref_first_sentence(ref_wav, ref_text_single, out_wav2, out_txt2)
    assert res2["expected_frac"] == 1.0
    assert out_wav2.is_file()

    # No sentence boundary
    with pytest.raises(ValueError):
        W2.split_ref_first_sentence(ref_wav, "no boundary here", tmp_path / "x.wav", tmp_path / "x.txt")


def test_extract_checkpoint_weights_from_tar(tmp_path: Path):
    import io
    import tarfile

    # Build a tar with two checkpoint dirs
    tar_path = tmp_path / "backup.tar"
    with tarfile.open(str(tar_path), "w") as tar:
        # checkpoint-800 dir
        d1 = tarfile.TarInfo(name="checkpoint-800")
        d1.type = tarfile.DIRTYPE
        tar.addfile(d1)
        for name, data in [
            ("checkpoint-800/model.safetensors", b"weights"),
            ("checkpoint-800/config.json", b'{"test": true}'),
            ("checkpoint-800/optimizer.pt", b"opt"),
            ("checkpoint-800/scheduler.pt", b"sched"),
            ("checkpoint-800/random_states_0.pkl", b"rs"),
            ("checkpoint-800/file.tmp", b"tmp"),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        # checkpoint-1000 dir
        d2 = tarfile.TarInfo(name="checkpoint-1000")
        d2.type = tarfile.DIRTYPE
        tar.addfile(d2)
        for name, data in [
            ("checkpoint-1000/model.safetensors", b"weights2"),
            ("checkpoint-1000/config.json", b'{"test": true}'),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    out_dir = tmp_path / "extracted"
    res = W2.extract_checkpoint_weights_from_tar(tar_path, out_dir, checkpoint_name="non_latest")
    assert res["selected_checkpoint"] == "checkpoint-800"
    assert "checkpoint-800" in res["all_checkpoints"]
    assert "checkpoint-1000" in res["all_checkpoints"]
    assert res["n_extracted_files"] >= 2  # model.safetensors + config.json
    # optimizer/scheduler/random_states/.tmp should be skipped
    extracted_files = res["extracted_files"]
    assert not any("optimizer" in f for f in extracted_files)
    assert not any("scheduler" in f for f in extracted_files)
    assert not any("random_states" in f for f in extracted_files)
    assert not any(".tmp" in f for f in extracted_files)
    # Files actually exist
    assert (out_dir / "checkpoint-800" / "model.safetensors").is_file()
    assert (out_dir / "checkpoint-800" / "config.json").is_file()
    assert not (out_dir / "checkpoint-800" / "optimizer.pt").exists()

    # Explicit checkpoint name
    res2 = W2.extract_checkpoint_weights_from_tar(tar_path, out_dir / "exp", checkpoint_name="checkpoint-1000")
    assert res2["selected_checkpoint"] == "checkpoint-1000"
    assert (out_dir / "exp" / "checkpoint-1000" / "model.safetensors").is_file()

    # Non-existent checkpoint
    with pytest.raises(ValueError):
        W2.extract_checkpoint_weights_from_tar(tar_path, out_dir / "bad", checkpoint_name="checkpoint-999")

    # Unsafe tar with absolute path
    bad_tar = tmp_path / "bad.tar"
    with tarfile.open(str(bad_tar), "w") as tar:
        info = tarfile.TarInfo(name="/etc/passwd")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"test"))
    with pytest.raises(ValueError):
        W2.extract_checkpoint_weights_from_tar(bad_tar, out_dir / "bad2")

    # Unsafe tar with symlink
    sym_tar = tmp_path / "sym.tar"
    with tarfile.open(str(sym_tar), "w") as tar:
        info = tarfile.TarInfo(name="link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(ValueError):
        W2.extract_checkpoint_weights_from_tar(sym_tar, out_dir / "bad3")


def test_summarize_cer_diagnostic(tmp_path: Path):
    # Build arm dirs with required files
    arm1_dir = tmp_path / "arm1"
    arm1_dir.mkdir()
    # asr_griot_per_clip.csv
    with open(arm1_dir / "asr_griot_per_clip.csv", "w", encoding="utf-8") as f:
        f.write("clip_id,cer,ref_text,hyp_text\n")
        f.write("c1,5.0,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.\n")
        f.write("c2,7.0,Àmá tɔ́ bɔ̀rɔ̀déɛ̀ wɔ̀ dwá só.,Àmá tɔ́ bɔ̀rɔ̀déɛ̀ wɔ̀ dwá só.\n")
    # kill_gate_23_report.json
    W2.write_json_atomic(arm1_dir / "kill_gate_23_report.json", {
        "counterfactual": {
            "n_valid": 8,
            "n_total": 10,
            "mean_signed_delta_f0_st": 2.0,
            "flip_accuracy": 0.80,
            "p_value": 0.02,
            "mean_abs_carrier_delta_st": 0.5,
        },
    })
    # synth_telemetry.json
    W2.write_json_atomic(arm1_dir / "synth_telemetry.json", {
        "telemetry": [
            {"raw_duration_s": 2.5, "trimmed_duration_s": 2.0},
            {"raw_duration_s": 0.8, "trimmed_duration_s": 0.7},
        ],
    })
    # eval_v2_summary.json
    W2.write_json_atomic(arm1_dir / "eval_v2_summary.json", {
        "overall": {"tone_bacc_2class_mean": 0.76, "unit_r_mean": 0.50},
    })

    arm2_dir = tmp_path / "arm2"
    arm2_dir.mkdir()
    with open(arm2_dir / "asr_griot_per_clip.csv", "w", encoding="utf-8") as f:
        f.write("clip_id,cer,ref_text,hyp_text\n")
        f.write("c1,12.0,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.,na mè kɔ́ɔ̀.\n")
    W2.write_json_atomic(arm2_dir / "kill_gate_23_report.json", {
        "counterfactual": {
            "n_valid": 5,
            "n_total": 10,
            "mean_signed_delta_f0_st": 1.0,
            "flip_accuracy": 0.60,
            "p_value": 0.10,
            "mean_abs_carrier_delta_st": 1.0,
        },
    })
    W2.write_json_atomic(arm2_dir / "synth_telemetry.json", {
        "telemetry": [
            {"raw_duration_s": 3.0, "trimmed_duration_s": 2.8},
        ],
    })

    arms = [
        {"name": "arm1", "out_dir": str(arm1_dir), "zero_shot": False},
        {"name": "arm2", "out_dir": str(arm2_dir), "zero_shot": False},
    ]
    arms_json = tmp_path / "arms.json"
    W2.write_json_atomic(arms_json, arms)

    out_dir = tmp_path / "diag_out"
    res = W2.summarize_cer_diagnostic(arms, out_dir=out_dir)
    assert (out_dir / "cer_diag_summary.json").is_file()
    assert (out_dir / "cer_diag_summary.md").is_file()
    assert len(res["arms"]) == 2
    # arm1 should rank better (lower CER, higher valid_rate, higher delta_f0)
    assert res["ranked_arm_names"][0] == "arm1"
    assert "arm1" in res["top_arms"]
    # Check arm1 summary
    a1 = [a for a in res["arms"] if a["name"] == "arm1"][0]
    assert a1["mean_cer"] == 6.0  # mean of 5.0 and 7.0
    assert a1["n_clips"] == 2
    assert a1["cf_valid_rate"] == 0.8
    assert a1["mean_signed_delta_f0_st"] == 2.0
    assert a1["tone_bacc_2class"] == 0.76
    assert a1["unit_r"] == 0.50
    assert a1["n_short_under_1s"] == 1  # 0.7 < 1.0
    # arm2 has opening drop
    a2 = [a for a in res["arms"] if a["name"] == "arm2"][0]
    assert a2["n_opening_dropped"] == 1


def test_synth_eval30_new_diagnostic_flags(tmp_path: Path, monkeypatch):
    """Test that run_eval30_synth passes diagnostic kwargs to _create_backbone_synthesizer."""
    prompts = {"records": [{"k": 1, "id": "s1", "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá."}]}
    prompts_path = tmp_path / "prompts.json"
    W2.write_json_atomic(prompts_path, prompts)

    factory_kwargs: dict[str, Any] = {}

    def _fake_factory(**kwargs):
        factory_kwargs.update(kwargs)

        def _synth(text: str, s: int):
            return _synth_harmonic_contour([(0.25, 180.0)], sr=24000), 24000

        def _cleanup():
            pass

        return _synth, _cleanup

    monkeypatch.setattr(W2, "_create_backbone_synthesizer", _fake_factory)

    out_dir = tmp_path / "eval30_diag"
    W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt",
        prompts_json=prompts_path,
        out_dir=out_dir,
        tone_style="unicode",
        seed=42,
        speed=1.2,
        preprocess_prompt=False,
        strip_downstep=True,
        unicode_form="nfc",
        skip_trim=True,
        duration_mode="untoned_weight",
        min_duration_s=1.5,
    )
    assert factory_kwargs["speed"] == 1.2
    assert factory_kwargs["preprocess_prompt"] is False
    assert factory_kwargs["strip_downstep"] is True
    assert factory_kwargs["unicode_form"] == "nfc"
    assert factory_kwargs["skip_trim"] is True
    assert factory_kwargs["duration_mode"] == "untoned_weight"
    assert factory_kwargs["min_duration_s"] == 1.5
    assert factory_kwargs["telemetry_out"] is not None


def test_synth_eval30_only_ks_filter(tmp_path: Path, monkeypatch):
    """Test that only_ks filters prompts correctly."""
    prompts = {"records": [
        {"k": 1, "id": "s1", "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá."},
        {"k": 2, "id": "s2", "toned_text": "Àmá tɔ́ bɔ̀rɔ̀déɛ̀ wɔ̀ dwá só."},
        {"k": 3, "id": "s3", "toned_text": "Mè pàpà kɔ́ɔ̀ àfúóm̀ ànɔ̀pá yí."},
    ]}
    prompts_path = tmp_path / "prompts.json"
    W2.write_json_atomic(prompts_path, prompts)

    def _fake_factory(**kwargs):
        def _synth(text: str, s: int):
            return _synth_harmonic_contour([(0.25, 180.0)], sr=24000), 24000

        def _cleanup():
            pass

        return _synth, _cleanup

    monkeypatch.setattr(W2, "_create_backbone_synthesizer", _fake_factory)

    out_dir = tmp_path / "eval30_only"
    res = W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt",
        prompts_json=prompts_path,
        out_dir=out_dir,
        tone_style="unicode",
        only_ks=[1, 3],
    )
    assert res["n_prompts"] == 2
    ks = [r["k"] for r in res["rows"]]
    assert ks == [1, 3]


def test_cli_new_diagnostic_flags():
    ap = W2.build_parser()
    # synth-eval30 with diagnostic flags
    ns = ap.parse_args([
        "synth-eval30", "--backbone", "omnivoice", "--mode", "zero_shot",
        "--ckpt-dir", "/ckpt", "--prompts-json", "/p.json", "--out-dir", "/out",
        "--speed", "1.5", "--no-preprocess-prompt", "--strip-downstep",
        "--unicode-form", "nfc", "--skip-trim", "--duration-mode", "untoned_weight",
        "--min-duration-s", "2.0", "--only-ks", "1,3,5",
    ])
    assert ns.speed == 1.5
    assert ns.no_preprocess_prompt is True
    assert ns.strip_downstep is True
    assert ns.unicode_form == "nfc"
    assert ns.skip_trim is True
    assert ns.duration_mode == "untoned_weight"
    assert ns.min_duration_s == 2.0
    assert ns.only_ks == "1,3,5"

    # eval-kill-gate with diagnostic flags
    ns_kg = ap.parse_args([
        "eval-kill-gate", "--backbone", "omnivoice", "--mode", "zero_shot",
        "--out-dir", "/out", "--speed", "0.9", "--strip-downstep",
        "--unicode-form", "nfd", "--skip-trim", "--duration-mode", "floor",
        "--min-duration-s", "1.0", "--only-ids", "mp_01,mp_05",
    ])
    assert ns_kg.speed == 0.9
    assert ns_kg.strip_downstep is True
    assert ns_kg.unicode_form == "nfd"
    assert ns_kg.skip_trim is True
    assert ns_kg.duration_mode == "floor"
    assert ns_kg.min_duration_s == 1.0
    assert ns_kg.only_ids == "mp_01,mp_05"

    # split-ref-sentence
    ns_srs = ap.parse_args([
        "split-ref-sentence", "--ref-wav", "/ref.wav", "--ref-text", "Hello. World.",
        "--out-wav", "/out.wav", "--out-txt", "/out.txt", "--target-rms-dbfs", "-18.0",
    ])
    assert ns_srs.ref_wav == "/ref.wav"
    assert ns_srs.target_rms_dbfs == -18.0

    # extract-backup-ckpt
    ns_ebc = ap.parse_args([
        "extract-backup-ckpt", "--tar-path", "/backup.tar", "--out-dir", "/out",
        "--checkpoint-name", "checkpoint-500",
    ])
    assert ns_ebc.checkpoint_name == "checkpoint-500"

    # summarize-cer-diag
    ns_scd = ap.parse_args([
        "summarize-cer-diag", "--arms-json", "/arms.json", "--out-dir", "/out",
    ])
    assert ns_scd.arms_json == "/arms.json"

    # split-ref-sentence accepts --ref-txt without --ref-text
    ns_srs_file = ap.parse_args([
        "split-ref-sentence", "--ref-wav", "/ref.wav", "--ref-txt", "/ref.txt",
        "--out-wav", "/out.wav", "--out-txt", "/out.txt",
    ])
    assert ns_srs_file.ref_txt == "/ref.txt"
    assert ns_srs_file.ref_text is None


# ---------------------------------------------------------------------------
# 16. Regression Tests for CER Diagnostic & Backbone Synthesizer Bugfixes (1-7)
# ---------------------------------------------------------------------------
def _install_fake_torch_module(monkeypatch):
    """Install a minimal fake torch module in sys.modules for CPU unit tests."""
    import types
    from contextlib import nullcontext

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float32 = "fp32"
    fake_torch.manual_seed = lambda _s: None
    fake_torch.inference_mode = lambda: nullcontext()
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        manual_seed_all=lambda _s: None,
        empty_cache=lambda: None,
    )
    fake_torch.cuda = fake_cuda
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return fake_torch


def test_bpe_count_and_duration_mode_vc_prompt_and_signature_guard(tmp_path: Path, monkeypatch):
    """Covers Bug 1 (_bpe_count with explicit model_obj on OmniVoice & VoxCPM2) and
    Bug 6 (vc_prompt ref_audio_tokens/audio_tokens duration, ref_duration_used_s, generate duration guard)."""
    import types

    _install_fake_torch_module(monkeypatch)

    # Create a 4.0s raw ref wav so we can distinguish vc_prompt post-preprocess duration (2.0s) from raw (4.0s)
    sr = 24000
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), _synth_harmonic_contour([(4.0, 180.0)], sr=sr), sr, subtype="PCM_16")
    ref_text = "Sàá àdùàné yí yɛ̀ pápá páá."
    prompt_text = "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."

    captured_gen_kwargs: list[dict[str, Any]] = []

    class _MockOmniVoiceWithDuration:
        sampling_rate = sr

        def __init__(self, tok_attr: str = "text_tokenizer", vc_prompt_obj: Any = None):
            tok = _ByteLevelMockTokenizer()
            if tok_attr == "text_tokenizer":
                self.text_tokenizer = tok
            elif tok_attr == "tokenizer":
                self.tokenizer = tok
            elif tok_attr == "llm.tokenizer":
                self.llm = types.SimpleNamespace(tokenizer=tok)
            self._vc_prompt_obj = vc_prompt_obj

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls._instance

        def create_voice_clone_prompt(self, ref_audio, ref_text, preprocess_prompt=True):
            return self._vc_prompt_obj

        def generate(
            self,
            text,
            language=None,
            voice_clone_prompt=None,
            num_step=32,
            guidance_scale=2.0,
            t_shift=0.1,
            speed=1.0,
            denoise=False,
            postprocess_output=False,
            pad_duration=0.0,
            fade_duration=0.0,
            duration=None,
        ):
            captured_gen_kwargs.append({"duration": duration, "text": text})
            return _synth_harmonic_contour([(1.0, 180.0)], sr=sr)

    class _MockOmniVoiceNoDuration:
        sampling_rate = sr

        def __init__(self):
            self.llm = types.SimpleNamespace(tokenizer=_ByteLevelMockTokenizer())

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls._instance

        def create_voice_clone_prompt(self, ref_audio, ref_text):
            return types.SimpleNamespace(audio_tokens=np.zeros((8, 75), dtype=np.int64))

        def generate(
            self,
            text,
            language=None,
            voice_clone_prompt=None,
            num_step=32,
            guidance_scale=2.0,
            t_shift=0.1,
            speed=1.0,
            denoise=False,
            postprocess_output=False,
            pad_duration=0.0,
            fade_duration=0.0,
        ):
            captured_gen_kwargs.append({"no_duration_sig": True, "text": text})
            return _synth_harmonic_contour([(1.0, 180.0)], sr=sr)

    fake_ov_mod = types.ModuleType("omnivoice")
    fake_ov_utils = types.ModuleType("omnivoice.utils")
    fake_ov_utils.lang_map = types.SimpleNamespace(LANG_IDS=set())
    monkeypatch.setitem(sys.modules, "omnivoice", fake_ov_mod)
    monkeypatch.setitem(sys.modules, "omnivoice.utils", fake_ov_utils)

    # Case A: vc_prompt exposes ref_audio_tokens with 50 frames @ default 25 Hz -> 2.0s (not 4.0s raw wav!)
    vc_prompt_2s = types.SimpleNamespace(ref_audio_tokens=np.zeros((8, 50), dtype=np.int64))
    _MockOmniVoiceWithDuration._instance = _MockOmniVoiceWithDuration("text_tokenizer", vc_prompt_2s)
    fake_ov_mod.OmniVoice = _MockOmniVoiceWithDuration

    tel_a: list[dict[str, Any]] = []
    synth_fn, cleanup = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_a",
        duration_mode="untoned_weight",
        telemetry_out=tel_a,
    )
    try:
        synth_fn(prompt_text, 42)
    finally:
        cleanup()

    assert len(tel_a) == 1
    assert tel_a[0]["ref_bpe_tokens"] == len(ref_text.encode("utf-8"))
    assert tel_a[0]["prompt_bpe_tokens"] == len(prompt_text.encode("utf-8"))
    assert tel_a[0]["ref_duration_used_s"] == pytest.approx(2.0, abs=1e-4)
    expected_ratio = len(W2.strip_surface_tones(prompt_text)) / len(W2.strip_surface_tones(ref_text))
    assert tel_a[0]["passed_duration_s"] == pytest.approx(expected_ratio * 2.0, abs=1e-3)
    assert captured_gen_kwargs[-1]["duration"] == pytest.approx(expected_ratio * 2.0, abs=1e-3)

    # Case B: vc_prompt has no audio tokens -> falls back to raw ref_wav duration (4.0s), tokenizer attr works
    _MockOmniVoiceWithDuration._instance = _MockOmniVoiceWithDuration("tokenizer", {"other": 1})
    tel_b: list[dict[str, Any]] = []
    synth_fn_b, cleanup_b = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_b",
        duration_mode="untoned_weight",
        telemetry_out=tel_b,
    )
    try:
        synth_fn_b(prompt_text, 42)
    finally:
        cleanup_b()

    assert tel_b[0]["ref_bpe_tokens"] == len(ref_text.encode("utf-8"))
    assert tel_b[0]["ref_duration_used_s"] == pytest.approx(4.0, abs=1e-3)
    assert tel_b[0]["passed_duration_s"] == pytest.approx(expected_ratio * 4.0, abs=1e-3)

    # Case C: model.generate does NOT accept `duration` -> does not crash, omits duration, audio_tokens (75/25=3.0s), llm.tokenizer works
    _MockOmniVoiceNoDuration._instance = _MockOmniVoiceNoDuration()
    fake_ov_mod.OmniVoice = _MockOmniVoiceNoDuration
    tel_c: list[dict[str, Any]] = []
    synth_fn_c, cleanup_c = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_c",
        duration_mode="untoned_weight",
        telemetry_out=tel_c,
    )
    try:
        synth_fn_c(prompt_text, 42)
    finally:
        cleanup_c()

    assert captured_gen_kwargs[-1].get("no_duration_sig") is True
    assert tel_c[0]["passed_duration_s"] is None
    assert tel_c[0]["ref_duration_used_s"] == pytest.approx(3.0, abs=1e-4)
    assert tel_c[0]["prompt_bpe_tokens"] == len(prompt_text.encode("utf-8"))

    # Case D: VoxCPM2 backbone _bpe_count with mock tokenizer
    class _MockVoxCPM:
        def __init__(self, **kwargs):
            self.tokenizer = _ByteLevelMockTokenizer()
            self.tts_model = types.SimpleNamespace(sample_rate=sr)

        def generate(self, text, cfg_value=2.0, inference_timesteps=10, normalize=False, prompt_wav_path=None, prompt_text=None):
            return _synth_harmonic_contour([(0.5, 180.0)], sr=sr)

    fake_vox_mod = types.ModuleType("voxcpm")
    fake_vox_mod.VoxCPM = _MockVoxCPM
    monkeypatch.setitem(sys.modules, "voxcpm", fake_vox_mod)

    tel_v: list[dict[str, Any]] = []
    synth_v, cleanup_v = W2._create_backbone_synthesizer(
        backbone="voxcpm2",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_v",
        telemetry_out=tel_v,
    )
    try:
        synth_v(prompt_text, 42)
    finally:
        cleanup_v()

    assert tel_v[0]["ref_bpe_tokens"] == len(ref_text.encode("utf-8"))
    assert tel_v[0]["prompt_bpe_tokens"] == len(prompt_text.encode("utf-8"))
    assert tel_v[0]["ref_duration_used_s"] == pytest.approx(4.0, abs=1e-3)


def test_summarize_cer_diagnostic_real_schema_empty_hyp_and_nested_layout(tmp_path: Path):
    """Covers Bugs 2 & 3: n_pairs_valid/n_pairs_total, real asr_griot_per_clip.csv columns,
    empty hyp_n counting as opening_dropped=True, asr_griot_summary.json corpus CER preference,
    mean_eval30_audio_secs, nested auto-discovery, and explicit arm dir overrides."""
    # Arm 1: Nested standard layout (eval30/legacy_gate, cf, eval30/eval_v2, eval30 & cf synth_telemetry.json)
    arm1 = tmp_path / "arm_nested"
    (arm1 / "eval30" / "legacy_gate").mkdir(parents=True)
    (arm1 / "eval30" / "eval_v2").mkdir(parents=True)
    (arm1 / "cf").mkdir(parents=True)

    # Real asr_griot_per_clip.csv schema with one silent/empty hyp clip!
    with open(arm1 / "eval30" / "legacy_gate" / "asr_griot_per_clip.csv", "w", encoding="utf-8") as f:
        f.write("k,id,ref,ref_n,hyp,hyp_n,cer_pct,wer_pct,audio_secs,asr_secs,error\n")
        f.write("100,twi_100,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.,saa aduane yi yɛ papa paa na me kɔɔ,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.,saa aduane yi yɛ papa paa na me kɔɔ,0.0,0.0,3.2,0.4,\n")
        f.write("101,twi_101,Àmá tɔ́ bɔ̀rɔ̀déɛ̀ wɔ̀ dwá só anɔpa yi.,ama tɔ bɔrɔdeɛ wɔ dwa so anɔpa yi,,,100.0,100.0,0.6,0.2,\n")

    # Corpus-level asr_griot_summary.json should be preferred over unweighted CSV mean (50.0 vs 42.5)
    W2.write_json_atomic(arm1 / "eval30" / "legacy_gate" / "asr_griot_summary.json", {
        "cer_pct": 42.5,
        "n_scored": 2,
    })

    # Real aggregate_counterfactual_scores() schema: n_pairs_valid / n_pairs_total
    W2.write_json_atomic(arm1 / "cf" / "kill_gate_23_report.json", {
        "counterfactual": {
            "n_pairs_valid": 36,
            "n_pairs_total": 40,
            "mean_signed_delta_f0_st": 2.4,
            "flip_accuracy": 0.90,
            "p_value": 0.0001,
            "mean_abs_carrier_delta_st": 0.3,
        }
    })
    W2.write_json_atomic(arm1 / "eval30" / "eval_v2" / "eval_v2_summary.json", {
        "overall": {"tone_bacc_2class_mean": 0.81, "unit_r_mean": 0.54},
    })
    # Telemetry split across eval30 and cf subdirs
    W2.write_json_atomic(arm1 / "eval30" / "synth_telemetry.json", {
        "telemetry": [{"k": 100, "raw_duration_s": 3.4, "trimmed_duration_s": 3.2}],
    })
    W2.write_json_atomic(arm1 / "cf" / "synth_telemetry.json", {
        "telemetry": [{"pair_id": "mp_01", "side": "orig", "raw_duration_s": 1.0, "trimmed_duration_s": 0.8}],
    })

    # Arm 2: Explicit override dirs (eval30_dir, cf_dir, eval_v2_dir, asr_dir) pointing outside out_dir
    ext_asr = tmp_path / "ext_asr"
    ext_cf = tmp_path / "ext_cf"
    ext_ev2 = tmp_path / "ext_ev2"
    ext_e30 = tmp_path / "ext_e30"
    for d in (ext_asr, ext_cf, ext_ev2, ext_e30):
        d.mkdir(parents=True)
    with open(ext_asr / "asr_griot_per_clip.csv", "w", encoding="utf-8") as f:
        f.write("k,id,ref,ref_n,hyp,hyp_n,cer_pct,wer_pct,audio_secs,asr_secs,error\n")
        f.write("100,twi_100,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.,saa aduane yi yɛ papa paa na me kɔɔ,Sàá àdùàné yí yɛ̀ pápá páá na mè kɔ́ɔ̀.,saa aduane yi yɛ papa paa na me kɔɔ,8.0,10.0,2.5,0.3,\n")
    W2.write_json_atomic(ext_cf / "kill_gate_23_report.json", {
        "counterfactual": {
            "n_pairs_valid": 38,
            "n_pairs_total": 40,
            "mean_signed_delta_f0_st": 2.8,
            "flip_accuracy": 0.95,
            "p_value": 0.00001,
            "mean_abs_carrier_delta_st": 0.2,
        }
    })
    W2.write_json_atomic(ext_ev2 / "eval_v2_summary.json", {
        "overall": {"tone_bacc_2class_mean": 0.84, "unit_r_mean": 0.58},
    })
    W2.write_json_atomic(ext_e30 / "synth_telemetry.json", {
        "telemetry": [{"k": 100, "raw_duration_s": 2.6, "trimmed_duration_s": 2.5}],
    })

    out_dir = tmp_path / "diag_nested_out"
    res = W2.summarize_cer_diagnostic(
        [
            {"name": "nested_arm", "out_dir": str(arm1), "zero_shot": False},
            {
                "name": "explicit_arm",
                "out_dir": str(tmp_path / "empty_base"),
                "asr_dir": str(ext_asr),
                "cf_dir": str(ext_cf),
                "eval_v2_dir": str(ext_ev2),
                "eval30_dir": str(ext_e30),
                "zero_shot": False,
            },
        ],
        out_dir=out_dir,
    )

    by_name = {a["name"]: a for a in res["arms"]}
    a1 = by_name["nested_arm"]
    assert a1["mean_cer"] == pytest.approx(42.5)  # Preferred asr_griot_summary.json over CSV mean 50.0
    assert a1["n_clips"] == 2
    assert a1["n_opening_dropped"] == 1  # Empty hyp_n clip MUST count as opening_dropped=True!
    assert a1["mean_len_ratio"] == pytest.approx(0.5, abs=1e-4)  # avg of 1.0 and 0.0
    assert a1["mean_eval30_audio_secs"] == pytest.approx(1.9, abs=1e-4)  # avg of 3.2 and 0.6
    assert a1["n_cf_valid"] == 36
    assert a1["n_cf_total"] == 40
    assert a1["cf_valid_rate"] == pytest.approx(0.9)
    assert a1["mean_raw_duration_s"] == pytest.approx(2.2, abs=1e-4)  # avg of 3.4 and 1.0 across eval30+cf
    assert a1["mean_trimmed_duration_s"] == pytest.approx(2.0, abs=1e-4)
    assert a1["n_short_under_1s"] == 1
    assert a1["tone_bacc_2class"] == pytest.approx(0.81)
    assert a1["unit_r"] == pytest.approx(0.54)

    a2 = by_name["explicit_arm"]
    assert a2["mean_cer"] == pytest.approx(8.0)  # Fallback to CSV cer_pct
    assert a2["n_cf_valid"] == 38
    assert a2["n_cf_total"] == 40
    assert a2["cf_valid_rate"] == pytest.approx(0.95)
    assert a2["mean_eval30_audio_secs"] == pytest.approx(2.5)
    assert a2["mean_trimmed_duration_s"] == pytest.approx(2.5)
    assert a2["tone_bacc_2class"] == pytest.approx(0.84)
    assert res["ranked_arm_names"][0] == "explicit_arm"


def test_telemetry_clip_metadata_and_resume_merge_eval30_and_cf(tmp_path: Path, monkeypatch):
    """Covers Bug 4: eval30 telemetry stamps k/id/wav + merges by k on resume;
    CF telemetry stamps pair_id/side + merges by (pair_id, side) on resume."""
    prompts = {"records": [
        {"k": 10, "id": "s10", "toned_text": "Sàá àdùàné yí yɛ̀ pápá páá."},
        {"k": 20, "id": "s20", "toned_text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."},
    ]}
    prompts_path = tmp_path / "prompts.json"
    W2.write_json_atomic(prompts_path, prompts)

    def _fake_factory(**kwargs):
        tel_out = kwargs.get("telemetry_out")

        def _synth(text: str, s: int):
            if tel_out is not None:
                tel_out.append({"raw_duration_s": 1.25, "trimmed_duration_s": 1.10, "seed": s})
            return _synth_harmonic_contour([(0.25, 180.0)], sr=24000), 24000

        return _synth, lambda: None

    monkeypatch.setattr(W2, "_create_backbone_synthesizer", _fake_factory)

    # First run: only k=10
    e30_out = tmp_path / "eval30_resume"
    W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt",
        prompts_json=prompts_path,
        out_dir=e30_out,
        only_ks=[10],
    )
    tel1 = json.loads((e30_out / "synth_telemetry.json").read_text(encoding="utf-8"))["telemetry"]
    assert len(tel1) == 1
    assert tel1[0]["k"] == 10
    assert tel1[0]["id"] == "s10"
    assert tel1[0]["wav"].endswith("010.wav")

    # Second run (resume, not force): synthesize k=20 while k=10 is cached -> both preserved!
    W2.run_eval30_synth(
        backbone="omnivoice",
        mode="zero_shot",
        ckpt_dir="/ckpt",
        prompts_json=prompts_path,
        out_dir=e30_out,
        only_ks=[10, 20],
        force=False,
    )
    tel2 = json.loads((e30_out / "synth_telemetry.json").read_text(encoding="utf-8"))["telemetry"]
    assert [e["k"] for e in tel2] == [10, 20]
    assert tel2[0]["id"] == "s10"
    assert tel2[1]["id"] == "s20"
    assert tel2[1]["wav"].endswith("020.wav")

    # CF synth telemetry: pair_id + side stamping + resume merge
    suite = W2.build_counterfactual_suite(SAMPLE_MINIMAL_PAIRS[:2], style="unicode")
    cf_out = tmp_path / "cf_resume"

    tel_cf1: list[dict[str, Any]] = []

    def _cf_synth_1(txt: str, s: int):
        tel_cf1.append({"raw_duration_s": 0.9, "trimmed_duration_s": 0.85, "seed": s})
        return _synth_harmonic_contour([(0.25, 180.0)], sr=16000), 16000

    W2.run_counterfactual_synth(suite[:1], out_dir=cf_out, synth_fn=_cf_synth_1, telemetry_out=tel_cf1)
    saved_cf1 = json.loads((cf_out / "synth_telemetry.json").read_text(encoding="utf-8"))["telemetry"]
    assert [(e["pair_id"], e["side"]) for e in saved_cf1] == [(suite[0]["id"], "orig"), (suite[0]["id"], "cf")]

    # Resume with both pairs: pair 0 is cached, pair 1 synthesized -> merged has 4 entries!
    tel_cf2: list[dict[str, Any]] = []

    def _cf_synth_2(txt: str, s: int):
        tel_cf2.append({"raw_duration_s": 1.1, "trimmed_duration_s": 1.05, "seed": s})
        return _synth_harmonic_contour([(0.25, 180.0)], sr=16000), 16000

    W2.run_counterfactual_synth(suite, out_dir=cf_out, synth_fn=_cf_synth_2, force=False, telemetry_out=tel_cf2)
    saved_cf2 = json.loads((cf_out / "synth_telemetry.json").read_text(encoding="utf-8"))["telemetry"]
    assert len(saved_cf2) == 4
    assert [(e["pair_id"], e["side"]) for e in saved_cf2] == [
        (suite[0]["id"], "orig"),
        (suite[0]["id"], "cf"),
        (suite[1]["id"], "orig"),
        (suite[1]["id"], "cf"),
    ]


def test_extract_checkpoint_weights_dirless_tar_and_numeric_basename_sort(tmp_path: Path):
    """Covers Bug 5: dir-less tars (no DIRTYPE members), numeric sort on Path(d).name
    (ignoring numbers in parent dir), and streaming atomic extraction."""
    import io

    tar_path = tmp_path / "dirless_backup.tar"
    payload_200 = b"W200" * 1024
    payload_1000 = b"W1000" * 1024
    with tarfile.open(str(tar_path), "w") as tar:
        # No DIRTYPE members at all; parent folder contains digits `run_2026_v9`!
        for name, data in [
            ("./run_2026_v9/checkpoint-1000/model.safetensors", payload_1000),
            ("./run_2026_v9/checkpoint-1000/config.json", b'{"step": 1000}'),
            ("./run_2026_v9/checkpoint-200/model.safetensors", payload_200),
            ("./run_2026_v9/checkpoint-200/config.json", b'{"step": 200}'),
            ("./run_2026_v9/checkpoint-200/optimizer.pt", b"skip-me"),
            ("./run_2026_v9/checkpoint-80/model.safetensors", b"W80"),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    out_dir = tmp_path / "dirless_out"
    res = W2.extract_checkpoint_weights_from_tar(tar_path, out_dir, checkpoint_name="non_latest")
    # Numeric sort on basename: 80 < 200 < 1000 -> non_latest must pick checkpoint-200!
    assert res["all_checkpoints"] == ["checkpoint-80", "checkpoint-200", "checkpoint-1000"]
    assert res["selected_checkpoint"] == "checkpoint-200"
    assert (out_dir / "checkpoint-200" / "model.safetensors").read_bytes() == payload_200
    assert (out_dir / "checkpoint-200" / "config.json").read_bytes() == b'{"step": 200}'
    assert not (out_dir / "checkpoint-200" / "optimizer.pt").exists()
    # No leftover .tmp files
    assert not list((out_dir / "checkpoint-200").glob("*.tmp*"))


def test_split_ref_sentence_cli_ref_txt_and_validation(tmp_path: Path):
    """Covers Bug 7: --ref-txt UTF-8 file works and omitting both --ref-text and --ref-txt fails."""
    sr = 16000
    loud = _synth_harmonic_contour([(1.0, 200.0)], sr=sr, amp=0.3)
    quiet = _synth_harmonic_contour([(1.0, 200.0)], sr=sr, amp=0.05)
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), np.concatenate([loud, quiet]), sr, subtype="PCM_16")

    ref_txt = tmp_path / "ref.txt"
    ref_txt.write_text("Sàá àdùàné yí yɛ̀ pápá páá. Mè kɔ́ɔ̀ àfúóm̀ ànɔ̀pá yí.\n", encoding="utf-8")

    out_wav = tmp_path / "sent1.wav"
    out_txt = tmp_path / "sent1.txt"
    rc = W2.main([
        "split-ref-sentence",
        "--ref-wav", str(ref_wav),
        "--ref-txt", str(ref_txt),
        "--out-wav", str(out_wav),
        "--out-txt", str(out_txt),
    ])
    assert rc == 0
    assert out_wav.is_file()
    assert out_txt.read_text(encoding="utf-8").strip() == "Sàá àdùàné yí yɛ̀ pápá páá."

    # Missing both --ref-text and --ref-txt -> SystemExit
    with pytest.raises(SystemExit):
        W2.main([
            "split-ref-sentence",
            "--ref-wav", str(ref_wav),
            "--out-wav", str(tmp_path / "x.wav"),
            "--out-txt", str(tmp_path / "x.txt"),
        ])


# ---------------------------------------------------------------------------
# 17. Option A Production Inference Guard Tests (short_floor_only & 1-sent ref)
# ---------------------------------------------------------------------------
def test_short_floor_only_duration_mode_and_telemetry(tmp_path: Path, monkeypatch):
    """Covers Option A short_floor_only clamping, long-prompt auto passthrough,
    default 2.2s floor, explicit 2.5s override, speed scaling, missing-ref fallback,
    invalid duration_mode ValueError, and telemetry keys on OmniVoice & VoxCPM2."""
    import types

    assert W2.SUPPORTED_DURATION_MODES == ("auto", "untoned_weight", "floor", "short_floor_only")
    assert W2.DEFAULT_SHORT_FLOOR_MIN_DURATION_S == 2.2
    assert W2.PRODUCTION_INFERENCE_DEFAULTS == {
        "duration_mode": "short_floor_only",
        "min_duration_s": 2.2,
        "auto_split_ref": True,
        "preprocess_prompt": True,
        "speed": 1.0,
    }

    # Invalid duration_mode, min_duration_s, and speed must raise ValueError immediately
    with pytest.raises(ValueError, match="Unsupported duration_mode"):
        W2._create_backbone_synthesizer(
            backbone="omnivoice",
            ckpt_dir=tmp_path / "ckpt",
            mode="full_sft",
            duration_mode="bogus_mode",
        )
    for bad_min_dur in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_duration_s must be finite and > 0"):
            W2._create_backbone_synthesizer(
                backbone="omnivoice",
                ckpt_dir=tmp_path / "ckpt",
                mode="full_sft",
                duration_mode="short_floor_only",
                min_duration_s=bad_min_dur,
            )
    for bad_speed in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="speed must be finite and > 0"):
            W2._create_backbone_synthesizer(
                backbone="omnivoice",
                ckpt_dir=tmp_path / "ckpt",
                mode="full_sft",
                duration_mode="short_floor_only",
                speed=bad_speed,
            )

    _install_fake_torch_module(monkeypatch)

    sr = 24000
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), _synth_harmonic_contour([(6.0, 180.0)], sr=sr), sr, subtype="PCM_16")
    # 50 untoned chars -> 6.0s ref (150 frames @ 25 Hz)
    ref_text = "Sàá àdùàné yí yɛ̀ pápá páá, nà mè kɔ́ɔ̀ àfúóm̀ ànɔ̀pá."
    ref_stripped_len = len(W2.strip_surface_tones(ref_text))

    # Short prompt: ~11 untoned chars -> est_s ~ (11/ref_len)*6.0 ~ 1.3s (< 2.2s)
    short_prompt = "Àmá tɔ\u0301 bɔ̀rɔ̀."
    # Mid prompt: ~24 untoned chars -> est_s ~ (24/ref_len)*6.0 ~ 2.9s (>= 2.2s at speed=1.0, < 2.2s at speed=2.0)
    mid_prompt = "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."
    # Long prompt: ~54 untoned chars -> est_s ~ (54/ref_len)*6.0 ~ 6.5s (>= 2.2s)
    long_prompt = "Sàá àdùàné yí yɛ̀ pápá páá, nà Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."

    captured_calls: list[dict[str, Any]] = []

    class _MockOmniVoice:
        sampling_rate = sr

        def __init__(self):
            self.text_tokenizer = _ByteLevelMockTokenizer()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def create_voice_clone_prompt(self, ref_audio, ref_text, preprocess_prompt=True):
            return types.SimpleNamespace(ref_audio_tokens=np.zeros((8, 150), dtype=np.int64))

        def generate(self, **kwargs):
            captured_calls.append(dict(kwargs))
            return _synth_harmonic_contour([(1.0, 180.0)], sr=sr)

    fake_ov_mod = types.ModuleType("omnivoice")
    fake_ov_utils = types.ModuleType("omnivoice.utils")
    fake_ov_utils.lang_map = types.SimpleNamespace(LANG_IDS=set())
    fake_ov_mod.OmniVoice = _MockOmniVoice
    monkeypatch.setitem(sys.modules, "omnivoice", fake_ov_mod)
    monkeypatch.setitem(sys.modules, "omnivoice.utils", fake_ov_utils)

    # 1. Default min_duration_s=None -> effective 2.2s; short clamped to 2.2s, long gets duration omitted
    tel_default: list[dict[str, Any]] = []
    synth_fn, cleanup = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_def",
        duration_mode="short_floor_only",
        min_duration_s=None,
        telemetry_out=tel_default,
    )
    try:
        synth_fn(short_prompt, 42)
        synth_fn(long_prompt, 43)
    finally:
        cleanup()

    est_short = (len(W2.strip_surface_tones(short_prompt)) / ref_stripped_len) * 6.0
    est_long = (len(W2.strip_surface_tones(long_prompt)) / ref_stripped_len) * 6.0
    assert est_short < 2.2
    assert est_long > 2.2

    assert captured_calls[0]["duration"] == pytest.approx(2.2)
    assert "duration" not in captured_calls[1]
    assert tel_default[0]["duration_mode"] == "short_floor_only"
    assert tel_default[0]["min_duration_s"] == pytest.approx(2.2)
    assert tel_default[0]["estimated_duration_s"] == pytest.approx(est_short, abs=1e-3)
    assert tel_default[0]["passed_duration_s"] == pytest.approx(2.2)

    assert tel_default[1]["duration_mode"] == "short_floor_only"
    assert tel_default[1]["min_duration_s"] == pytest.approx(2.2)
    assert tel_default[1]["estimated_duration_s"] == pytest.approx(est_long, abs=1e-3)
    assert tel_default[1]["passed_duration_s"] is None

    # 2. Explicit min_duration_s=2.5 override
    captured_calls.clear()
    tel_override: list[dict[str, Any]] = []
    synth_ov, cleanup_ov = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_ov",
        duration_mode="short_floor_only",
        min_duration_s=2.5,
        telemetry_out=tel_override,
    )
    try:
        synth_ov(short_prompt, 42)
    finally:
        cleanup_ov()
    assert captured_calls[0]["duration"] == pytest.approx(2.5)
    assert tel_override[0]["min_duration_s"] == pytest.approx(2.5)
    assert tel_override[0]["passed_duration_s"] == pytest.approx(2.5)

    # 3. Speed scaling: mid_prompt is >= 2.2s at speed=1.0, but < 2.2s at speed=2.0 -> clamped!
    est_mid_1x = (len(W2.strip_surface_tones(mid_prompt)) / ref_stripped_len) * 6.0
    assert est_mid_1x >= 2.2
    assert (est_mid_1x / 2.0) < 2.2

    captured_calls.clear()
    tel_spd: list[dict[str, Any]] = []
    synth_spd, cleanup_spd = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_spd",
        speed=2.0,
        duration_mode="short_floor_only",
        telemetry_out=tel_spd,
    )
    try:
        synth_spd(mid_prompt, 42)
    finally:
        cleanup_spd()
    assert captured_calls[0]["duration"] == pytest.approx(2.2)
    assert tel_spd[0]["estimated_duration_s"] == pytest.approx(est_mid_1x / 2.0, abs=1e-3)
    assert tel_spd[0]["passed_duration_s"] == pytest.approx(2.2)

    # 4. Missing ref fallback -> clean duration=None, no crash
    captured_calls.clear()
    tel_noref: list[dict[str, Any]] = []
    synth_nr, cleanup_nr = W2._create_backbone_synthesizer(
        backbone="omnivoice",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=None,
        ref_text=None,
        device="cpu",
        work_dir=tmp_path / "w_nr",
        duration_mode="short_floor_only",
        telemetry_out=tel_noref,
    )
    try:
        synth_nr(short_prompt, 42)
    finally:
        cleanup_nr()
    assert "duration" not in captured_calls[0]
    assert tel_noref[0]["passed_duration_s"] is None
    assert tel_noref[0]["estimated_duration_s"] is None
    assert tel_noref[0]["duration_mode"] == "short_floor_only"
    assert tel_noref[0]["min_duration_s"] == pytest.approx(2.2)

    # 5. VoxCPM2 telemetry includes new keys
    class _MockVoxCPM:
        def __init__(self, **kwargs):
            self.tokenizer = _ByteLevelMockTokenizer()
            self.tts_model = types.SimpleNamespace(sample_rate=sr)

        def generate(self, **kwargs):
            return _synth_harmonic_contour([(0.5, 180.0)], sr=sr)

    fake_vox_mod = types.ModuleType("voxcpm")
    fake_vox_mod.VoxCPM = _MockVoxCPM
    monkeypatch.setitem(sys.modules, "voxcpm", fake_vox_mod)

    tel_vox: list[dict[str, Any]] = []
    synth_v, cleanup_v = W2._create_backbone_synthesizer(
        backbone="voxcpm2",
        ckpt_dir=tmp_path / "ckpt",
        mode="full_sft",
        ref_wav=ref_wav,
        ref_text=ref_text,
        device="cpu",
        work_dir=tmp_path / "w_vox",
        duration_mode="short_floor_only",
        telemetry_out=tel_vox,
    )
    try:
        synth_v(short_prompt, 42)
    finally:
        cleanup_v()
    assert tel_vox[0]["duration_mode"] == "short_floor_only"
    assert tel_vox[0]["min_duration_s"] == pytest.approx(2.2)
    assert tel_vox[0]["estimated_duration_s"] is None


def test_ensure_single_sentence_ref_split_and_passthrough(tmp_path: Path):
    """Covers 2-sentence split, 1-sentence passthrough, and no-punctuation passthrough."""
    sr = 16000
    seg1 = _synth_harmonic_contour([(1.0, 200.0)], sr=sr, amp=0.30)
    pause = np.zeros(int(0.15 * sr), dtype=np.float32)
    seg2 = _synth_harmonic_contour([(1.0, 180.0)], sr=sr, amp=0.30)
    ref_wav = tmp_path / "ref_2sent.wav"
    sf.write(str(ref_wav), np.concatenate([seg1, pause, seg2]), sr, subtype="PCM_16")

    # 1. Two-sentence ref -> split into out_dir/ref_1sent.{wav,txt}
    split_dir = tmp_path / "split_out"
    res_split = W2.ensure_single_sentence_ref(
        ref_wav,
        "Sàá àdùàné yí yɛ̀ pápá páá. Mè kɔ́ɔ̀ àfúóm̀ ànɔ̀pá yí.",
        split_dir,
    )
    assert res_split["was_split"] is True
    assert res_split["ref_text"] == "Sàá àdùàné yí yɛ̀ pápá páá."
    assert Path(res_split["ref_wav"]) == split_dir / "ref_1sent.wav"
    assert (split_dir / "ref_1sent.wav").is_file()
    assert (split_dir / "ref_1sent.txt").read_text(encoding="utf-8").strip() == "Sàá àdùàné yí yɛ̀ pápá páá."
    assert res_split["split_info"] is not None
    assert res_split["split_info"]["sent_rest"] == "Mè kɔ́ɔ̀ àfúóm̀ ànɔ̀pá yí."

    # 2. Single-sentence ref (ends with '.') -> passthrough without writing split_dir
    no_split_dir = tmp_path / "no_split_1sent"
    res_1sent = W2.ensure_single_sentence_ref(
        ref_wav,
        "  Sàá àdùàné yí yɛ̀ pápá páá.  ",
        no_split_dir,
    )
    assert res_1sent["was_split"] is False
    assert res_1sent["ref_wav"] == str(ref_wav)
    assert res_1sent["ref_text"] == "Sàá àdùàné yí yɛ̀ pápá páá."
    assert res_1sent["split_info"] is None
    assert not no_split_dir.exists()

    # 3. No punctuation -> passthrough without raising
    no_punct_dir = tmp_path / "no_split_nopunct"
    res_nopunct = W2.ensure_single_sentence_ref(
        ref_wav,
        "Sàá àdùàné yí yɛ̀ pápá páá",
        no_punct_dir,
    )
    assert res_nopunct["was_split"] is False
    assert res_nopunct["ref_wav"] == str(ref_wav)
    assert res_nopunct["ref_text"] == "Sàá àdùàné yí yɛ̀ pápá páá"
    assert res_nopunct["split_info"] is None

    # 4. Single-sentence refs ending in '...' or '."' pass through without false-splitting
    for label, txt in (
        ("ellipsis", "Sàá àdùàné yí yɛ̀ pápá páá..."),
        ("quoted", 'Sàá àdùàné yí yɛ̀ pápá páá."'),
    ):
        edge_dir = tmp_path / f"no_split_{label}"
        res_edge = W2.ensure_single_sentence_ref(ref_wav, txt, edge_dir)
        assert res_edge["was_split"] is False
        assert res_edge["ref_wav"] == str(ref_wav)
        assert res_edge["ref_text"] == txt
        assert res_edge["split_info"] is None
        assert not edge_dir.exists()


def test_cli_production_defaults_precedence_and_auto_split_ref_wiring(tmp_path: Path, monkeypatch):
    """Tests CLI parsing, resolve_production_inference_args precedence,
    run_eval30_synth(..., auto_split_ref=True), and eval-kill-gate wiring."""
    ap = W2.build_parser()

    # Default without --production-defaults stays 100% unchanged: auto / None / False
    for argv in (
        ["synth-eval30", "--backbone", "omnivoice", "--ckpt-dir", "/ckpt", "--prompts-json", "/p.json", "--out-dir", "/o"],
        ["eval-kill-gate", "--backbone", "omnivoice", "--out-dir", "/o"],
    ):
        ns = ap.parse_args(argv)
        res = W2.resolve_production_inference_args(ns)
        assert res["duration_mode"] == "auto"
        assert res["min_duration_s"] is None
        assert res["auto_split_ref"] is False
        assert res["production_defaults"] is False

    # Explicit --duration-mode short_floor_only + --auto-split-ref without --production-defaults
    ns_exp = ap.parse_args([
        "synth-eval30", "--backbone", "omnivoice", "--ckpt-dir", "/ckpt",
        "--prompts-json", "/p.json", "--out-dir", "/o",
        "--duration-mode", "short_floor_only", "--auto-split-ref",
    ])
    res_exp = W2.resolve_production_inference_args(ns_exp)
    assert res_exp["duration_mode"] == "short_floor_only"
    assert res_exp["min_duration_s"] is None
    assert res_exp["auto_split_ref"] is True
    assert res_exp["production_defaults"] is False

    # --production-defaults alone -> short_floor_only / 2.2 / True
    ns_prod = ap.parse_args([
        "eval-kill-gate", "--backbone", "omnivoice", "--out-dir", "/o", "--production-defaults",
    ])
    res_prod = W2.resolve_production_inference_args(ns_prod)
    assert res_prod["duration_mode"] == "short_floor_only"
    assert res_prod["min_duration_s"] == pytest.approx(2.2)
    assert res_prod["auto_split_ref"] is True
    assert res_prod["production_defaults"] is True

    # --production-defaults --min-duration-s 2.5 keeps 2.5
    ns_ov_min = ap.parse_args([
        "synth-eval30", "--backbone", "omnivoice", "--ckpt-dir", "/ckpt",
        "--prompts-json", "/p.json", "--out-dir", "/o",
        "--production-defaults", "--min-duration-s", "2.5",
    ])
    res_ov_min = W2.resolve_production_inference_args(ns_ov_min)
    assert res_ov_min["duration_mode"] == "short_floor_only"
    assert res_ov_min["min_duration_s"] == pytest.approx(2.5)
    assert res_ov_min["auto_split_ref"] is True

    # --production-defaults --duration-mode auto keeps "auto"
    ns_ov_mode = ap.parse_args([
        "eval-kill-gate", "--backbone", "omnivoice", "--out-dir", "/o",
        "--production-defaults", "--duration-mode", "auto",
    ])
    res_ov_mode = W2.resolve_production_inference_args(ns_ov_mode)
    assert res_ov_mode["duration_mode"] == "auto"
    assert res_ov_mode["min_duration_s"] is None
    assert res_ov_mode["auto_split_ref"] is True

    # Explicit auto_split_ref=False (Python kwarg & CLI --no-auto-split-ref) overrides production_defaults=True
    res_py_nosplit = W2.resolve_production_inference_args(
        production_defaults=True,
        auto_split_ref=False,
    )
    assert res_py_nosplit["duration_mode"] == "short_floor_only"
    assert res_py_nosplit["min_duration_s"] == pytest.approx(2.2)
    assert res_py_nosplit["auto_split_ref"] is False

    ns_cli_nosplit = ap.parse_args([
        "synth-eval30", "--backbone", "omnivoice", "--ckpt-dir", "/ckpt",
        "--prompts-json", "/p.json", "--out-dir", "/o",
        "--production-defaults", "--no-auto-split-ref",
    ])
    res_cli_nosplit = W2.resolve_production_inference_args(ns_cli_nosplit)
    assert res_cli_nosplit["duration_mode"] == "short_floor_only"
    assert res_cli_nosplit["min_duration_s"] == pytest.approx(2.2)
    assert res_cli_nosplit["auto_split_ref"] is False

    # End-to-end run_eval30_synth(..., auto_split_ref=True) splits 2-sentence ref into out_dir/_ref_1sent
    sr = 16000
    ref_wav = tmp_path / "multi_ref.wav"
    sf.write(
        str(ref_wav),
        np.concatenate([
            _synth_harmonic_contour([(1.0, 200.0)], sr=sr, amp=0.3),
            np.zeros(int(0.1 * sr), dtype=np.float32),
            _synth_harmonic_contour([(1.0, 180.0)], sr=sr, amp=0.3),
        ]),
        sr,
        subtype="PCM_16",
    )
    two_sent_ref = "Sàá àdùàné yí yɛ̀ pápá páá. Mè kɔ́ɔ̀ àfúóm̀ ànɔ̀pá yí."
    prompts_path = tmp_path / "prompts.json"
    W2.write_json_atomic(prompts_path, {"records": [{"k": 1, "id": "s1", "toned_text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só."}]})

    captured_factory_kwargs: dict[str, Any] = {}

    def _fake_factory(**kwargs):
        captured_factory_kwargs.clear()
        captured_factory_kwargs.update(kwargs)
        return (lambda _txt, _s: (_synth_harmonic_contour([(0.25, 180.0)], sr=sr), sr)), (lambda: None)

    monkeypatch.setattr(W2, "_create_backbone_synthesizer", _fake_factory)

    out_eval30 = tmp_path / "eval30_prod"
    manifest = W2.run_eval30_synth(
        backbone="omnivoice",
        mode="full_sft",
        ckpt_dir="/ckpt",
        prompts_json=prompts_path,
        out_dir=out_eval30,
        ref_wav=ref_wav,
        ref_text=two_sent_ref,
        duration_mode="short_floor_only",
        min_duration_s=None,
        auto_split_ref=True,
    )
    assert manifest["auto_split_ref"] is True
    assert manifest["ref_was_split"] is True
    assert manifest["min_duration_s"] == pytest.approx(2.2)
    assert Path(captured_factory_kwargs["ref_wav"]) == out_eval30.resolve() / "_ref_1sent" / "ref_1sent.wav"
    assert captured_factory_kwargs["ref_text"] == "Sàá àdùàné yí yɛ̀ pápá páá."
    assert captured_factory_kwargs["duration_mode"] == "short_floor_only"
    assert captured_factory_kwargs["min_duration_s"] is None

    # CLI eval-kill-gate --phase synth --production-defaults wires both short_floor_only & _ref_1sent
    suite = W2.build_counterfactual_suite(SAMPLE_MINIMAL_PAIRS[:1], style="unicode")
    cf_prompts_path = tmp_path / "cf_prompts.json"
    W2.write_json_atomic(cf_prompts_path, {"pairs": suite})
    out_kg = tmp_path / "kg_prod"
    rc = W2.main([
        "eval-kill-gate",
        "--backbone", "omnivoice",
        "--phase", "synth",
        "--ckpt-dir", "/ckpt",
        "--counterfactual-prompts", str(cf_prompts_path),
        "--out-dir", str(out_kg),
        "--ref-wav", str(ref_wav),
        "--ref-text", two_sent_ref,
        "--production-defaults",
    ])
    assert rc == 0
    assert Path(captured_factory_kwargs["ref_wav"]) == out_kg.resolve() / "_ref_1sent" / "ref_1sent.wav"
    assert captured_factory_kwargs["ref_text"] == "Sàá àdùàné yí yɛ̀ pápá páá."
    assert captured_factory_kwargs["duration_mode"] == "short_floor_only"
    assert captured_factory_kwargs["min_duration_s"] == pytest.approx(2.2)


# ---------------------------------------------------------------------------
# 18. Step 2.3 v2 Exposure-Bias TTS Retrain Helpers & CLI Tests
# ---------------------------------------------------------------------------
def _make_dummy_token_shards(
    tokens_dir: Path,
    *,
    train_shards: dict[str, list[dict[str, Any]]],
    dev_shards: dict[str, list[dict[str, Any]]],
) -> dict[str, bytes]:
    """Create a synthetic cached Higgs token shard tree and return original file bytes."""
    original_bytes: dict[str, bytes] = {}
    for split, shards in (("train", train_shards), ("dev", dev_shards)):
        split_dir = tokens_dir / split
        aud_dir = split_dir / "audios"
        txt_dir = split_dir / "txts"
        aud_dir.mkdir(parents=True, exist_ok=True)
        txt_dir.mkdir(parents=True, exist_ok=True)
        lst_lines: list[str] = []
        for idx, shard_name in enumerate(sorted(shards.keys())):
            rows = shards[shard_name]
            tar_name = shard_name.replace(".jsonl", ".tar")
            tar_path = aud_dir / tar_name
            with tarfile.open(tar_path, "w") as tf:
                pass
            jsonl_path = txt_dir / shard_name
            W2.write_jsonl_atomic(jsonl_path, rows)
            # Simulate stale Colab paths in data.lst to prove basename resolution under audios/ & txts/
            lst_lines.append(
                f"/stale/colab/{split}/audios/{tar_name} /stale/colab/{split}/txts/{shard_name} {len(rows)} {3.5 * len(rows):.2f}"
            )
            original_bytes[str(tar_path)] = tar_path.read_bytes()
            original_bytes[str(jsonl_path)] = jsonl_path.read_bytes()
        lst_path = split_dir / "data.lst"
        W2.write_text_atomic(lst_path, "\n".join(lst_lines) + "\n")
        original_bytes[str(lst_path)] = lst_path.read_bytes()
    return original_bytes


def test_export_token_shard_untoned_rows_and_cli(tmp_path: Path, capsys):
    tokens_dir = tmp_path / "tokens"
    # Create shards intentionally in non-sorted key order to verify deterministic sorting
    train_shards = {
        "shard-000001.jsonl": [
            {"id": "tr_3", "text": "Kófí dá\uA71Cǹ nó sì bèpɔ́ nó só.", "duration": 2.1},
            {"id": "tr_4", "text": "pa:Hpa:H", "duration": 1.2},  # duplicate untoned with dev_2
        ],
        "shard-000000.jsonl": [
            {"id": "tr_1", "text": "Sàá àdùàné yí yɛ̀ pápá páá.", "duration": 2.4},
            {"id": "tr_2", "text": "da:!Hn", "duration": 1.5},
        ],
    }
    dev_shards = {
        "shard-000000.jsonl": [
            {"id": "dv_1", "text": "Àmá tɔ\u0301 bɔ̀rɔ̀déɛ̀ wɔ\u0300 dwá só.", "duration": 2.8},
            {"id": "dv_2", "text": "pàpá", "duration": 1.0},  # same untoned "papa" as tr_4
        ],
    }
    _make_dummy_token_shards(tokens_dir, train_shards=train_shards, dev_shards=dev_shards)

    out_jsonl = tmp_path / "untoned_rows.jsonl"
    res = W2.export_token_shard_untoned_rows(tokens_dir, out_jsonl)
    assert res["out_jsonl"] == str(out_jsonl.resolve())
    assert res["n_train"] == 4
    assert res["n_dev"] == 2
    assert res["n_total"] == 6
    assert res["n_unique_texts"] == 5  # tr_4 and dv_2 both strip to "papa"

    exported = W2.load_jsonl(out_jsonl)
    assert [(r["split"], r["shard"], r["id"]) for r in exported] == [
        ("train", "shard-000000.jsonl", "tr_1"),
        ("train", "shard-000000.jsonl", "tr_2"),
        ("train", "shard-000001.jsonl", "tr_3"),
        ("train", "shard-000001.jsonl", "tr_4"),
        ("dev", "shard-000000.jsonl", "dv_1"),
        ("dev", "shard-000000.jsonl", "dv_2"),
    ]
    assert exported[0]["untoned_text"] == "Saa aduane yi yɛ papa paa."
    assert exported[1]["untoned_text"] == "dan"
    assert exported[2]["untoned_text"] == "Kofi dan no si bepɔ no so."
    assert exported[3]["untoned_text"] == "papa"
    assert exported[5]["untoned_text"] == "papa"
    assert all(set(r.keys()) == {"id", "split", "shard", "untoned_text"} for r in exported)

    # CLI roundtrip
    cli_out = tmp_path / "cli_untoned.jsonl"
    rc = W2.main(["export-shard-texts", "--tokens-dir", str(tokens_dir), "--out-jsonl", str(cli_out)])
    assert rc == 0
    cli_stdout = json.loads(capsys.readouterr().out)
    assert cli_stdout["n_total"] == 6
    assert cli_stdout["n_unique_texts"] == 5
    assert cli_out.is_file()

    # Error cases: missing dir, missing id, missing text
    with pytest.raises(FileNotFoundError):
        W2.export_token_shard_untoned_rows(tmp_path / "nonexistent", tmp_path / "x.jsonl")

    bad_dir = tmp_path / "bad_tokens"
    (bad_dir / "train" / "txts").mkdir(parents=True)
    (bad_dir / "dev" / "txts").mkdir(parents=True)
    W2.write_jsonl_atomic(bad_dir / "train" / "txts" / "shard-000000.jsonl", [{"text": "pápá"}])
    W2.write_jsonl_atomic(bad_dir / "dev" / "txts" / "shard-000000.jsonl", [{"id": "d1", "text": "pápá"}])
    with pytest.raises(ValueError, match="missing 'id'"):
        W2.export_token_shard_untoned_rows(bad_dir, tmp_path / "bad.jsonl")


def test_rewrite_token_shards_for_exposure_happy_path_der_immutability_and_cli(tmp_path: Path, capsys):
    tokens_dir = tmp_path / "tokens_exp"
    # Construct known exact TBU tones:
    # tr_1: "papa" -> oracle orig H.!H (1 downstep -> oracle_2cl H.H), v3 = H.L -> 1 error (H->L) / 2 TBUs
    # tr_2: "kɔkɔɔ" -> oracle orig L.L.H (ascii), v3 = L.H.H -> 1 error (L->H) / 3 TBUs
    # tr_3: "dáꜜn" -> oracle orig !H (1 downstep -> oracle_2cl H on 'a', plus nasal? Let's use "Kofi dan" with strict tones)
    tr1_orig = W2.apply_surface_tones("papa", ["H", "!H"], style="unicode", strict=True)
    tr2_orig = W2.apply_surface_tones("kɔkɔɔ", ["L", "L", "H"], style="ascii", strict=True)
    tr3_orig = W2.apply_surface_tones("Kofi dan", ["H", "H", "!H", "L"], style="unicode", strict=True)
    dv1_orig = W2.apply_surface_tones("papa", ["L", "H"], style="unicode", strict=True)

    train_shards = {
        "shard-000000.jsonl": [
            {"id": "tr_1", "text": tr1_orig, "language_id": "twi-asante", "duration": 1.8, "extra_meta": {"a": 1}},
            {"id": "tr_2", "text": tr2_orig, "language_id": "twi-asante", "duration": 2.2},
        ],
        "shard-000001.jsonl": [
            {"id": "tr_3", "text": tr3_orig, "language_id": "twi-asante", "duration": 2.9},
        ],
    }
    dev_shards = {
        "shard-000000.jsonl": [
            {"id": "dv_1", "text": dv1_orig, "language_id": "twi-asante", "duration": 1.5},
        ],
    }
    orig_bytes = _make_dummy_token_shards(tokens_dir, train_shards=train_shards, dev_shards=dev_shards)

    # Predictions: exercise id lookup, normalized untoned_text fallback, and all 4 toned key aliases
    v3_preds = [
        {
            "id": "tr_1",
            "toned_text": W2.apply_surface_tones("papa", ["H", "L"], style="unicode", strict=True),
        },
        {
            "id": "tr_2",
            "toned_ascii": W2.apply_surface_tones("kɔkɔɔ", ["L", "H", "H"], style="ascii", strict=True),
        },
        {
            # Different id -> tests fallback lookup by normalized untoned_text + toned_unicode key
            "id": "renamed_tr_3",
            "untoned_text": "  kofi   dan ",
            "toned_unicode": W2.apply_surface_tones("Kofi dan", ["H", "H", "H", "L"], style="unicode", strict=True),
        },
        {
            "id": "dv_1",
            "text": W2.apply_surface_tones("papa", ["L", "H"], style="unicode", strict=True),
        },
    ]
    v3_jsonl = tmp_path / "v3_preds.jsonl"
    W2.write_jsonl_atomic(v3_jsonl, v3_preds)

    # Two Step 2.1 metadata JSONLs for speaker DER breakdown
    meta1 = tmp_path / "step21_train.jsonl"
    meta2 = tmp_path / "step21_val.jsonl"
    W2.write_jsonl_atomic(meta1, [{"id": "tr_1", "speaker_id": "spk_A"}, {"id": "tr_2", "speaker_id": "spk_A"}, {"id": "tr_3", "speaker_id": "spk_B"}])
    W2.write_jsonl_atomic(meta2, [{"id": "dv_1", "speaker": "spk_C"}])

    stats = W2.rewrite_token_shards_for_exposure(
        tokens_dir=tokens_dir,
        v3_predictions_jsonl=v3_jsonl,
        tone_style="unicode",
        step21_meta_jsonls=[meta1, meta2],
    )

    # 1. Original txts/, audios/, and data.lst MUST be 100% untouched byte-for-byte
    for path_str, expected_data in orig_bytes.items():
        assert Path(path_str).read_bytes() == expected_data

    # 2. Verify new shard JSONLs preserve exact row order, all non-text fields, zero downstep, valid tones
    tr0_ora = W2.load_jsonl(tokens_dir / "train" / "txts_oracle_2cl" / "shard-000000.jsonl")
    tr0_v3 = W2.load_jsonl(tokens_dir / "train" / "txts_v3_2cl" / "shard-000000.jsonl")
    assert [r["id"] for r in tr0_ora] == ["tr_1", "tr_2"]
    assert [r["id"] for r in tr0_v3] == ["tr_1", "tr_2"]
    assert tr0_ora[0]["extra_meta"] == {"a": 1}
    assert tr0_v3[0]["extra_meta"] == {"a": 1}
    assert tr0_ora[0]["duration"] == 1.8
    assert W2.DOWNSTEP_SIGN not in tr0_ora[0]["text"]
    assert ":!H" not in tr0_ora[0]["text"]
    assert W2.extract_surface_tones(tr0_ora[0]["text"])["tbu_tones"] == ["H", "H"]
    assert W2.extract_surface_tones(tr0_v3[0]["text"])["tbu_tones"] == ["H", "L"]
    # tr_2 was ascii in input -> converted to unicode in both oracle_2cl & v3_2cl
    assert W2.extract_surface_tones(tr0_ora[1]["text"])["detected_style"] == "unicode"
    assert W2.extract_surface_tones(tr0_v3[1]["text"])["detected_style"] == "unicode"

    # 3. Verify data_*.lst point to existing audios/shard-*.tar without duplicating .tar files
    assert sorted(p.name for p in (tokens_dir / "train" / "audios").glob("*.tar")) == [
        "shard-000000.tar",
        "shard-000001.tar",
    ]
    lst_v3 = (tokens_dir / "train" / "data_v3_2cl.lst").read_text(encoding="utf-8").strip().splitlines()
    assert len(lst_v3) == 2
    p0_tar, p0_jsonl, p0_cnt, p0_secs = lst_v3[0].split()
    assert Path(p0_tar) == (tokens_dir / "train" / "audios" / "shard-000000.tar").resolve()
    assert Path(p0_jsonl) == (tokens_dir / "train" / "txts_v3_2cl" / "shard-000000.jsonl").resolve()
    assert int(p0_cnt) == 2
    assert float(p0_secs) == pytest.approx(7.0)

    # 4. Verify OmniVoice data_config_mix50.json & data_config_v3_only.json schemas
    mix50 = json.loads((tokens_dir / "data_config_mix50.json").read_text(encoding="utf-8"))
    v3_only = json.loads((tokens_dir / "data_config_v3_only.json").read_text(encoding="utf-8"))
    assert mix50 == {
        "train": [
            {
                "manifest_path": [
                    (tokens_dir / "train" / "data_v3_2cl.lst").resolve().as_posix(),
                    (tokens_dir / "train" / "data_oracle_2cl.lst").resolve().as_posix(),
                ],
                "repeat": 1,
            }
        ],
        "dev": [
            {
                "manifest_path": [(tokens_dir / "dev" / "data_v3_2cl.lst").resolve().as_posix()],
                "repeat": 1,
            }
        ],
    }
    assert v3_only == {
        "train": [
            {
                "manifest_path": [(tokens_dir / "train" / "data_v3_2cl.lst").resolve().as_posix()],
                "repeat": 1,
            }
        ],
        "dev": [
            {
                "manifest_path": [(tokens_dir / "dev" / "data_v3_2cl.lst").resolve().as_posix()],
                "repeat": 1,
            }
        ],
    }

    # 5. Verify exact DER & downstep stats overall, per split, and per speaker
    # TBUs: tr_1 (2, 1 err H->L, 1 ds), tr_2 (3, 1 err L->H, 0 ds), tr_3 (4, 0 err, 1 ds), dv_1 (2, 0 err, 0 ds)
    # Total: 11 TBUs, 2 errors -> DER = 2/11; 2 exact matches / 4 rows = 0.5; 2 ds stripped
    assert stats["matching"]["n_matched_by_id"] == 3
    assert stats["matching"]["n_matched_by_text"] == 1
    assert stats["overall"]["n_rows"] == 4
    assert stats["overall"]["n_tbus"] == 11
    assert stats["overall"]["n_tbu_errors"] == 2
    assert stats["overall"]["der_2class"] == pytest.approx(2.0 / 11.0, abs=1e-5)
    assert stats["overall"]["exact_utt_match_rate"] == pytest.approx(0.5)
    assert stats["overall"]["oracle_downstep_tbus_stripped"] == 2
    assert stats["overall"]["h_to_l_flips"] == 1
    assert stats["overall"]["l_to_h_flips"] == 1
    assert stats["by_split"]["train"]["n_tbu_errors"] == 2
    assert stats["by_split"]["dev"]["der_2class"] == 0.0
    assert stats["by_speaker"]["spk_A"]["n_tbus"] == 5
    assert stats["by_speaker"]["spk_A"]["n_tbu_errors"] == 2
    assert stats["by_speaker"]["spk_B"]["oracle_downstep_tbus_stripped"] == 1
    assert stats["by_speaker"]["spk_C"]["der_2class"] == 0.0
    assert (tokens_dir / "exposure_tagging_stats.json").is_file()

    # 6. CLI roundtrip with --tone-style ascii, repeatable --step21-meta-jsonl, and custom --out-stats-json
    custom_stats = tmp_path / "custom_stats.json"
    rc = W2.main(
        [
            "rewrite-token-shards",
            "--tokens-dir",
            str(tokens_dir),
            "--v3-predictions-jsonl",
            str(v3_jsonl),
            "--tone-style",
            "ascii",
            "--step21-meta-jsonl",
            str(meta1),
            "--step21-meta-jsonl",
            str(meta2),
            "--out-stats-json",
            str(custom_stats),
        ]
    )
    assert rc == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["tone_style"] == "ascii"
    assert custom_stats.is_file()
    tr0_v3_ascii = W2.load_jsonl(tokens_dir / "train" / "txts_v3_2cl" / "shard-000000.jsonl")
    assert W2.extract_surface_tones(tr0_v3_ascii[0]["text"])["detected_style"] == "ascii"


def test_rewrite_token_shards_for_exposure_error_cases(tmp_path: Path):
    def _build_base(sub: str) -> Path:
        td = tmp_path / sub
        _make_dummy_token_shards(
            td,
            train_shards={"shard-000000.jsonl": [{"id": "tr_1", "text": "pápá"}]},
            dev_shards={"shard-000000.jsonl": [{"id": "dv_1", "text": "kɔ̀kɔ̀ɔ́"}]},
        )
        return td

    # 1. Missing v3 prediction -> fail fast
    td1 = _build_base("err_missing_pred")
    p1 = tmp_path / "pred_missing.jsonl"
    W2.write_jsonl_atomic(p1, [{"id": "tr_1", "toned_text": "pápá"}])  # dv_1 missing!
    with pytest.raises(W2.ToneConsistencyError, match="missing v3 prediction"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td1, v3_predictions_jsonl=p1)

    # 2. Base text mismatch -> ToneConsistencyError
    td2 = _build_base("err_base_mismatch")
    p2 = tmp_path / "pred_mismatch.jsonl"
    W2.write_jsonl_atomic(
        p2,
        [{"id": "tr_1", "toned_text": "pápáá"}, {"id": "dv_1", "toned_text": "kɔ̀kɔ̀ɔ́"}],
    )
    with pytest.raises(W2.ToneConsistencyError, match="base text mismatch"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td2, v3_predictions_jsonl=p2)

    # 3. Untoned v3 prediction -> ToneConsistencyError
    td3 = _build_base("err_untoned")
    p3 = tmp_path / "pred_untoned.jsonl"
    W2.write_jsonl_atomic(
        p3,
        [{"id": "tr_1", "toned_text": "papa"}, {"id": "dv_1", "toned_text": "kɔ̀kɔ̀ɔ́"}],
    )
    with pytest.raises(W2.ToneConsistencyError, match="untoned"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td3, v3_predictions_jsonl=p3)

    # 4. Downstep marker in v3 prediction (unicode ꜜ and ascii :!H) -> ToneConsistencyError
    td4 = _build_base("err_downstep_uni")
    p4 = tmp_path / "pred_ds_uni.jsonl"
    W2.write_jsonl_atomic(
        p4,
        [{"id": "tr_1", "toned_text": f"pá{W2.DOWNSTEP_SIGN}pá"}, {"id": "dv_1", "toned_text": "kɔ̀kɔ̀ɔ́"}],
    )
    with pytest.raises(W2.ToneConsistencyError, match="downstep marker"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td4, v3_predictions_jsonl=p4)

    td5 = _build_base("err_downstep_asc")
    p5 = tmp_path / "pred_ds_asc.jsonl"
    W2.write_jsonl_atomic(
        p5,
        [{"id": "tr_1", "toned_text": "pa:Hpa:!H"}, {"id": "dv_1", "toned_text": "kɔ:Lkɔ:Lɔ:H"}],
    )
    with pytest.raises(W2.ToneConsistencyError, match="downstep marker"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td5, v3_predictions_jsonl=p5)

    # 5. Missing audio tar referenced in data.lst -> FileNotFoundError
    td6 = _build_base("err_missing_tar")
    (td6 / "train" / "audios" / "shard-000000.tar").unlink()
    p6 = tmp_path / "pred_ok.jsonl"
    W2.write_jsonl_atomic(p6, [{"id": "tr_1", "toned_text": "pápá"}, {"id": "dv_1", "toned_text": "kɔ̀kɔ̀ɔ́"}])
    with pytest.raises(FileNotFoundError, match="Missing train audio shard tar"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td6, v3_predictions_jsonl=p6)

    # 6. Missing text jsonl referenced in data.lst -> FileNotFoundError
    td7 = _build_base("err_missing_jsonl")
    (td7 / "dev" / "txts" / "shard-000000.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="Missing dev text shard jsonl"):
        W2.rewrite_token_shards_for_exposure(tokens_dir=td7, v3_predictions_jsonl=p6)


def _write_exposure_eval30_fixture(
    root: Path,
    *,
    bacc: float,
    unit_r: float,
    cer_pct: float,
    hnr_db: float,
    glitch: float,
    t4_pass: int,
    per_clip_ev2: list[dict[str, Any]],
    per_clip_asr: list[dict[str, Any]],
    wav_ks: list[int] | None = None,
) -> None:
    (root / "eval_v2").mkdir(parents=True, exist_ok=True)
    (root / "legacy_gate").mkdir(parents=True, exist_ok=True)
    W2.write_json_atomic(
        root / "eval_v2" / "eval_v2_summary.json",
        {
            "schema_version": "stage3_eval_v2.1",
            "overall": {
                "n_ok": len(per_clip_ev2),
                "expected_n": 30,
                "tone_bacc_2class_mean": bacc,
                "unit_r_mean": unit_r,
                "frame_r_mean": 0.54,
                "hnr_db_mean": hnr_db,
                "pitch_glitch_rate_mean": glitch,
            },
            "tier4_guardrail": {
                "on_means": {"tier4_pass_count": t4_pass, "tier4_total_checks": 6},
                "clip_all_pass_rate": 0.60,
            },
        },
    )
    ev2_fields = ["k", "id", "tone_bacc_2class", "unit_r", "frame_r", "hnr_db", "pitch_glitch_rate", "tier4_pass_count", "error"]
    with open(root / "eval_v2" / "eval_v2_per_clip.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ev2_fields)
        w.writeheader()
        for r in per_clip_ev2:
            w.writerow(r)

    W2.write_json_atomic(
        root / "legacy_gate" / "asr_griot_summary.json",
        {"cer_pct": cer_pct, "n_scored": len(per_clip_asr)},
    )
    asr_fields = ["k", "id", "ref", "ref_n", "hyp", "hyp_n", "cer_pct", "wer_pct", "audio_secs", "error"]
    with open(root / "legacy_gate" / "asr_griot_per_clip.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=asr_fields)
        w.writeheader()
        for r in per_clip_asr:
            w.writerow(r)

    if wav_ks:
        (root / "wavs").mkdir(parents=True, exist_ok=True)
        sig = _synth_harmonic_contour([(0.2, 175.0)], sr=24000)
        for k in wav_ks:
            sf.write(str(root / "wavs" / f"{k:03d}.wav"), sig, 24000, subtype="PCM_16")


def test_summarize_exposure_v2_baselines_gates_k106_winner_ear_bundle_and_cli(tmp_path: Path, capsys):
    # 1. Verify locked baselines & gate defaults
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["wave1_sft_untoned"]["tone_bacc_2class"] == pytest.approx(0.6818)
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["wave1_sft_untoned"]["unit_r"] == pytest.approx(0.4004)
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["wave1_sft_untoned"]["cer_pct"] == pytest.approx(9.27)
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["probe_oracle_a4"]["tone_bacc_2class"] == pytest.approx(0.7245)
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["probe_oracle_a4"]["unit_r"] == pytest.approx(0.5120)
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["probe_oracle_a4"]["cer_pct"] == pytest.approx(11.41)
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["probe_oracle_a4"]["opening_drops"] == 1
    assert W2.EXPOSURE_V2_LOCKED_BASELINES["probe_oracle_a4"]["tier4_on_means_pass"] == 6
    pre = W2.EXPOSURE_V2_LOCKED_BASELINES["pre_retrain_v3_2cl"]
    assert pre["tone_bacc_2class"] == pytest.approx(0.6807)
    assert pre["tone_bacc_2class_excl_k106"] == pytest.approx(0.6958)
    assert pre["unit_r"] == pytest.approx(0.3955)
    assert pre["unit_r_excl_k106"] == pytest.approx(0.4162)
    assert pre["cer_pct"] == pytest.approx(11.14)
    assert W2.EXPOSURE_V2_GATE_DEFAULTS["min_tone_bacc_2class"] == pytest.approx(0.700)
    assert W2.EXPOSURE_V2_GATE_DEFAULTS["stretch_tone_bacc_2class"] == pytest.approx(0.720)
    assert W2.EXPOSURE_V2_GATE_DEFAULTS["min_unit_r"] == pytest.approx(0.450)
    assert W2.EXPOSURE_V2_GATE_DEFAULTS["max_cer_pct"] == pytest.approx(12.5)
    assert W2.EXPOSURE_V2_GATE_DEFAULTS["max_opening_drops"] == 2

    # 2. Build Arm A (passes primary + stretch + CF-40) and Arm B (passes Eval-30 primary, fails CF-40 p >= 0.05)
    arm_a_dir = tmp_path / "arm_a_mix50_from_45k"
    long_ref = "saa aduane yi yɛ papa paa na me kɔɔ afuom"
    _write_exposure_eval30_fixture(
        arm_a_dir / "eval30_v3_2cl",
        bacc=0.7250,
        unit_r=0.4900,
        cer_pct=10.80,
        hnr_db=15.4,
        glitch=0.0021,
        t4_pass=5,
        per_clip_ev2=[
            {"k": 100, "id": "s100", "tone_bacc_2class": 0.76, "unit_r": 0.54, "frame_r": 0.60, "hnr_db": 16.0, "pitch_glitch_rate": 0.002, "tier4_pass_count": 6, "error": ""},
            {"k": 106, "id": "s106", "tone_bacc_2class": 0.64, "unit_r": 0.36, "frame_r": 0.42, "hnr_db": 14.2, "pitch_glitch_rate": 0.003, "tier4_pass_count": 5, "error": ""},
            {"k": 182, "id": "s182", "tone_bacc_2class": 0.78, "unit_r": 0.56, "frame_r": 0.62, "hnr_db": 16.0, "pitch_glitch_rate": 0.001, "tier4_pass_count": 6, "error": ""},
        ],
        per_clip_asr=[
            {"k": 100, "id": "s100", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 4.0, "wer_pct": 8.0, "audio_secs": 3.1, "error": ""},
            # k=106 with empty hyp -> counts as opening_dropped=True!
            {"k": 106, "id": "s106", "ref": long_ref, "ref_n": long_ref, "hyp": "", "hyp_n": "", "cer_pct": 80.0, "wer_pct": 100.0, "audio_secs": 0.9, "error": ""},
            {"k": 182, "id": "s182", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 6.0, "wer_pct": 10.0, "audio_secs": 2.9, "error": ""},
        ],
        wav_ks=[182, 124, 11, 106, 100, 172],
    )
    _write_exposure_eval30_fixture(
        arm_a_dir / "eval30_oracle_2cl",
        bacc=0.7380,
        unit_r=0.5210,
        cer_pct=10.50,
        hnr_db=15.8,
        glitch=0.0019,
        t4_pass=6,
        per_clip_ev2=[
            {"k": 100, "id": "s100", "tone_bacc_2class": 0.74, "unit_r": 0.52, "frame_r": 0.58, "hnr_db": 15.8, "pitch_glitch_rate": 0.0019, "tier4_pass_count": 6, "error": ""},
        ],
        per_clip_asr=[
            {"k": 100, "id": "s100", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 5.0, "wer_pct": 9.0, "audio_secs": 3.0, "error": ""},
        ],
        wav_ks=[106, 182],
    )
    (arm_a_dir / "cf40" / "counterfactual_wavs").mkdir(parents=True)
    W2.write_json_atomic(
        arm_a_dir / "cf40" / "kill_gate_23_report.json",
        {
            "counterfactual": {
                "n_pairs_valid": 39,
                "n_pairs_total": 40,
                "mean_signed_delta_f0_st": 2.35,
                "median_signed_delta_f0_st": 2.20,
                "flip_accuracy": 0.875,
                "p_value": 0.0005,
                "mean_abs_carrier_delta_st": 0.31,
                "counterfactual_pass": True,
            }
        },
    )
    cf_sig = _synth_harmonic_contour([(0.2, 170.0)], sr=24000)
    sf.write(str(arm_a_dir / "cf40" / "counterfactual_wavs" / "mp_01_orig.wav"), cf_sig, 24000, subtype="PCM_16")
    sf.write(str(arm_a_dir / "cf40" / "counterfactual_wavs" / "mp_01_cf.wav"), cf_sig, 24000, subtype="PCM_16")

    arm_b_dir = tmp_path / "arm_b_v3_adapt_from_ckpt1000"
    _write_exposure_eval30_fixture(
        arm_b_dir / "eval30_v3_2cl",
        bacc=0.7080,
        unit_r=0.4620,
        cer_pct=11.50,
        hnr_db=14.8,
        glitch=0.0032,
        t4_pass=5,
        per_clip_ev2=[
            {"k": 100, "id": "s100", "tone_bacc_2class": 0.71, "unit_r": 0.46, "frame_r": 0.50, "hnr_db": 14.8, "pitch_glitch_rate": 0.0032, "tier4_pass_count": 5, "error": ""},
        ],
        per_clip_asr=[
            {"k": 100, "id": "s100", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 11.5, "wer_pct": 22.0, "audio_secs": 3.0, "error": ""},
        ],
    )
    (arm_b_dir / "cf40").mkdir(parents=True)
    # p_value == 0.05 must FAIL strict `p < 0.05`
    W2.write_json_atomic(
        arm_b_dir / "cf40" / "kill_gate_23_report.json",
        {
            "counterfactual": {
                "n_pairs_valid": 38,
                "n_pairs_total": 40,
                "mean_signed_delta_f0_st": 1.80,
                "flip_accuracy": 0.78,
                "p_value": 0.05,
                "counterfactual_pass": False,
            }
        },
    )

    tagging_stats_path = tmp_path / "exposure_tagging_stats.json"
    W2.write_json_atomic(
        tagging_stats_path,
        {"overall": {"n_rows": 5000, "n_tbus": 60000, "der_2class": 0.0912, "oracle_downstep_tbus_stripped": 420}},
    )
    cu_ledger_path = tmp_path / "cu_ledger.json"
    W2.write_json_atomic(
        cu_ledger_path,
        {"cu_cap": 15.0, "sessions": [{"id": "s1", "cu": 4.25}, {"id": "s2", "cu": 3.10}]},
    )

    arms_spec = [
        {"name": "arm_b_v3_adapt_from_ckpt1000", "out_dir": str(arm_b_dir)},
        {"name": "arm_a_mix50_from_45k", "out_dir": str(arm_a_dir)},
        {"name": "arm_c_skipped", "out_dir": str(tmp_path / "arm_c_empty"), "status": "skipped"},
    ]
    arms_json = tmp_path / "arms.json"
    W2.write_json_atomic(arms_json, {"arms": arms_spec})

    out_dir = tmp_path / "exp_v2_out"
    ear_dir = tmp_path / "ear_out"
    rc = W2.main(
        [
            "summarize-exposure-v2",
            "--arms-json",
            str(arms_json),
            "--out-dir",
            str(out_dir),
            "--tagging-stats-json",
            str(tagging_stats_path),
            "--cu-ledger-json",
            str(cu_ledger_path),
            "--ear-test-out-dir",
            str(ear_dir),
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["winner_arm"] == "arm_a_mix50_from_45k"
    assert cli_out["verdict"] == "PASS_STRETCH"

    summary = json.loads((out_dir / "exposure_v2_summary.json").read_text(encoding="utf-8"))
    md = (out_dir / "exposure_v2_summary.md").read_text(encoding="utf-8")
    assert summary["winner_arm"] == "arm_a_mix50_from_45k"
    assert summary["verdict"] == "PASS_STRETCH"
    assert summary["ranked_completed_arms"] == ["arm_a_mix50_from_45k", "arm_b_v3_adapt_from_ckpt1000"]
    assert summary["cu_ledger"]["total_cu"] == pytest.approx(7.35)
    assert summary["tagging_stats"]["overall"]["der_2class"] == pytest.approx(0.0912)

    by_name = {a["name"]: a for a in summary["arms"]}
    a_arm = by_name["arm_a_mix50_from_45k"]
    assert a_arm["completed"] is True
    assert a_arm["gates"]["overall_gate_pass"] is True
    assert a_arm["gates"]["pass_tone_bacc_2class_stretch"] is True
    assert a_arm["eval30_v3_2cl"]["opening_drops"] == 1
    assert a_arm["eval30_v3_2cl"]["opening_drop_ks"] == [106]
    # excl_k106 averages k=100 (0.76, 0.54) and k=182 (0.78, 0.56) -> (0.77, 0.55)
    assert a_arm["eval30_v3_2cl"]["excl_k106"]["tone_bacc_2class"] == pytest.approx(0.77)
    assert a_arm["eval30_v3_2cl"]["excl_k106"]["unit_r"] == pytest.approx(0.55)
    assert a_arm["eval30_v3_2cl"]["excl_k106"]["cer_pct_mean_clip"] == pytest.approx(5.0)
    assert a_arm["eval30_v3_2cl"]["excl_k106"]["opening_drops"] == 0
    # k106 individual metrics
    assert a_arm["eval30_v3_2cl"]["k106"]["tone_bacc_2class"] == pytest.approx(0.64)
    assert a_arm["eval30_v3_2cl"]["k106"]["unit_r"] == pytest.approx(0.36)
    assert a_arm["eval30_v3_2cl"]["k106"]["cer_pct"] == pytest.approx(80.0)
    assert a_arm["eval30_v3_2cl"]["k106"]["opening_dropped"] is True
    # Optional oracle & CF-40 extracted
    assert a_arm["eval30_oracle"]["present"] is True
    assert a_arm["eval30_oracle"]["tone_bacc_2class"] == pytest.approx(0.7380)
    assert a_arm["cf40"]["present"] is True
    assert a_arm["cf40"]["mean_signed_delta_f0_st"] == pytest.approx(2.35)

    b_arm = by_name["arm_b_v3_adapt_from_ckpt1000"]
    assert b_arm["gates"]["eval30_gate_pass"] is True
    assert b_arm["gates"]["pass_tone_bacc_2class_stretch"] is False
    assert b_arm["gates"]["pass_cf_p_value"] is False  # p == 0.05 fails strict p < 0.05
    assert b_arm["gates"]["overall_gate_pass"] is False

    assert by_name["arm_c_skipped"]["completed"] is False

    # Ear-check WAVs copied (6 v3 + 2 oracle + 2 CF = 10 files)
    assert summary["ear_test_bundle"]["n_files"] == 10
    for k in (182, 124, 11, 106, 100, 172):
        assert (ear_dir / f"arm_a_mix50_from_45k_v3_2cl_k{k:03d}.wav").is_file()
    assert (ear_dir / "arm_a_mix50_from_45k_oracle_2cl_k106.wav").is_file()
    assert (ear_dir / "arm_a_mix50_from_45k_cf_mp_01_orig.wav").is_file()
    assert (ear_dir / "arm_a_mix50_from_45k_cf_mp_01_cf.wav").is_file()
    assert (ear_dir / "ear_test_manifest.json").is_file()

    # Markdown report checks
    assert "PASS_STRETCH" in md
    assert "arm_a_mix50_from_45k" in md
    assert "pre_retrain_v3_2cl" in md
    assert "7.350" in md
    assert "9.12%" in md


def test_summarize_exposure_v2_verdicts_zero_preservation_and_no_completed_arms(tmp_path: Path):
    long_ref = "saa aduane yi yɛ papa paa na me kɔɔ afuom"

    # 1. No completed arms -> NO_COMPLETED_ARMS, winner_arm=None
    s_none = W2.summarize_exposure_v2(
        [{"name": "pending_arm", "out_dir": str(tmp_path / "empty")}],
        out_dir=tmp_path / "out_none",
    )
    assert s_none["winner_arm"] is None
    assert s_none["verdict"] == "NO_COMPLETED_ARMS"

    # 2. PASS (non-stretch) + zero-value preservation (cer=0.0, opening_drops=0, glitch=0.0) without CF-40
    arm_pass = tmp_path / "arm_pass_zero"
    _write_exposure_eval30_fixture(
        arm_pass / "eval30_v3_2cl",
        bacc=0.7050,
        unit_r=0.4550,
        cer_pct=0.0,
        hnr_db=14.0,
        glitch=0.0,
        t4_pass=4,
        per_clip_ev2=[
            {"k": 100, "id": "s100", "tone_bacc_2class": 0.705, "unit_r": 0.455, "frame_r": 0.50, "hnr_db": 14.0, "pitch_glitch_rate": 0.0, "tier4_pass_count": 4, "error": ""},
        ],
        per_clip_asr=[
            {"k": 100, "id": "s100", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 0.0, "wer_pct": 0.0, "audio_secs": 3.0, "error": ""},
        ],
    )
    s_pass = W2.summarize_exposure_v2(
        [{"name": "arm_pass_zero", "out_dir": str(arm_pass)}],
        out_dir=tmp_path / "out_pass",
    )
    assert s_pass["verdict"] == "PASS"
    assert s_pass["winner_arm"] == "arm_pass_zero"
    ev = s_pass["arms"][0]["eval30_v3_2cl"]
    assert ev["cer_pct"] == 0.0
    assert ev["opening_drops"] == 0
    assert ev["tier4"]["pitch_glitch_rate"] == 0.0
    assert s_pass["arms"][0]["gates"]["pass_cf40"] is None
    assert s_pass["arms"][0]["gates"]["overall_gate_pass"] is True

    # 3. PARTIAL_IMPROVEMENT (beats pre_retrain_v3_2cl on bacc & unit_r, CER <= 12.5, below 0.700 gate)
    arm_partial = tmp_path / "arm_partial"
    _write_exposure_eval30_fixture(
        arm_partial / "eval30_v3_2cl",
        bacc=0.6920,
        unit_r=0.4300,
        cer_pct=11.0,
        hnr_db=15.0,
        glitch=0.002,
        t4_pass=5,
        per_clip_ev2=[
            {"k": 100, "id": "s100", "tone_bacc_2class": 0.692, "unit_r": 0.43, "frame_r": 0.50, "hnr_db": 15.0, "pitch_glitch_rate": 0.002, "tier4_pass_count": 5, "error": ""},
        ],
        per_clip_asr=[
            {"k": 100, "id": "s100", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 11.0, "wer_pct": 20.0, "audio_secs": 3.0, "error": ""},
        ],
    )
    s_part = W2.summarize_exposure_v2(
        [{"name": "arm_partial", "out_dir": str(arm_partial)}],
        out_dir=tmp_path / "out_part",
    )
    assert s_part["verdict"] == "PARTIAL_IMPROVEMENT"

    # 4. Deterministic tie-breaking by name when two arms have identical metrics
    s_tie = W2.summarize_exposure_v2(
        [
            {"name": "arm_z", "eval30_v3_2cl_dir": str(arm_pass / "eval30_v3_2cl")},
            {"name": "arm_a", "eval30_v3_2cl_dir": str(arm_pass / "eval30_v3_2cl")},
        ],
        out_dir=tmp_path / "out_tie",
    )
    assert s_tie["winner_arm"] == "arm_a"
    assert s_tie["ranked_completed_arms"] == ["arm_a", "arm_z"]


# ---------------------------------------------------------------------------
# 19. Step 2.3 v2.1 Sweet-Spot Weight Soup & Summary Extension Tests
# ---------------------------------------------------------------------------
def _make_dummy_safetensors_ckpt(
    ckpt_dir: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
    config: dict[str, Any] | None = None,
    extra_files: dict[str, bytes] | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    W2._write_safetensors_numpy_atomic(ckpt_dir / "model.safetensors", tensors, metadata)
    if config is not None:
        W2.write_json_atomic(ckpt_dir / "config.json", config)
    for fname, content in (extra_files or {}).items():
        (ckpt_dir / fname).write_bytes(content)
    return ckpt_dir


def test_bf16_round_to_nearest_even_conversion():
    # Exact bit patterns verifying IEEE-754 round-to-nearest-even (ties-to-even)
    f32_bits = np.array(
        [
            0x3F808000,  # +1.0 + 0.5 ULP (tie, LSB=0 -> stays 0x3F80)
            0x3F818000,  # tie, LSB=1 -> rounds up to 0x3F82
            0xBF808000,  # negative tie, LSB=0 -> stays 0xBF80
            0xBF818000,  # negative tie, LSB=1 -> rounds away from 0 to 0xBF82
            0x3F817FFF,  # just below tie -> stays 0x3F81
            0x3F808001,  # just above tie -> rounds up to 0x3F81
            0x00000000,  # +0.0 -> 0x0000
            0x80000000,  # -0.0 -> 0x8000
            0x7F800000,  # +Inf -> 0x7F80
            0xFF800000,  # -Inf -> 0xFF80
        ],
        dtype=np.uint32,
    )
    f32_vals = f32_bits.view(np.float32)
    got_u16 = W2._f32_to_bf16_u16(f32_vals)
    expected_u16 = np.array(
        [0x3F80, 0x3F82, 0xBF80, 0xBF82, 0x3F81, 0x3F81, 0x0000, 0x8000, 0x7F80, 0xFF80],
        dtype=np.uint16,
    )
    assert np.array_equal(got_u16, expected_u16)

    # NaN with only low mantissa bits set must remain NaN (not turn into Inf)
    snan = np.array([0x7F800001], dtype=np.uint32).view(np.float32)
    bf_nan = W2._f32_to_bf16_u16(snan)
    assert np.isnan(W2._bf16_u16_to_f32(bf_nan)).all()

    # Exact representable values round-trip cleanly (including 0-D scalar shape preservation)
    exact = np.array([0.0, 1.0, -2.5, 0.125, 3.75, -16.0], dtype=np.float32)
    rt = W2._bf16_u16_to_f32(W2._f32_to_bf16_u16(exact))
    assert np.array_equal(rt, exact)
    scalar_bf16 = W2._f32_to_bf16_u16(np.array(1.5, dtype=np.float32))
    assert scalar_bf16.shape == ()
    scalar_rt = W2._bf16_u16_to_f32(scalar_bf16)
    assert scalar_rt.shape == ()
    assert float(scalar_rt) == pytest.approx(1.5)


def test_merge_safetensors_checkpoints_linear_dtypes_metadata_sidecars_and_cli(
    tmp_path: Path, capsys
):
    a_bf16_f32 = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    b_bf16_f32 = np.array([[5.0, 2.0], [-1.0, 0.0]], dtype=np.float32)
    tensors_a: dict[str, tuple[str, np.ndarray]] = {
        "w_f64": ("F64", np.array([2.0, -4.0], dtype=np.float64)),
        "w_f32": ("F32", np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32)),
        "w_f16": ("F16", np.array([1.0, 2.0, 4.0], dtype=np.float16)),
        "w_bf16": ("BF16", W2._f32_to_bf16_u16(a_bf16_f32)),
        "scalar_f32": ("F32", np.array(2.0, dtype=np.float32)),
        "step_i64": ("I64", np.array([0, 42, -99], dtype=np.int64)),
        "idx_i32": ("I32", np.array([1, 2], dtype=np.int32)),
        "idx_i16": ("I16", np.array([-3, 4], dtype=np.int16)),
        "idx_i8": ("I8", np.array([-5, 6], dtype=np.int8)),
        "mask_u8": ("U8", np.array([0, 255], dtype=np.uint8)),
        "flag_bool": ("BOOL", np.array([True, False], dtype=np.bool_)),
    }
    tensors_b: dict[str, tuple[str, np.ndarray]] = {
        "w_f64": ("F64", np.array([6.0, 0.0], dtype=np.float64)),
        "w_f32": ("F32", np.array([[5.0, 7.0], [9.0, 11.0]], dtype=np.float32)),
        "w_f16": ("F16", np.array([5.0, 6.0, 8.0], dtype=np.float16)),
        "w_bf16": ("BF16", W2._f32_to_bf16_u16(b_bf16_f32)),
        "scalar_f32": ("F32", np.array(6.0, dtype=np.float32)),
        "step_i64": ("I64", np.array([0, 42, -99], dtype=np.int64)),
        "idx_i32": ("I32", np.array([1, 2], dtype=np.int32)),
        "idx_i16": ("I16", np.array([-3, 4], dtype=np.int16)),
        "idx_i8": ("I8", np.array([-5, 6], dtype=np.int8)),
        "mask_u8": ("U8", np.array([0, 255], dtype=np.uint8)),
        "flag_bool": ("BOOL", np.array([True, False], dtype=np.bool_)),
    }

    safe_sidecars = {
        "tokenizer.json": b'{"tok": 1}',
        "tokenizer_config.json": b'{"model_max_length": 2048}',
        "chat_template.jinja": b"{{ text }}",
        "special_tokens_map.json": b'{"eos_token": "</s>"}',
        "vocab.json": b'{"a": 0}',
        "merges.txt": b"#version: 0.2\n",
        "generation_config.json": b'{"do_sample": false}',
        "preprocessor_config.json": b'{"sr": 24000}',
    }
    excluded_files = {
        "optimizer.bin": b"opt",
        "optimizer_state.pt": b"opt2",
        "scheduler.bin": b"sched",
        "random_states_0.pkl": b"rng",
        "train_config.json": b'{"lr": 1e-5}',
        "extra.safetensors": b"not_copied",
        "extra_weights.pt": b"pt_file",
        "pytorch_model.bin": b"bin_file",
    }

    ckpt_a = _make_dummy_safetensors_ckpt(
        tmp_path / "ckpt_a",
        tensors_a,
        metadata={"format": "pt", "source_tag": "arm_a"},
        config={"model_type": "omnivoice", "hidden_size": 1024},
        extra_files={**safe_sidecars, **excluded_files},
    )
    ckpt_b = _make_dummy_safetensors_ckpt(
        tmp_path / "ckpt_b",
        tensors_b,
        metadata={"format": "pt", "source_tag": "arm_b"},
        config={"hidden_size": 1024, "model_type": "omnivoice"},
    )

    out_dir = tmp_path / "merged_25"
    res = W2.merge_safetensors_checkpoints(ckpt_a, ckpt_b, out_dir, alpha=0.25, method="linear")

    assert res["backend"] in ("safetensors_torch", "numpy_fallback")
    assert res["alpha"] == pytest.approx(0.25)
    assert res["method"] == "linear"
    assert res["config_verified"] is True
    assert res["n_tensors"] == 11
    assert res["n_float_tensors"] == 5
    assert res["n_non_float_tensors"] == 6
    assert set(res["dtypes_seen"]) == {"F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U8", "BOOL"}

    # Diagnostics: linear alpha=0.25 => dist(merged, A) == 0.25 * dist(A, B), dist(merged, B) == 0.75 * dist(A, B)
    assert res["l2_diff_ab"] > 0.0
    assert res["rel_l2_diff_ab"] > 0.0
    assert res["max_abs_diff_ab"] == pytest.approx(4.0)
    assert res["l2_diff_merged_vs_a"] == pytest.approx(0.25 * res["l2_diff_ab"], rel=1e-4)
    assert res["l2_diff_merged_vs_b"] == pytest.approx(0.75 * res["l2_diff_ab"], rel=1e-4)

    # Read back merged safetensors & verify dtypes, values, and __metadata__
    merged_tensors, merged_meta = W2._read_safetensors_numpy(out_dir / "model.safetensors")
    assert merged_meta["format"] == "pt"
    assert merged_meta["source_tag"] == "arm_a"
    assert merged_meta["wave2_merge_alpha"] == "0.25"
    assert merged_meta["wave2_merge_method"] == "linear"

    assert merged_tensors["w_f64"][0] == "F64"
    assert np.allclose(merged_tensors["w_f64"][1], np.array([3.0, -3.0], dtype=np.float64))
    assert merged_tensors["w_f32"][0] == "F32"
    assert np.allclose(merged_tensors["w_f32"][1], np.array([[2.0, 4.0], [6.0, 8.0]], dtype=np.float32))
    assert merged_tensors["w_f16"][0] == "F16"
    assert np.allclose(merged_tensors["w_f16"][1], np.array([2.0, 3.0, 5.0], dtype=np.float16))
    assert merged_tensors["w_bf16"][0] == "BF16"
    assert np.allclose(
        W2._bf16_u16_to_f32(merged_tensors["w_bf16"][1]),
        np.array([[2.0, -1.0], [2.0, 3.0]], dtype=np.float32),
    )
    assert merged_tensors["scalar_f32"][1].shape == ()
    assert float(merged_tensors["scalar_f32"][1]) == pytest.approx(3.0)

    # Non-float tensors preserved exactly unchanged
    for k in ("step_i64", "idx_i32", "idx_i16", "idx_i8", "mask_u8", "flag_bool"):
        assert merged_tensors[k][0] == tensors_a[k][0]
        assert np.array_equal(merged_tensors[k][1], tensors_a[k][1])

    # Sidecars copied, excluded files NOT copied
    for fname in ("config.json", *safe_sidecars.keys()):
        assert (out_dir / fname).is_file()
    for fname in excluded_files.keys():
        assert not (out_dir / fname).exists()
    assert (out_dir / "merge_metadata.json").is_file()
    saved_meta = json.loads((out_dir / "merge_metadata.json").read_text(encoding="utf-8"))
    assert saved_meta["l2_diff_ab"] == pytest.approx(res["l2_diff_ab"])

    # Boundary alphas: alpha=0.0 matches A; alpha=1.0 matches B
    res0 = W2.merge_safetensors_checkpoints(ckpt_a, ckpt_b, tmp_path / "merged_0", alpha=0.0)
    assert res0["l2_diff_merged_vs_a"] == pytest.approx(0.0)
    assert res0["l2_diff_merged_vs_b"] == pytest.approx(res["l2_diff_ab"])

    res1 = W2.merge_safetensors_checkpoints(ckpt_a, ckpt_b, tmp_path / "merged_1", alpha=1.0)
    assert res1["l2_diff_merged_vs_b"] == pytest.approx(0.0)
    assert res1["l2_diff_merged_vs_a"] == pytest.approx(res["l2_diff_ab"])

    # CLI roundtrip + --overwrite
    cli_out = tmp_path / "merged_cli"
    rc = W2.main(
        [
            "merge-checkpoints",
            "--ckpt-a",
            str(ckpt_a),
            "--ckpt-b",
            str(ckpt_b),
            "--out-dir",
            str(cli_out),
            "--alpha",
            "0.5",
            "--method",
            "linear",
        ]
    )
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["alpha"] == pytest.approx(0.5)
    assert cli_json["n_tensors"] == 11
    assert (cli_out / "model.safetensors").is_file()

    rc2 = W2.main(
        [
            "merge-checkpoints",
            "--ckpt-a",
            str(ckpt_a),
            "--ckpt-b",
            str(ckpt_b),
            "--out-dir",
            str(cli_out),
            "--alpha",
            "0.75",
            "--overwrite",
        ]
    )
    assert rc2 == 0
    cli_json2 = json.loads(capsys.readouterr().out)
    assert cli_json2["alpha"] == pytest.approx(0.75)


def test_merge_safetensors_checkpoints_slerp_and_fallbacks(tmp_path: Path, capsys):
    # Orthogonal (true SLERP), zero-norm (fallback), collinear (fallback), antiparallel (fallback), empty (fallback)
    tensors_a = {
        "ortho": ("F32", np.array([2.0, 0.0], dtype=np.float32)),
        "zero_norm": ("F32", np.array([0.0, 0.0], dtype=np.float32)),
        "collinear": ("F32", np.array([1.0, 0.0], dtype=np.float32)),
        "antiparallel": ("F32", np.array([1.0, 0.0], dtype=np.float32)),
        "empty": ("F32", np.zeros((0, 4), dtype=np.float32)),
    }
    tensors_b = {
        "ortho": ("F32", np.array([0.0, 4.0], dtype=np.float32)),
        "zero_norm": ("F32", np.array([2.0, 4.0], dtype=np.float32)),
        "collinear": ("F32", np.array([3.0, 0.0], dtype=np.float32)),
        "antiparallel": ("F32", np.array([-3.0, 0.0], dtype=np.float32)),
        "empty": ("F32", np.zeros((0, 4), dtype=np.float32)),
    }
    ckpt_a = _make_dummy_safetensors_ckpt(tmp_path / "slerp_a", tensors_a)
    ckpt_b = _make_dummy_safetensors_ckpt(tmp_path / "slerp_b", tensors_b)

    out_dir = tmp_path / "slerp_out"
    rc = W2.main(
        [
            "merge-checkpoints",
            "--ckpt-a",
            str(ckpt_a),
            "--ckpt-b",
            str(ckpt_b),
            "--out-dir",
            str(out_dir),
            "--alpha",
            "0.5",
            "--method",
            "slerp",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["method"] == "slerp"
    assert res["n_slerp_fallbacks"] == 4  # zero_norm, collinear, antiparallel, empty

    merged, meta = W2._read_safetensors_numpy(out_dir / "model.safetensors")
    assert meta["wave2_merge_method"] == "slerp"

    # ortho: norm_a=2, norm_b=4 => target_norm=3, direction=[1/sqrt(2), 1/sqrt(2)]
    expected_ortho = np.array([3.0 / math.sqrt(2.0), 3.0 / math.sqrt(2.0)], dtype=np.float32)
    assert np.allclose(merged["ortho"][1], expected_ortho, atol=1e-5)
    # Fallbacks match linear interpolation
    assert np.allclose(merged["zero_norm"][1], np.array([1.0, 2.0], dtype=np.float32))
    assert np.allclose(merged["collinear"][1], np.array([2.0, 0.0], dtype=np.float32))
    assert np.allclose(merged["antiparallel"][1], np.array([-1.0, 0.0], dtype=np.float32))
    assert merged["empty"][1].shape == (0, 4)


def test_merge_safetensors_checkpoints_error_guards(tmp_path: Path):
    base_a = _make_dummy_safetensors_ckpt(
        tmp_path / "base_a",
        {"w": ("F32", np.array([1.0, 2.0], dtype=np.float32)), "idx": ("I64", np.array([7], dtype=np.int64))},
        config={"hidden_size": 512},
    )
    base_b = _make_dummy_safetensors_ckpt(
        tmp_path / "base_b",
        {"w": ("F32", np.array([3.0, 4.0], dtype=np.float32)), "idx": ("I64", np.array([7], dtype=np.int64))},
        config={"hidden_size": 512},
    )

    # 1. Invalid alpha & method
    for bad_alpha in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="alpha"):
            W2.merge_safetensors_checkpoints(base_a, base_b, tmp_path / "o", alpha=bad_alpha)
    with pytest.raises(ValueError, match="method"):
        W2.merge_safetensors_checkpoints(base_a, base_b, tmp_path / "o", method="ties")

    # 2. Missing model.safetensors
    with pytest.raises(FileNotFoundError):
        W2.merge_safetensors_checkpoints(tmp_path / "no_a", base_b, tmp_path / "o")
    with pytest.raises(FileNotFoundError):
        W2.merge_safetensors_checkpoints(base_a, tmp_path / "no_b", tmp_path / "o")

    # 3. Existing out_dir/model.safetensors with overwrite=False -> FileExistsError
    existing_out = tmp_path / "existing_out"
    W2.merge_safetensors_checkpoints(base_a, base_b, existing_out, alpha=0.5)
    with pytest.raises(FileExistsError):
        W2.merge_safetensors_checkpoints(base_a, base_b, existing_out, alpha=0.5, overwrite=False)

    # 4. config.json mismatch with verify_config_match=True -> ValueError; False -> succeeds
    diff_cfg_b = _make_dummy_safetensors_ckpt(
        tmp_path / "diff_cfg_b",
        {"w": ("F32", np.array([3.0, 4.0], dtype=np.float32)), "idx": ("I64", np.array([7], dtype=np.int64))},
        config={"hidden_size": 768},
    )
    with pytest.raises(ValueError, match="config.json mismatch"):
        W2.merge_safetensors_checkpoints(base_a, diff_cfg_b, tmp_path / "cfg_err", verify_config_match=True)
    res_noverify = W2.merge_safetensors_checkpoints(
        base_a, diff_cfg_b, tmp_path / "cfg_ok", verify_config_match=False
    )
    assert res_noverify["config_verified"] is False

    # 5. Key set mismatch
    bad_keys_b = _make_dummy_safetensors_ckpt(
        tmp_path / "bad_keys_b",
        {"w": ("F32", np.array([3.0, 4.0], dtype=np.float32)), "other_key": ("I64", np.array([7], dtype=np.int64))},
    )
    with pytest.raises(ValueError, match="other_key"):
        W2.merge_safetensors_checkpoints(base_a, bad_keys_b, tmp_path / "k_err")

    # 6. Shape mismatch naming key
    bad_shape_b = _make_dummy_safetensors_ckpt(
        tmp_path / "bad_shape_b",
        {"w": ("F32", np.array([3.0, 4.0, 5.0], dtype=np.float32)), "idx": ("I64", np.array([7], dtype=np.int64))},
    )
    with pytest.raises(ValueError, match="shape mismatch.*'w'"):
        W2.merge_safetensors_checkpoints(base_a, bad_shape_b, tmp_path / "s_err")

    # 7. Dtype mismatch naming key
    bad_dtype_b = _make_dummy_safetensors_ckpt(
        tmp_path / "bad_dtype_b",
        {"w": ("F16", np.array([3.0, 4.0], dtype=np.float16)), "idx": ("I64", np.array([7], dtype=np.int64))},
    )
    with pytest.raises(ValueError, match="dtype mismatch.*'w'"):
        W2.merge_safetensors_checkpoints(base_a, bad_dtype_b, tmp_path / "d_err")

    # 8. Non-float mismatch naming key
    bad_i64_b = _make_dummy_safetensors_ckpt(
        tmp_path / "bad_i64_b",
        {"w": ("F32", np.array([3.0, 4.0], dtype=np.float32)), "idx": ("I64", np.array([8], dtype=np.int64))},
    )
    with pytest.raises(ValueError, match="Non-float tensor mismatch.*'idx'"):
        W2.merge_safetensors_checkpoints(base_a, bad_i64_b, tmp_path / "i_err")

    # 9. NaN / Inf in float tensors (F32 & BF16)
    nan_a = _make_dummy_safetensors_ckpt(
        tmp_path / "nan_a",
        {"w": ("F32", np.array([float("nan"), 2.0], dtype=np.float32)), "idx": ("I64", np.array([7], dtype=np.int64))},
    )
    with pytest.raises(ValueError, match="Non-finite.*'w'"):
        W2.merge_safetensors_checkpoints(nan_a, base_b, tmp_path / "nan_err")

    inf_b = _make_dummy_safetensors_ckpt(
        tmp_path / "inf_b",
        {"w": ("F32", np.array([float("inf"), 2.0], dtype=np.float32)), "idx": ("I64", np.array([7], dtype=np.int64))},
    )
    with pytest.raises(ValueError, match="Non-finite.*'w'"):
        W2.merge_safetensors_checkpoints(base_a, inf_b, tmp_path / "inf_err")

    bf16_nan_a = _make_dummy_safetensors_ckpt(
        tmp_path / "bf16_nan_a",
        {"bf": ("BF16", np.array([0x7FC0, 0x3F80], dtype=np.uint16))},
    )
    bf16_ok_b = _make_dummy_safetensors_ckpt(
        tmp_path / "bf16_ok_b",
        {"bf": ("BF16", np.array([0x3F80, 0x3F80], dtype=np.uint16))},
    )
    with pytest.raises(ValueError, match="Non-finite.*'bf'"):
        W2.merge_safetensors_checkpoints(bf16_nan_a, bf16_ok_b, tmp_path / "bf_err")


def test_summarize_exposure_v2_sweetspot_extensions_and_backward_compat(tmp_path: Path, capsys):
    # 1. EXPOSURE_V2_LOCKED_BASELINES untouched; SWEETSPOT_V2_LOCKED_BASELINES has Arm A & Arm B
    assert set(W2.EXPOSURE_V2_LOCKED_BASELINES.keys()) == {
        "wave1_sft_untoned",
        "probe_oracle_a4",
        "pre_retrain_v3_2cl",
    }
    assert set(W2.SWEETSPOT_V2_LOCKED_BASELINES.keys()) == {
        "wave1_sft_untoned",
        "probe_oracle_a4",
        "pre_retrain_v3_2cl",
        "step23_v2_arm_a_mix50",
        "step23_v2_arm_b_v3_adapt",
    }
    arm_a_base = W2.SWEETSPOT_V2_LOCKED_BASELINES["step23_v2_arm_a_mix50"]
    assert arm_a_base["tone_bacc_2class"] == pytest.approx(0.6852)
    assert arm_a_base["tone_bacc_2class_excl_k106"] == pytest.approx(0.6866)
    assert arm_a_base["unit_r"] == pytest.approx(0.4633)
    assert arm_a_base["unit_r_excl_k106"] == pytest.approx(0.4482)
    assert arm_a_base["cer_pct"] == pytest.approx(10.50)
    assert arm_a_base["opening_drops"] == 1
    assert arm_a_base["opening_drops_total"] == 30
    assert arm_a_base["tier4_on_means_pass"] == 5
    assert arm_a_base["tier4_total_checks"] == 6

    arm_b_base = W2.SWEETSPOT_V2_LOCKED_BASELINES["step23_v2_arm_b_v3_adapt"]
    assert arm_b_base["tone_bacc_2class"] == pytest.approx(0.7112)
    assert arm_b_base["tone_bacc_2class_excl_k106"] == pytest.approx(0.7096)
    assert arm_b_base["unit_r"] == pytest.approx(0.4959)
    assert arm_b_base["unit_r_excl_k106"] == pytest.approx(0.4889)
    assert arm_b_base["cer_pct"] == pytest.approx(13.10)
    assert arm_b_base["opening_drops"] == 2
    assert arm_b_base["opening_drops_total"] == 30
    assert arm_b_base["tier4_on_means_pass"] == 6
    assert arm_b_base["tier4_total_checks"] == 6

    # 2. Build one synthetic sweet-spot soup arm with merge_info
    long_ref = "saa aduane yi yɛ papa paa na me kɔɔ afuom"
    soup_dir = tmp_path / "soup_alpha_050"
    _write_exposure_eval30_fixture(
        soup_dir / "eval30_v3_2cl",
        bacc=0.7150,
        unit_r=0.4900,
        cer_pct=11.20,
        hnr_db=15.5,
        glitch=0.0020,
        t4_pass=6,
        per_clip_ev2=[
            {"k": 100, "id": "s100", "tone_bacc_2class": 0.715, "unit_r": 0.49, "frame_r": 0.55, "hnr_db": 15.5, "pitch_glitch_rate": 0.002, "tier4_pass_count": 6, "error": ""},
        ],
        per_clip_asr=[
            {"k": 100, "id": "s100", "ref": long_ref, "ref_n": long_ref, "hyp": long_ref, "hyp_n": long_ref, "cer_pct": 11.2, "wer_pct": 20.0, "audio_secs": 3.0, "error": ""},
        ],
    )
    merge_info = {"alpha": 0.5, "method": "linear", "ckpt_a": "arm_a", "ckpt_b": "arm_b"}
    arms_list = [
        {"name": "soup_a050", "out_dir": str(soup_dir), "merge_info": merge_info},
    ]

    # 3. Default call remains backward-compatible
    default_out = tmp_path / "default_out"
    s_def = W2.summarize_exposure_v2(arms_list, out_dir=default_out)
    assert (default_out / "exposure_v2_summary.json").is_file()
    assert (default_out / "exposure_v2_summary.md").is_file()
    assert set(s_def["locked_baselines"].keys()) == set(W2.EXPOSURE_V2_LOCKED_BASELINES.keys())
    assert "vs_arm_a_mix50" not in s_def["arms"][0]["deltas"]
    assert "vs_arm_b_v3_adapt" not in s_def["arms"][0]["deltas"]
    assert s_def["arms"][0]["merge_info"] == merge_info
    assert (default_out / "exposure_v2_summary.md").read_text(encoding="utf-8").startswith(
        "# Stage 3 Wave 2 Step 2.3 v2 — Exposure-Bias TTS Retrain Summary\n"
    )

    # 4. Extended call via CLI with --summary-prefix, --title, --include-v2-arm-baselines
    arms_json = tmp_path / "sweetspot_arms.json"
    W2.write_json_atomic(arms_json, {"arms": arms_list})
    ext_out = tmp_path / "ext_out"
    custom_title = "Stage 3 Wave 2 Step 2.3 v2.1 — Sweet-Spot Weight Soup Summary"
    rc = W2.main(
        [
            "summarize-exposure-v2",
            "--arms-json",
            str(arms_json),
            "--out-dir",
            str(ext_out),
            "--summary-prefix",
            "sweetspot_v21",
            "--title",
            custom_title,
            "--include-v2-arm-baselines",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["summary_prefix"] == "sweetspot_v21"
    assert cli_out["verdict"] == "PASS"

    assert (ext_out / "sweetspot_v21_summary.json").is_file()
    assert (ext_out / "sweetspot_v21_summary.md").is_file()
    assert not (ext_out / "exposure_v2_summary.json").exists()

    s_ext = json.loads((ext_out / "sweetspot_v21_summary.json").read_text(encoding="utf-8"))
    md_ext = (ext_out / "sweetspot_v21_summary.md").read_text(encoding="utf-8")
    assert md_ext.startswith(f"# {custom_title}\n")
    assert "step23_v2_arm_a_mix50" in md_ext
    assert "step23_v2_arm_b_v3_adapt" in md_ext
    assert set(s_ext["locked_baselines"].keys()) == set(W2.SWEETSPOT_V2_LOCKED_BASELINES.keys())

    deltas = s_ext["arms"][0]["deltas"]
    assert deltas["vs_arm_a_mix50"]["tone_bacc_2class"] == pytest.approx(0.7150 - 0.6852, abs=1e-6)
    assert deltas["vs_arm_a_mix50"]["unit_r"] == pytest.approx(0.4900 - 0.4633, abs=1e-6)
    assert deltas["vs_arm_a_mix50"]["cer_pct"] == pytest.approx(11.20 - 10.50, abs=1e-6)
    assert deltas["vs_arm_b_v3_adapt"]["tone_bacc_2class"] == pytest.approx(0.7150 - 0.7112, abs=1e-6)
    assert deltas["vs_arm_b_v3_adapt"]["unit_r"] == pytest.approx(0.4900 - 0.4959, abs=1e-6)
    assert deltas["vs_arm_b_v3_adapt"]["cer_pct"] == pytest.approx(11.20 - 13.10, abs=1e-6)
    assert s_ext["arms"][0]["merge_info"] == merge_info

    # 5. Invalid summary_prefix rejected
    for bad_prefix in ("", "   ", "../escape", "sub/dir"):
        with pytest.raises(ValueError, match="summary_prefix"):
            W2.summarize_exposure_v2(arms_list, out_dir=tmp_path / "bad_p", summary_prefix=bad_prefix)


def test_merge_safetensors_checkpoints_torch_backend_parity_and_guards(
    tmp_path: Path, monkeypatch
):
    """Exercise the primary `safetensors_torch` backend with a minimal mock torch/safetensors layer
    and confirm exact parity with `numpy_fallback` across linear, SLERP, and error guards."""
    from contextlib import nullcontext

    class _FakeTorch:
        float64 = "F64"
        float32 = "F32"
        float16 = "F16"
        bfloat16 = "BF16"
        int64 = "I64"
        int32 = "I32"
        int16 = "I16"
        int8 = "I8"
        uint8 = "U8"
        bool = "BOOL"

        _FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})

        class _Tensor:
            def __init__(self, dt: str, arr: np.ndarray) -> None:
                self.dtype = dt
                self._arr = arr

            @property
            def shape(self) -> tuple[int, ...]:
                return tuple(self._arr.shape)

            def is_floating_point(self) -> bool:
                return self.dtype in _FakeTorch._FLOAT_DTYPES

            def numel(self) -> int:
                return int(self._arr.size)

            def clone(self) -> "_FakeTorch._Tensor":
                return _FakeTorch._Tensor(self.dtype, self._arr.copy())

            def contiguous(self) -> "_FakeTorch._Tensor":
                return self

            def reshape(self, *shape: Any) -> "_FakeTorch._Tensor":
                shp = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
                return _FakeTorch._Tensor(self.dtype, self._arr.reshape(shp))

            def to(self, *, dtype: str) -> "_FakeTorch._Tensor":
                if dtype == self.dtype:
                    return self.clone()
                if self.dtype == "BF16":
                    f32 = W2._bf16_u16_to_f32(self._arr)
                else:
                    f32 = self._arr.astype(np.float32)
                if dtype == "F32":
                    return _FakeTorch._Tensor("F32", f32)
                if dtype == "BF16":
                    return _FakeTorch._Tensor("BF16", W2._f32_to_bf16_u16(f32))
                if dtype == "F16":
                    return _FakeTorch._Tensor("F16", f32.astype(np.float16))
                if dtype == "F64":
                    return _FakeTorch._Tensor("F64", f32.astype(np.float64))
                raise ValueError(dtype)

            def abs(self) -> "_FakeTorch._Tensor":
                return _FakeTorch._Tensor(self.dtype, np.abs(self._arr))

            def max(self) -> "_FakeTorch._Tensor":
                return _FakeTorch._Tensor(self.dtype, np.array(np.max(self._arr)))

            def item(self) -> float:
                return float(self._arr.item())

            def all(self) -> bool:
                return bool(np.all(self._arr))

            def _as_num(self) -> np.ndarray:
                return W2._bf16_u16_to_f32(self._arr) if self.dtype == "BF16" else self._arr

            def __mul__(self, other: Any) -> "_FakeTorch._Tensor":
                ov = other._as_num() if isinstance(other, _FakeTorch._Tensor) else other
                return _FakeTorch._Tensor("F32", (self._as_num() * ov).astype(np.float32))

            def __rmul__(self, other: Any) -> "_FakeTorch._Tensor":
                return self.__mul__(other)

            def __truediv__(self, other: Any) -> "_FakeTorch._Tensor":
                return _FakeTorch._Tensor("F32", (self._as_num() / other).astype(np.float32))

            def __add__(self, other: Any) -> "_FakeTorch._Tensor":
                ov = other._as_num() if isinstance(other, _FakeTorch._Tensor) else other
                return _FakeTorch._Tensor("F32", (self._as_num() + ov).astype(np.float32))

            def __sub__(self, other: Any) -> "_FakeTorch._Tensor":
                ov = other._as_num() if isinstance(other, _FakeTorch._Tensor) else other
                return _FakeTorch._Tensor("F32", (self._as_num() - ov).astype(np.float32))

        @staticmethod
        def no_grad():
            return nullcontext()

        @staticmethod
        def equal(a: _Tensor, b: _Tensor) -> bool:
            return a.dtype == b.dtype and np.array_equal(a._arr, b._arr)

        @staticmethod
        def isfinite(a: _Tensor) -> _Tensor:
            return _FakeTorch._Tensor("BOOL", np.isfinite(a._as_num()))

        @staticmethod
        def dot(a: _Tensor, b: _Tensor) -> _Tensor:
            return _FakeTorch._Tensor("F32", np.array(np.dot(a._as_num(), b._as_num()), dtype=np.float32))

        @staticmethod
        def sum(a: _Tensor, *, dtype: str = "F64") -> _Tensor:
            return _FakeTorch._Tensor(dtype, np.array(np.sum(a._as_num().astype(np.float64)), dtype=np.float64))

        class linalg:
            @staticmethod
            def vector_norm(a: "_FakeTorch._Tensor", *, dtype: str = "F64") -> "_FakeTorch._Tensor":
                return _FakeTorch._Tensor(
                    dtype, np.array(np.linalg.norm(a._as_num().astype(np.float64)), dtype=np.float64)
                )

    class _FakeSafeOpen:
        def __init__(self, path: str, *, framework: str, device: str) -> None:
            assert framework == "pt" and device == "cpu"
            self._tensors, self._meta = W2._read_safetensors_numpy(Path(path))

        def __enter__(self) -> "_FakeSafeOpen":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def keys(self) -> list[str]:
            return list(self._tensors.keys())

        def metadata(self) -> dict[str, str]:
            return dict(self._meta)

        def get_tensor(self, key: str) -> _FakeTorch._Tensor:
            dt, arr = self._tensors[key]
            return _FakeTorch._Tensor(dt, arr)

    def _fake_save_file(tensors: dict[str, _FakeTorch._Tensor], filename: str, metadata: dict[str, str] | None = None) -> None:
        raw = {k: (v.dtype, v._arr) for k, v in tensors.items()}
        W2._write_safetensors_numpy_atomic(Path(filename), raw, metadata)

    ckpt_a = _make_dummy_safetensors_ckpt(
        tmp_path / "pt_a",
        {
            "ortho": ("F32", np.array([2.0, 0.0], dtype=np.float32)),
            "bf": ("BF16", W2._f32_to_bf16_u16(np.array([1.0, 3.0], dtype=np.float32))),
            "col": ("F32", np.array([1.0, 0.0], dtype=np.float32)),
            "idx": ("I64", np.array([10, 20], dtype=np.int64)),
        },
        metadata={"format": "pt"},
        config={"arch": "omnivoice"},
    )
    ckpt_b = _make_dummy_safetensors_ckpt(
        tmp_path / "pt_b",
        {
            "ortho": ("F32", np.array([0.0, 4.0], dtype=np.float32)),
            "bf": ("BF16", W2._f32_to_bf16_u16(np.array([5.0, 7.0], dtype=np.float32))),
            "col": ("F32", np.array([3.0, 0.0], dtype=np.float32)),
            "idx": ("I64", np.array([10, 20], dtype=np.int64)),
        },
        metadata={"format": "pt"},
        config={"arch": "omnivoice"},
    )

    # First run numpy_fallback baseline
    monkeypatch.setattr(W2, "_try_import_safetensors_torch", lambda: None)
    np_res = W2.merge_safetensors_checkpoints(ckpt_a, ckpt_b, tmp_path / "out_np", alpha=0.5, method="slerp")
    assert np_res["backend"] == "numpy_fallback"

    # Now run mocked safetensors_torch backend and assert parity
    monkeypatch.setattr(
        W2, "_try_import_safetensors_torch", lambda: (_FakeTorch, _FakeSafeOpen, _fake_save_file)
    )
    pt_res = W2.merge_safetensors_checkpoints(ckpt_a, ckpt_b, tmp_path / "out_pt", alpha=0.5, method="slerp")
    assert pt_res["backend"] == "safetensors_torch"
    assert pt_res["n_tensors"] == np_res["n_tensors"] == 4
    assert pt_res["n_slerp_fallbacks"] == np_res["n_slerp_fallbacks"] == 1
    assert pt_res["l2_diff_ab"] == pytest.approx(np_res["l2_diff_ab"], rel=1e-5)
    assert pt_res["l2_diff_merged_vs_a"] == pytest.approx(np_res["l2_diff_merged_vs_a"], rel=1e-5)
    assert pt_res["l2_diff_merged_vs_b"] == pytest.approx(np_res["l2_diff_merged_vs_b"], rel=1e-5)
    assert pt_res["dtypes_seen"] == np_res["dtypes_seen"]

    t_np, m_np = W2._read_safetensors_numpy(tmp_path / "out_np" / "model.safetensors")
    t_pt, m_pt = W2._read_safetensors_numpy(tmp_path / "out_pt" / "model.safetensors")
    assert m_pt == m_np
    for k in t_np:
        assert t_pt[k][0] == t_np[k][0]
        assert np.allclose(t_pt[k][1], t_np[k][1], atol=1e-5)

    # Non-float mismatch & NaN guards on torch path
    bad_idx = _make_dummy_safetensors_ckpt(
        tmp_path / "pt_bad_idx",
        {
            "ortho": ("F32", np.array([0.0, 4.0], dtype=np.float32)),
            "bf": ("BF16", W2._f32_to_bf16_u16(np.array([5.0, 7.0], dtype=np.float32))),
            "col": ("F32", np.array([3.0, 0.0], dtype=np.float32)),
            "idx": ("I64", np.array([10, 99], dtype=np.int64)),
        },
        config={"arch": "omnivoice"},
    )
    with pytest.raises(ValueError, match="Non-float tensor mismatch.*'idx'"):
        W2.merge_safetensors_checkpoints(ckpt_a, bad_idx, tmp_path / "out_pt_err1")

    nan_ckpt = _make_dummy_safetensors_ckpt(
        tmp_path / "pt_nan",
        {
            "ortho": ("F32", np.array([float("nan"), 4.0], dtype=np.float32)),
            "bf": ("BF16", W2._f32_to_bf16_u16(np.array([5.0, 7.0], dtype=np.float32))),
            "col": ("F32", np.array([3.0, 0.0], dtype=np.float32)),
            "idx": ("I64", np.array([10, 20], dtype=np.int64)),
        },
        config={"arch": "omnivoice"},
    )
    with pytest.raises(ValueError, match="Non-finite.*'ortho'"):
        W2.merge_safetensors_checkpoints(ckpt_a, nan_ckpt, tmp_path / "out_pt_err2")


# ---------------------------------------------------------------------------
# Wave 2 De-Click Audio Trimmer Regression Tests
# ---------------------------------------------------------------------------
def _synth_pop_impulse(dur_ms: float = 15.0, sr: int = 24000, peak: float = 0.45, freq_hz: float = 2700.0) -> np.ndarray:
    """Synthesize a short broadband/2.7 kHz Higgs-codec style impulse pop."""
    n = max(1, int(round(sr * dur_ms / 1000.0)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.hanning(n)
    sig = env * (0.75 * np.sin(2.0 * math.pi * freq_hz * t) + 0.25 * np.sin(2.0 * math.pi * (freq_hz * 1.37) * t))
    mx = float(np.max(np.abs(sig)))
    if mx > 0.0:
        sig = sig * (float(peak) / mx)
    return sig.astype(np.float32)


def test_trim_strips_single_trailing_click():
    sr = 24000
    speech = _synth_harmonic_contour([(0.50, 180.0)], sr=sr, amp=0.30)
    wav = np.concatenate([
        np.zeros(int(0.15 * sr), dtype=np.float32),
        speech,
        np.zeros(int(0.25 * sr), dtype=np.float32),
        _synth_pop_impulse(dur_ms=15.0, sr=sr, peak=0.45),
        np.zeros(int(0.10 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    # Expected: 0.04s lead + 0.50s speech + 0.06s trail = ~0.60s (no 0.25s silence + click)
    assert 0.55 <= dur_s <= 0.66
    # Final 40 ms must be quiet trail pad (no pop energy)
    assert float(np.max(np.abs(out[-int(0.04 * sr) :]))) < 0.02


def test_trim_strips_multi_click_trailing_burst():
    sr = 24000
    speech = _synth_harmonic_contour([(0.60, 190.0)], sr=sr, amp=0.30)
    # Matches already-trimmed Wave 2 clips with 4 periodic 10-20 ms pops separated by ~200 ms silence
    tail_pops: list[np.ndarray] = []
    for dur_ms, pk in ((10.0, 0.35), (20.0, 0.50), (10.0, 0.28), (20.0, 0.48)):
        tail_pops.append(np.zeros(int(0.20 * sr), dtype=np.float32))
        tail_pops.append(_synth_pop_impulse(dur_ms=dur_ms, sr=sr, peak=pk))
    tail_pops.append(np.zeros(int(0.06 * sr), dtype=np.float32))
    wav = np.concatenate([np.zeros(int(0.04 * sr), dtype=np.float32), speech, *tail_pops])

    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    assert 0.65 <= dur_s <= 0.76
    assert float(np.max(np.abs(out[-int(0.04 * sr) :]))) < 0.02


def test_trim_strips_leading_click():
    sr = 24000
    speech = _synth_harmonic_contour([(0.50, 175.0)], sr=sr, amp=0.30)
    wav = np.concatenate([
        np.zeros(int(0.04 * sr), dtype=np.float32),
        _synth_pop_impulse(dur_ms=15.0, sr=sr, peak=0.40),
        np.zeros(int(0.22 * sr), dtype=np.float32),
        speech,
        np.zeros(int(0.10 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    assert 0.55 <= dur_s <= 0.66
    # Leading 30 ms must be quiet lead pad (leading click completely removed)
    assert float(np.max(np.abs(out[: int(0.03 * sr)]))) < 0.02


def test_trim_preserves_short_word_final_speech_and_internal_pause():
    sr = 24000
    # 0.45s speech + 0.18s internal pause (< 280 ms) + 0.07s legitimate word-final syllable (>= 60 ms)
    w1 = _synth_harmonic_contour([(0.45, 185.0)], sr=sr, amp=0.30)
    pause = np.zeros(int(0.18 * sr), dtype=np.float32)
    final_syll = _synth_harmonic_contour([(0.07, 165.0)], sr=sr, amp=0.25)
    wav = np.concatenate([
        np.zeros(int(0.10 * sr), dtype=np.float32),
        w1,
        pause,
        final_syll,
        np.zeros(int(0.20 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    # 0.04 lead + 0.45 + 0.18 + 0.07 + 0.06 trail = 0.80s
    assert 0.75 <= dur_s <= 0.85
    # Verify final syllable energy is still present right before the 60 ms trail pad
    syll_slice = out[-int(0.13 * sr) : -int(0.06 * sr)]
    assert float(np.max(np.abs(syll_slice))) > 0.15


def test_trim_fallback_on_ultra_short_synthetic_audio():
    sr = 24000
    # Only 25 ms active total (< min_edge_speech_ms=50 ms) -> must fall back to original active_idx bounds
    pulse = _synth_harmonic_contour([(0.025, 220.0)], sr=sr, amp=0.30)
    wav = np.concatenate([
        np.zeros(int(0.20 * sr), dtype=np.float32),
        pulse,
        np.zeros(int(0.20 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    # 0.04 lead + ~0.03 active + 0.06 trail = ~0.13s, pulse preserved intact
    assert 0.10 <= dur_s <= 0.16
    assert float(np.max(np.abs(out))) > 0.20


def test_trim_strips_subsonic_tail_drift_and_pop():
    sr = 24000
    speech = _synth_harmonic_contour([(0.50, 175.0)], sr=sr, amp=0.30)
    # 200 ms silence -> 15 ms pop -> 150 ms silence -> 300 ms of 18 Hz subsonic codec drift (0.07 peak)
    t_sub = np.arange(int(0.30 * sr), dtype=np.float64) / float(sr)
    subsonic_drift = (0.07 * np.sin(2.0 * math.pi * 18.0 * t_sub)).astype(np.float32)
    wav = np.concatenate([
        np.zeros(int(0.04 * sr), dtype=np.float32),
        speech,
        np.zeros(int(0.20 * sr), dtype=np.float32),
        _synth_pop_impulse(dur_ms=15.0, sr=sr, peak=0.35),
        np.zeros(int(0.15 * sr), dtype=np.float32),
        subsonic_drift,
        np.zeros(int(0.06 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    assert 0.55 <= dur_s <= 0.66
    assert float(np.max(np.abs(out[-int(0.04 * sr) :]))) < 0.02


def test_trim_suppresses_isolated_internal_pause_click_and_keeps_short_burst():
    sr = 24000
    w1 = _synth_harmonic_contour([(0.30, 180.0)], sr=sr, amp=0.30)
    # Isolated 15 ms click flanked by 200 ms silence on both sides -> suppressed & pause compressed to ~200 ms
    w2 = _synth_harmonic_contour([(0.30, 190.0)], sr=sr, amp=0.30)
    # Genuine 20 ms plosive/consonant burst flanked by 60 ms silence -> preserved
    short_burst = _synth_harmonic_contour([(0.025, 450.0)], sr=sr, amp=0.18)
    w3 = _synth_harmonic_contour([(0.30, 170.0)], sr=sr, amp=0.30)
    wav = np.concatenate([
        np.zeros(int(0.04 * sr), dtype=np.float32),
        w1,
        np.zeros(int(0.20 * sr), dtype=np.float32),
        _synth_pop_impulse(dur_ms=15.0, sr=sr, peak=0.45),
        np.zeros(int(0.20 * sr), dtype=np.float32),
        w2,
        np.zeros(int(0.06 * sr), dtype=np.float32),
        short_burst,
        np.zeros(int(0.06 * sr), dtype=np.float32),
        w3,
        np.zeros(int(0.06 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    dur_s = len(out) / float(sr)
    # 0.04 + 0.30 + 0.20 (compressed) + 0.30 + 0.06 + 0.025 + 0.06 + 0.30 + 0.06 = ~1.345s
    assert 1.28 <= dur_s <= 1.42
    # Internal pause region between w1 and w2 (~0.36s..0.52s) must have no pop
    pause_mid = out[int(0.36 * sr) : int(0.52 * sr)]
    assert float(np.max(np.abs(pause_mid))) < 0.02
    # Short genuine burst between w2 and w3 (~0.88s..0.95s) must still be present
    burst_region = out[int(0.86 * sr) : int(0.96 * sr)]
    assert float(np.max(np.abs(burst_region))) > 0.12


def test_trim_does_not_delegate_to_unpatched_ov_eval(monkeypatch):
    import types

    called = {"count": 0}

    def _stale_ov_trim(*args: Any, **kwargs: Any) -> np.ndarray:
        called["count"] += 1
        raise AssertionError("Wave 2 trim_generated_audio_f32 must NOT delegate to _OV_EVAL!")

    monkeypatch.setattr(W2, "_OV_EVAL", types.SimpleNamespace(trim_generated_audio_f32=_stale_ov_trim))

    sr = 24000
    speech = _synth_harmonic_contour([(0.40, 180.0)], sr=sr, amp=0.30)
    wav = np.concatenate([
        np.zeros(int(0.04 * sr), dtype=np.float32),
        speech,
        np.zeros(int(0.22 * sr), dtype=np.float32),
        _synth_pop_impulse(dur_ms=15.0, sr=sr, peak=0.45),
        np.zeros(int(0.06 * sr), dtype=np.float32),
    ])
    out = W2.trim_generated_audio_f32(wav, sr)
    assert called["count"] == 0
    assert 0.45 <= len(out) / float(sr) <= 0.56
    assert float(np.max(np.abs(out[-int(0.04 * sr) :]))) < 0.02

