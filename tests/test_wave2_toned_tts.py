"""CPU unit and smoke tests for Stage 3 Wave 2 Step 2.3 (100%-Toned Twi TTS & Kill-Gate 2.3)."""
from __future__ import annotations

import ast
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

    # Key Wave 2 Step 2.3 notebook invariants
    assert "ghana_sts/tts_stage3/wave2_tone/tts" in full_src
    assert "install-py313-patch" in full_src
    assert "check-tokenizer" in full_src
    assert "eval-kill-gate" in full_src
    assert "CU_CAP = 45.0" in full_src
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
