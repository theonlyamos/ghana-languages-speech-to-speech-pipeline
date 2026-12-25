"""CPU unit tests for Wave 2 Acoustic Pseudo-Tone Distillation Bootstrap Kit
(`scripts/twi_tone_bootstrap.py`).

Run:
  pytest tests/test_twi_tone_bootstrap.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import twi_tone_bootstrap as T  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Wiktionary IPA & Wikitext Parser Tests
# ---------------------------------------------------------------------------
def test_parse_ipa_tone_sequence_acute_grave_downstep_and_syllabic_nasals():
    # Classic Asante Wiktionary entry: abɔfra
    assert T.parse_ipa_tone_sequence("[à.bɔ̀.frá]") == ["L", "L", "H"]

    # Explicit downstep symbols (ꜜ, ↓, !) before high-toned syllables/vowels
    assert T.parse_ipa_tone_sequence("[à.bɔ́.ꜜbɔ́]") == ["L", "H", "!H"]
    assert T.parse_ipa_tone_sequence("[á.bꜜɔ́.kà]") == ["H", "!H", "L"]
    assert T.parse_ipa_tone_sequence("[á.↓bá.↓ká]") == ["H", "!H", "!H"]
    assert T.parse_ipa_tone_sequence("/á.!bá/") == ["H", "!H"]

    # Macron after H in Akan Wiktionary marks downstepped H (e.g., kasa noun)
    assert T.parse_ipa_tone_sequence("[kʰá̙.sā̙]") == ["H", "!H"]
    assert T.parse_ipa_tone_sequence("/ò̙.jà̙.ɹì̙.sá̙.fū̙.ò̙/") == ["L", "L", "L", "H", "!H", "L"]

    # Syllabic nasals and syllabic liquids (ɲ̩́, ǹ̩, ḿ̩, ɹ̩́, ɹ̩̀)
    assert T.parse_ipa_tone_sequence("/à̙.bã̙́.ɲ̩́/") == ["L", "H", "H"]
    assert T.parse_ipa_tone_sequence("[à.pʰɔ̀.ǹ̩.t͡ɕʰɹ̩́.è.nè]") == ["L", "L", "L", "H", "L", "L"]
    assert T.parse_ipa_tone_sequence("[ɜ̀.d͡ʑʉ̀.mɜ̃́.ḿ̩ tʰɪ̀ sẽ̞́.ɲ̩́]") == ["L", "L", "H", "H", "L", "H", "H"]

    # Contour diacritics (circumflex = HL, caron = LH) and Chao tone letters
    assert T.parse_ipa_tone_sequence("[bì̘.sâ̘ː]") == ["L", "H", "L"]
    assert T.parse_ipa_tone_sequence("[kʰɹ̀.ǎ̙ː]") == ["L", "L", "H"]
    assert T.parse_ipa_tone_sequence("[mĩ˨fi˦]") == ["L", "H"]
    assert T.parse_ipa_tone_sequence("[mĩ˨fi˨]") == ["L", "L"]

    # Non-syllabic glide (ì̯ before à) does not double-count the syllable tone
    assert T.parse_ipa_tone_sequence("[è.d͡ʑà.nã́ɲ.bì̯à]") == ["L", "L", "H", "L"]


def test_parse_wiktionary_akan_wikitext_multi_language_and_dialects():
    sample_abofra = """
==Akan==
===Pronunciation===
* {{IPA|ak|[à.bɔ̀.frá]|a=Asante}}
===Noun===
{{ak-head|noun|head=àbɔ̀frá|pl=mmɔfra|lect=Twi}}
"""
    entries = T.parse_wiktionary_akan_wikitext("abɔfra", sample_abofra)
    assert len(entries) == 1
    assert entries[0]["orthography"] == "abɔfra"
    assert entries[0]["dialect"] == "Asante"
    assert entries[0]["ipa_toned"] == "[à.bɔ̀.frá]"
    assert entries[0]["tone_sequence"] == ["L", "L", "H"]

    # Multi-language page: must ignore ==Ewe== and ==Albanian== IPA templates
    sample_multilang = """
==Akan==
===Pronunciation===
* {{IPA|ak|/à̙.bó̙/|[à.bɔ́]|a=Asante}} {{qual|perfect}}
===Verb===
{{ak-head|verb form}}

==Ewe==
===Pronunciation===
* {{ee-IPA|àbɔ̌}}
* {{IPA|ee|/à.bɔ̌/}}

==Albanian==
===Pronunciation===
* {{IPA|sq|/aˈbɔ/}}
"""
    e_abo = T.parse_wiktionary_akan_wikitext("abɔ", sample_multilang)
    assert len(e_abo) == 1
    assert e_abo[0]["ipa_toned"] == "[à.bɔ́]"
    assert e_abo[0]["ipa_phonemic"] == "/à̙.bó̙/"
    assert e_abo[0]["tone_sequence"] == ["L", "H"]
    assert e_abo[0]["qualifier"] == "perfect"

    # Inline modifiers `<a:Asante><qq:noun>` and multi-dialect splitting `a=Akuapem,Fante`
    sample_kasa = """
==Akan==
===Pronunciation===
* {{IPA|ak|[kʰá̙.sā̙]<a:Asante><qq:noun>}}
* {{IPA|ak|[kʰà̙.sà̙]<a:Asante><qq:verb>}}
* {{IPA|ak|/á̘.ɕì̙/|a=Akuapem,Fante}}
"""
    e_kasa = T.parse_wiktionary_akan_wikitext("kasa", sample_kasa)
    assert len(e_kasa) == 4
    by_pair = {(e["dialect"], e["qualifier"]): e["tone_sequence"] for e in e_kasa}
    assert by_pair[("Asante", "noun")] == ["H", "!H"]
    assert by_pair[("Asante", "verb")] == ["L", "L"]
    assert by_pair[("Akuapem", None)] == ["H", "L"]
    assert by_pair[("Fante", None)] == ["H", "L"]

    # Split page title normalization: `a/languages A to L` -> `a`
    sample_a = "==Akan==\n===Pronunciation===\n* {{IPA|ak|/á̙.à̙/|[â̙ː]|a=Asante}}\n"
    e_a = T.parse_wiktionary_akan_wikitext("a/languages A to L", sample_a)
    assert len(e_a) == 1
    assert e_a[0]["orthography"] == "a"
    assert e_a[0]["tone_sequence"] == ["H", "L"]


def test_fetch_wiktionary_offline_graceful_handling(tmp_path: Path):
    class FailingSession:
        def get(self, *args, **kwargs):
            raise ConnectionError("network unreachable in offline sandbox")

    out_path = tmp_path / "should_not_write.json"
    res = T.fetch_wiktionary_akan_tones(
        output_path=out_path,
        session=FailingSession(),
        delay_s=0.0,
        max_retries=1,
        base_backoff_s=0.0,
        raise_on_error=False,
    )
    assert res["ok"] is False
    assert "ConnectionError" in res["error"]
    assert res["entries"] == []
    assert not out_path.exists()


def test_populated_wiktionary_json_if_present():
    if not T.DEFAULT_WIKTIONARY_JSON.exists():
        pytest.skip("Offline run: wiktionary_akan_tones.json not populated")
    data = json.loads(T.DEFAULT_WIKTIONARY_JSON.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["pages_scanned"] >= 200
    assert data["entry_count"] >= 200
    entries = data["entries"]
    assert any(
        e["orthography"] == "abɔfra"
        and e["dialect"] == "Asante"
        and e["ipa_toned"] == "[à.bɔ̀.frá]"
        and e["tone_sequence"] == ["L", "L", "H"]
        for e in entries
    )
    assert any(
        e["orthography"] == "kasa" and e["tone_sequence"] == ["H", "!H"]
        for e in entries
    )


# ---------------------------------------------------------------------------
# 2. 3-State Akan Surface-Tone Viterbi / HMM Decoder Tests
# ---------------------------------------------------------------------------
def _synth_terraced_contour(
    tones: list[str],
    times: list[float],
    *,
    slope: float = -1.6,
    intercept: float = 0.0,
    mu_h: float = 2.0,
    mu_l: float = -2.0,
    downstep_st: float = 1.75,
    l_terrace_factor: float = 0.25,
    noise_sd: float = 0.0,
    seed: int = 42,
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    t0 = times[0]
    d = 0
    obs: list[tuple[float, float]] = []
    for t, tone in zip(times, tones):
        if tone == "!H":
            d += 1
            base = mu_h - d * downstep_st
        elif tone == "H":
            base = mu_h - d * downstep_st
        elif tone == "L":
            base = min(mu_l - l_terrace_factor * d * downstep_st, (mu_h - d * downstep_st) - 1.5)
        else:
            raise ValueError(tone)
        val = base + intercept + slope * (t - t0)
        if noise_sd > 0.0:
            val += float(rng.normal(0.0, noise_sd))
        obs.append((float(t), float(val)))
    return obs


def test_viterbi_recovers_hlh_downstep_l_with_strong_downdrift():
    # 5-syllable terraced H L H !H L under strong -1.8 st/s phrase downdrift
    gold_5 = ["H", "L", "H", "!H", "L"]
    times_5 = [0.0, 0.5, 1.0, 1.5, 2.0]
    obs_5 = _synth_terraced_contour(gold_5, times_5, slope=-1.8)
    res_5 = T.decode_akan_tones_viterbi(obs_5)
    assert res_5["tones"] == gold_5
    assert res_5["terrace_levels"] == [0, 0, 0, 1, 1]
    assert -2.0 <= res_5["slope_st_per_s"] <= -1.4

    # 7-syllable terraced H L H !H L H L under -1.8 st/s downdrift:
    # Verify explicitly that the late-phrase H (idx 5) is LOWER in absolute semitones
    # than the early-phrase L (idx 1), yet the decoder recovers every tone accurately!
    gold_7 = ["H", "L", "H", "!H", "L", "H", "L"]
    times_7 = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6]
    obs_7 = _synth_terraced_contour(gold_7, times_7, slope=-1.8, noise_sd=0.15, seed=7)
    early_l_f0 = obs_7[1][1]
    late_h_f0 = obs_7[5][1]
    assert late_h_f0 < early_l_f0 - 1.5, (
        f"Test setup check failed: late H ({late_h_f0:.2f}) should be well below early L ({early_l_f0:.2f})"
    )

    res_7 = T.decode_akan_tones_viterbi(obs_7)
    assert res_7["tones"] == gold_7
    assert res_7["terrace_levels"] == [0, 0, 0, 1, 1, 1, 1]
    assert -2.0 <= res_7["slope_st_per_s"] <= -1.5


def test_viterbi_terracing_subsequent_h_and_chained_downsteps():
    # Non-zero phrase start time (4.2 s) + chained downsteps + sustained terraced H tones
    gold = ["H", "!H", "H", "!H", "H", "L"]
    times = [4.2, 4.5, 4.8, 5.1, 5.4, 5.7]
    obs = _synth_terraced_contour(gold, times, slope=-1.2, noise_sd=0.1, seed=11)
    res = T.decode_akan_tones_viterbi(obs)
    assert res["tones"] == gold
    assert res["terrace_levels"] == [0, 1, 1, 2, 2, 2]

    # Pure terracing with zero phrase declination (slope = 0.0)
    obs_flat_drift = _synth_terraced_contour(["H", "L", "H", "!H", "L"], [0.0, 0.3, 0.6, 0.9, 1.2], slope=0.0)
    res_flat_drift = T.decode_akan_tones_viterbi(obs_flat_drift)
    assert res_flat_drift["tones"] == ["H", "L", "H", "!H", "L"]
    assert res_flat_drift["terrace_levels"] == [0, 0, 0, 1, 1]


def test_viterbi_enforces_akan_transition_constraints():
    # 1) !H must NEVER be utterance-initial regardless of initial F0 level
    for f0_init in (-4.0, -2.0, -0.2, 0.0, 0.25, 0.5, 2.0, 4.0):
        res_single = T.decode_akan_tones_viterbi([(0.0, f0_init)])
        assert res_single["tones"][0] in ("H", "L")
        assert res_single["tones"][0] != "!H"

        res_pair = T.decode_akan_tones_viterbi([(0.0, f0_init), (0.3, -2.0), (0.6, 2.0)])
        assert res_pair["tones"][0] != "!H"

    # 2) !H must NEVER immediately follow L (even on a step-up into the downstep F0 band)
    step_up_obs = [
        (0.0, -2.2),
        (0.3, 0.25),   # mid-level step-up after L: must decode as H or L, NEVER !H
        (0.6, -2.1),
        (0.9, 0.30),
        (1.2, -2.0),
    ]
    res_up = T.decode_akan_tones_viterbi(step_up_obs)
    assert res_up["tones"][0] != "!H"
    for prev_t, curr_t in zip(res_up["tones"], res_up["tones"][1:]):
        assert not (prev_t == "L" and curr_t == "!H")

    # 3) Sweep 30 random noisy contours and assert constraints hold universally
    rng = np.random.default_rng(123)
    for _ in range(30):
        n = int(rng.integers(2, 10))
        times = np.cumsum(rng.uniform(0.15, 0.5, size=n))
        vals = rng.uniform(-5.0, 5.0, size=n)
        decoded = T.decode_akan_tones_viterbi(list(zip(times, vals)))["tones"]
        assert decoded[0] != "!H"
        for prev_t, curr_t in zip(decoded, decoded[1:]):
            assert not (prev_t == "L" and curr_t == "!H")


def test_hmm_downstep_emission_mean_separated_from_h():
    """!H emission mean should be lower than H by 0.5 * downstep_st (Audit #1)."""
    cfg = T.AkanViterbiConfig()
    means = T._build_terrace_means(cfg)
    for d in range(cfg.max_downsteps + 1):
        mu_h = means[d, 0]
        mu_dh = means[d, 2]
        assert mu_dh < mu_h, f"!H mean should be < H mean at terrace {d}"
        assert abs(mu_dh - (mu_h - 0.5 * cfg.downstep_st)) < 1e-9


def test_hmm_downstep_transition_priors_raised():
    """!H transition priors should be raised while preserving legality (Audit #1 & #2)."""
    cfg = T.AkanViterbiConfig()
    assert cfg.trans_from_h[2] == 0.28
    assert cfg.trans_from_downstep_h[2] == 0.22
    assert cfg.init_probs[2] == 0.0
    assert cfg.trans_from_l[2] == 0.0


def test_viterbi_slope_clamping_monotone_and_nan_handling():
    # Steep negative contour must clamp slope to [-2.0, 0.0]
    steep_obs = [(0.0, 6.0), (0.5, 2.0), (1.0, -2.0), (1.5, -6.0)]
    res_steep = T.decode_akan_tones_viterbi(steep_obs)
    assert -2.0 <= res_steep["slope_st_per_s"] <= 0.0

    # Rising contour must clamp slope to <= 0.0
    rising_obs = [(0.0, -2.0), (0.5, 0.0), (1.0, 2.0), (1.5, 4.0)]
    res_rise = T.decode_akan_tones_viterbi(rising_obs)
    assert -2.0 <= res_rise["slope_st_per_s"] <= 0.0

    # Monotone speaker-normalized all-H and all-L phrases stay anchored
    assert T.decode_akan_tones_viterbi([(0.0, 2.1), (0.3, 2.0), (0.6, 1.95), (0.9, 2.05)])["tones"] == [
        "H", "H", "H", "H"
    ]
    assert T.decode_akan_tones_viterbi([(0.0, -2.1), (0.3, -2.0), (0.6, -1.95), (0.9, -2.05)])["tones"] == [
        "L", "L", "L", "L"
    ]

    # Empty and NaN/None gaps preserve indexing cleanly
    assert T.decode_akan_tones_viterbi([])["tones"] == []
    assert T.decode_akan_tones_viterbi([(0.0, None), (0.3, float("nan"))])["tones"] == [None, None]

    with_gap = [(0.0, 2.0), (0.4, None), (0.8, -2.0), (1.2, 2.0)]
    res_gap = T.decode_akan_tones_viterbi(with_gap)
    assert len(res_gap["tones"]) == 4
    assert res_gap["tones"][1] is None
    assert [res_gap["tones"][0], res_gap["tones"][2], res_gap["tones"][3]] == ["H", "L", "H"]


# ---------------------------------------------------------------------------
# 3. Deterministic Tone-Notation Serializer Tests (Unicode & ASCII)
# ---------------------------------------------------------------------------
def test_find_akan_tbu_positions_vowels_and_syllabic_nasals():
    def tbu_chars(word: str) -> list[str]:
        return [word[i] for i in T.find_akan_tbu_positions(word)]

    assert tbu_chars("abɔfra") == ["a", "ɔ", "a"]
    assert tbu_chars("mmofra") == ["m", "o", "a"]
    assert tbu_chars("nnipa") == ["n", "i", "a"]
    assert tbu_chars("ananse") == ["a", "a", "n", "e"]
    assert tbu_chars("aban") == ["a", "a", "n"]
    assert tbu_chars("fam") == ["a", "m"]
    assert tbu_chars("nyinaa") == ["i", "a", "a"]  # `ny` before vowel is palatal onset
    assert tbu_chars("akonnwa") == ["a", "o", "n", "a"]  # first `n` syllabic, `nw` onset
    assert tbu_chars("Ɛyɛ") == ["Ɛ", "ɛ"]


def test_apply_and_strip_surface_tones_roundtrip_unicode_and_ascii():
    # Exact formatting checks
    assert T.apply_surface_tones("abɔfra", ["L", "L", "H"], style="unicode") == "àbɔ̀frá"
    assert T.apply_surface_tones("abɔfra", ["L", "L", "H"], style="ascii") == "a:Lbɔ:Lfra:H"
    assert T.apply_surface_tones("kasa", ["H", "!H"], style="unicode") == "kásáꜜ"
    assert T.apply_surface_tones("kasa", ["H", "!H"], style="ascii") == "ka:Hsa:!H"

    # Explicit ɛ/ɔ + syllabic m/n + uppercase + punctuation round-trip tests
    test_phrases = [
        "abɔfra",
        "Ɛyɛ fɛ, Ɔbaa kɔkɔɔ.",
        "Mmofra ne nnipa nam kwan so wɔ fam.",
        "Ananse wɔ aban mu; mpaboa ne ntoma sisi hɔ.",
        "Maamefoɔ bi gyina afuom. Wɔn nyinaa abɔ duku. Nkwadaa nso hyehyɛ wɔn akyi.",
    ]
    pattern = ["H", "L", "H", "!H", "L", None]

    for phrase in test_phrases:
        n_tbu = len(T.find_akan_tbu_positions(phrase))
        tones = [pattern[i % len(pattern)] for i in range(n_tbu)]
        for style in ("unicode", "ascii"):
            toned = T.apply_surface_tones(phrase, tones, style=style, strict=True)
            assert toned != phrase
            restored = T.strip_surface_tones(toned)
            assert restored == phrase
            assert T.strip_surface_tones(toned, style=style) == phrase

    # Verify Unicode marks actually landed on ɛ, ɔ, and syllabic m/n
    toned_nasal = T.apply_surface_tones("mmɔfra nnipa ɛnɛ", ["L", "L", "H", "L", "H", "L", "H", "!H"], style="unicode")
    assert "m\u0300" in toned_nasal  # syllabic m̀
    assert "ɔ\u0300" in toned_nasal  # ɔ̀
    assert "ǹ" in toned_nasal        # syllabic ǹ
    assert "ɛ\u0301" in toned_nasal  # ɛ́
    assert T.DOWNSTEP_SIGN in toned_nasal
    assert T.strip_surface_tones(toned_nasal) == "mmɔfra nnipa ɛnɛ"

    # Error handling for strict length mismatch & invalid labels
    with pytest.raises(ValueError):
        T.apply_surface_tones("abɔfra", ["L", "H"], strict=True)
    with pytest.raises(ValueError):
        T.apply_surface_tones("abɔfra", ["L", "X", "H"])
    with pytest.raises(ValueError):
        T.apply_surface_tones("abɔfra", ["L", "L", "H"], style="unknown")


# ---------------------------------------------------------------------------
# 4. Amos Calibration Kit Generator Tests (Zero Fante Leakage)
# ---------------------------------------------------------------------------
def test_export_amos_calibration_kit_zero_fante_and_schema(tmp_path: Path):
    ceiling_out = tmp_path / "amos_human_ceiling_15.json"
    template_out = tmp_path / "amos_syllable_calibration_template.json"

    kit = T.export_amos_calibration_kit(
        eval_sentences_path=T.DEFAULT_EVAL_SENTENCES,
        ceiling_output_path=ceiling_out,
        template_output_path=template_out,
        wiktionary_json_path=None,
    )
    assert ceiling_out.exists()
    assert template_out.exists()

    ceiling = json.loads(ceiling_out.read_text(encoding="utf-8"))
    template = json.loads(template_out.read_text(encoding="utf-8"))

    sents = ceiling["sentences"]
    assert len(sents) == 15
    selected_ks = {int(s["k"]) for s in sents}
    assert len(selected_ks) == 15

    # Zero Fante leakage (both by audited k set and lexical Fante detector)
    assert selected_ks.isdisjoint(T.FANTE_EXCLUDED_K)
    assert selected_ks.isdisjoint({11, 27, 96, 137, 138, 159})
    for s in sents:
        assert not T.is_fante_text(s["text"]), f"Fante leaked in k={s['k']}: {s['text']}"
        assert not T.detect_text_corruptions(s["text"]), f"Corruption in k={s['k']}: {s['text']}"

    # Zero flat real speakers or severe corrupted clips
    assert selected_ks.isdisjoint(T.FLAT_SPEAKER_EXCLUDED_K)
    assert selected_ks.isdisjoint(T.CORRUPTED_EXCLUDED_K)

    # All 6 roadmap core expressive Asante anchors must be selected first
    assert set(T.CORE_EXPRESSIVE_ASANTE_K).issubset(selected_ks)
    assert [s["recording_index"] for s in sents] == list(range(1, 16))
    assert all(s["estimated_tbu_count"] > 20 for s in sents)

    # Validate 60-syllable (20 H, 20 L, 20 !H) calibration template schema
    assert template["total_syllables"] == 60
    assert template["target_counts"] == {"H": 20, "L": 20, "!H": 20}
    items = template["items"]
    assert len(items) == 60
    bucket_counts = Counter(item["target_tone_bucket"] for item in items)
    assert bucket_counts == {"H": 20, "L": 20, "!H": 20}
    slot_ids = [item["slot_id"] for item in items]
    assert len(set(slot_ids)) == 60

    required_fields = {
        "slot_id",
        "target_tone_bucket",
        "audio_path",
        "utterance_text",
        "word_text",
        "syllable_text",
        "start_s",
        "end_s",
        "vowel_nucleus_time_s",
        "f0_st_norm",
        "prev_syllable_tone",
        "amos_gold_tone",
        "amos_confidence",
    }
    for item in items:
        assert required_fields.issubset(item.keys())
        assert item["amos_gold_tone"] is None
    assert kit["ceiling"]["selection_summary"]["selected_count"] == 15


def test_generated_calibration_kit_artifacts_on_disk():
    assert T.DEFAULT_AMOS_CEILING_JSON.exists()
    assert T.DEFAULT_AMOS_TEMPLATE_JSON.exists()

    ceiling = json.loads(T.DEFAULT_AMOS_CEILING_JSON.read_text(encoding="utf-8"))
    template = json.loads(T.DEFAULT_AMOS_TEMPLATE_JSON.read_text(encoding="utf-8"))

    selected_ks = {int(s["k"]) for s in ceiling["sentences"]}
    assert len(selected_ks) == 15
    assert selected_ks.isdisjoint({11, 27, 96, 137, 138, 159})
    assert template["total_syllables"] == 60
    assert Counter(item["target_tone_bucket"] for item in template["items"]) == {
        "H": 20,
        "L": 20,
        "!H": 20,
    }


def test_parselmouth_end_to_end_terraced_waveform():
    pytest.importorskip("parselmouth")
    pytest.importorskip("scipy")

    # Synthesize a 5-syllable voiced harmonic phrase matching H L H !H L
    # with strong downdrift (-1.5 st/s) and verify Parselmouth -> Viterbi recovery.
    sr = 16000
    syl_dur = 0.22
    gap_dur = 0.14
    gold = ["H", "L", "H", "!H", "L"]
    base_st = [2.2, -2.0, 2.2, 0.4, -2.2]
    slope = -1.5
    f0_ref = 165.0

    chunks = [np.zeros(int(0.08 * sr), dtype=np.float32)]
    t_cur = 0.08
    for st in base_st:
        f0_hz = f0_ref * (2.0 ** ((st + slope * (t_cur - 0.08)) / 12.0))
        n = int(syl_dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        sig = sum((1.0 / h) * np.sin(2.0 * np.pi * f0_hz * h * t) for h in range(1, 10))
        sig /= np.max(np.abs(sig)) + 1e-8
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.2
        chunks.append((0.3 * sig * env).astype(np.float32))
        chunks.append(np.zeros(int(gap_dur * sr), dtype=np.float32))
        t_cur += syl_dur + gap_dur
    wav = np.concatenate(chunks)

    obs = T.extract_vowel_nuclei_f0(wav, sr=sr)
    assert len(obs) == len(gold)
    decoded = T.decode_akan_tones_viterbi(obs)
    assert decoded["tones"] == gold
    assert decoded["terrace_levels"] == [0, 0, 0, 1, 1]
    assert -2.0 <= decoded["slope_st_per_s"] <= -1.0

