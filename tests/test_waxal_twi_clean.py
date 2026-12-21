"""CPU unit tests for scripts/waxal_twi_clean.py (no network or model downloads).
Run: python -m pytest tests/test_waxal_twi_clean.py -v"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import waxal_twi_clean as W  # noqa: E402


def _make_mock_vocab() -> tuple[dict[str, int], dict[int, str], int]:
    chars = ["<blank>"] + list("abcdefghijklmnopqrstuvwxyz'-")
    vocab = {c: i for i, c in enumerate(chars)}
    id2tok = {i: c for c, i in vocab.items()}
    return vocab, id2tok, 0


def _build_synthetic_emission(
    words: list[str],
    word_spans_sec: list[tuple[float, float]],
    total_dur_sec: float,
    vocab: dict[str, int],
    blank_id: int = 0,
    fps: float = 50.0,
    corrupt_word_indices: set[int] | None = None,
) -> np.ndarray:
    """Create crisp log-prob CTC emissions placing each word cleanly inside its time span."""
    T = int(round(total_dur_sec * fps))
    V = len(vocab)
    em = np.full((T, V), -12.0, dtype=np.float32)
    em[:, blank_id] = -0.01  # default silence = blank

    corrupt = corrupt_word_indices or set()
    wrong_id = vocab["z"]

    for w_idx, (word, (t0, t1)) in enumerate(zip(words, word_spans_sec)):
        rom = W.romanize_twi_word(word, vocab)
        if not rom:
            continue
        f0 = max(0, int(round(t0 * fps)))
        f1 = min(T, int(round(t1 * fps)))
        if f1 <= f0:
            continue
        # Distribute each character cleanly with 1 blank frame between repeated adjacent chars
        seq_ids = [wrong_id if w_idx in corrupt else vocab[ch] for ch in rom]
        expanded: list[int] = []
        for i, cid in enumerate(seq_ids):
            if i > 0 and cid == seq_ids[i - 1]:
                expanded.append(blank_id)
            expanded.append(cid)

        span_len = f1 - f0
        for j, tok_id in enumerate(expanded):
            sf = f0 + int(math.floor(j * span_len / len(expanded)))
            ef = f0 + int(math.floor((j + 1) * span_len / len(expanded)))
            ef = max(sf + 1, min(ef, f1))
            em[sf:ef, :] = -12.0
            em[sf:ef, tok_id] = -0.01
    return em


class MockAligner:
    def __init__(self, emission: np.ndarray, vocab: dict[str, int], id2tok: dict[int, str], blank_id: int = 0):
        self.emission = emission
        self.vocab = vocab
        self.id2tok = id2tok
        self.blank_id = blank_id

    def get_emissions(self, wav_16k: np.ndarray) -> np.ndarray:
        return self.emission


def test_excluded_waxal_twi_ids():
    assert "twi_898" in W.EXCLUDED_WAXAL_TWI_IDS
    assert "twi_50" in W.EXCLUDED_WAXAL_TWI_IDS
    assert len(W.EXCLUDED_WAXAL_TWI_IDS) == 2


def test_clean_waxal_text_all_audio_verified_rules():
    # 1. Spoken bracket exceptions preserved BEFORE stripping other [...]
    assert W.clean_waxal_text("Ɛno bɛdi simma [du] ansa na woaduru hɔ.") == "Ɛno bɛdi simma du ansa na woaduru hɔ."
    assert (
        W.clean_waxal_text("Queen Elizabeth [II] wɔ Ɛbɔ bosome mu.")
        == "Queen Elizabeth a ɔtɔ so mmienu wɔ Ɛbɔ bosome mu."
    )
    # Non-exception [II] where external Twi ordinal already exists IS stripped
    assert (
        W.clean_waxal_text("Ɔhemmaa Elizabeth [II] a ɔtɔ so mmienu no.")
        == "Ɔhemmaa Elizabeth a ɔtɔ so mmienu no."
    )

    # 2. General unspoken [...] prompt glosses stripped cleanly
    assert (
        W.clean_waxal_text("[10] Du [×] ahodoɔ [10] du [=] ma yɛn [100] ɔha.")
        == "Du ahodoɔ du ma yɛn ɔha."
    )
    assert W.clean_waxal_text("Wiem bɛyɛ [-6°C] asukɔtwea nsia.") == "Wiem bɛyɛ asukɔtwea nsia."
    assert W.clean_waxal_text("Yɛfrɛ [ii-sii-gyi] ECG foɔ no.") == "Yɛfrɛ ECG foɔ no."

    # 3. URL stripped
    assert (
        W.clean_waxal_text("Kɔ https://www.google.com.gh/maps hɔ na hwɛ kwan no.")
        == "Kɔ hɔ na hwɛ kwan no."
    )

    # 4. Unspoken numeric/empty parens stripped
    assert W.clean_waxal_text("Mmaa (2) ne mmarima (1st) () wɔ ha.") == "Mmaa ne mmarima wɔ ha."

    # 5. Unspoken redundant acronym parens stripped; spoken acronyms unwrapped
    assert W.clean_waxal_text("Sii-Pii-pi (CPP) ne (UEW) ne (UN) ne (ECG) ne (UK) ne (MMT).") == "Sii-Pii-pi ne ne ne ne ne."
    assert W.clean_waxal_text("(NPP) Ɛɛn-Pii-Pi ne (NDC) ɛɛn-dii-si.") == "Ɛɛn-Pii-Pi ne ɛɛn-dii-si."
    assert W.clean_waxal_text("NDC) Ɛɛn-Dii-Si amanyɔkuo no.") == "Ɛɛn-Dii-Si amanyɔkuo no."
    assert W.clean_waxal_text("Kentucky Fried Chicken (KFC) yɛ dɛ.") == "Kentucky Fried Chicken KFC yɛ dɛ."

    # 6. Unspoken numbered list prefixes stripped, while inline spoken digits (37, N1, COVID-19) stay
    raw_list = "1. Da kɛseɛ bɛba.\n2. Nsuo bɛtɔ. 3. Kɔ 37 ayaresabea wɔ N1 so wɔ COVID-19 berɛ mu."
    assert (
        W.clean_waxal_text(raw_list, keep_newlines=True)
        == "Da kɛseɛ bɛba.\nNsuo bɛtɔ. Kɔ 37 ayaresabea wɔ N1 so wɔ COVID-19 berɛ mu."
    )
    assert (
        W.clean_waxal_text(raw_list, keep_newlines=False)
        == "Da kɛseɛ bɛba. Nsuo bɛtɔ. Kɔ 37 ayaresabea wɔ N1 so wɔ COVID-19 berɛ mu."
    )

    # 7. Lookalikes (ↄ/Ↄ), invisible chars (\xa0, \u200b, \t), curly quotes, backtick, en-dash, backslash, stray punct spaces
    messy = "\u2183fa\xa0bɔ\u2184lo\u200b\t‘yoo’\xa0`na`\xa0“pa”\xa0–\\a , b ."
    assert W.clean_waxal_text(messy, keep_newlines=False) == "Ɔfa bɔɔlo 'yoo' 'na' \"pa\" -a, b."


def test_split_units_and_long_clause_splitting():
    text = "Asɛm a ɛdi kan.\n\nAsɛm a ɛtɔ so mmienu! Asɛm a ɛtɔ so mmiɛnsa?\nAwieiɛ."
    assert W.split_units(text) == [
        "Asɛm a ɛdi kan.",
        "Asɛm a ɛtɔ so mmienu!",
        "Asɛm a ɛtɔ so mmiɛnsa?",
        "Awieiɛ.",
    ]

    # Short sentence untouched
    short = "Wiem nsakraeɛ ho nkaebɔ."
    assert W.split_long_unit_by_clause(short, max_chars=210) == [short]

    # Long sentence split on clause delimiters (, ; :) and greedily packed <= max_chars
    c1 = "Akwadaa no kɔɔ sukuu anɔpa yi wɔ Kumasi mantam mu hɔ,"
    c2 = "na ɔhyiaa ne nnamfonom nyinaa wɔ abɔnten hɔ;"
    c3 = "wɔdii agorɔ pii ansa na wɔrekɔ dan mu:"
    c4 = "na akyerɛkyerɛfoɔ no ani gyee wɔn ho paa ara."
    long_sent = f"{c1} {c2} {c3} {c4}"
    assert len(long_sent) > 120
    parts = W.split_long_unit_by_clause(long_sent, max_chars=120)
    assert len(parts) >= 2
    assert all(len(p) <= 120 for p in parts)
    assert " ".join(parts) == long_sent


def test_romanize_ctc_align_and_cer():
    vocab, id2tok, blank_id = _make_mock_vocab()
    assert W.romanize_twi_word("Bɔↄlo-ɛyɛ!", vocab) == "boolo-eye"
    assert W.romanize_twi_word("Ɛnnɛ", vocab) == "enne"

    words = ["maakye", "bɔɔlo", "ɛyɛ"]
    spans = [(0.5, 1.3), (1.8, 2.6), (3.0, 3.6)]
    em = _build_synthetic_emission(words, spans, total_dur_sec=4.2, vocab=vocab, blank_id=blank_id, fps=50.0)

    aligned = W.ctc_forced_align(em, words, vocab, blank_id)
    assert aligned is not None
    assert len(aligned) == 3
    assert [a["word"] for a in aligned] == words
    assert [a["rom"] for a in aligned] == ["maakye", "boolo", "eye"]
    for a, (t0, t1) in zip(aligned, spans):
        # Frame accuracy within 1 frame (20 ms) of ground truth
        assert abs(a["start_frame"] / 50.0 - t0) <= 0.04
        assert abs(a["end_frame"] / 50.0 - t1) <= 0.04
        assert a["score"] > -0.5

    # Greedy decode & exact CER == 0.0 on clean emission
    assert W.greedy_decode_segment(em, id2tok, blank_id) == "maakyebooloeye"
    assert W.char_edit_distance("maakye", "makye") == 1
    assert W.romanized_ctc_cer(em, "Maakye bɔɔlo ɛyɛ.", vocab, id2tok, blank_id) == 0.0

    # Impossible alignment (too few frames for repeated characters) returns None
    tiny_em = np.zeros((2, len(vocab)), dtype=np.float32)
    assert W.ctc_forced_align(tiny_em, ["maakye"], vocab, blank_id) is None


def test_rms_silence_midpoint_and_loudness_normalization():
    sr = 24000
    # 0.0-1.0 s tone (-34 dBFS), 1.0-2.0 s silence, 2.0-3.0 s tone (-34 dBFS)
    t1 = np.arange(sr, dtype=np.float32) / sr
    quiet_amp = 10.0 ** (-34.0 / 20.0) * math.sqrt(2.0)  # sine RMS == -34 dBFS
    tone = (quiet_amp * np.sin(2.0 * np.pi * 300.0 * t1)).astype(np.float32)
    sil = np.zeros(sr, dtype=np.float32)
    wav = np.concatenate([tone, sil, tone])

    f_db, dt = W.compute_rms_db_10ms(wav, sr)
    assert abs(dt - 0.01) < 1e-6
    cut_t, margin_ms = W.find_silence_midpoint(f_db, dt, 0.9, 2.1, speech_thr=-52.0)
    assert abs(cut_t - 1.5) < 0.03
    assert margin_ms >= 480.0

    # Loudness normalization raises active speech (-34 dBFS) to -24 dBFS, ignoring silent middle
    normed = W.normalize_loudness(wav, target_rms_dbfs=-24.0, peak_limit_dbfs=-1.0)
    active_rms = float(np.sqrt(np.mean(normed[:sr] ** 2)))
    active_dbfs = 20.0 * math.log10(active_rms)
    assert abs(active_dbfs - (-24.0)) < 0.2
    assert float(np.max(np.abs(normed))) <= 10.0 ** (-1.0 / 20.0) + 1e-5

    # Peak ceiling protects against clipping even if target_rms is pushed very high
    spiky = tone.copy()
    spiky[500] = 0.5
    capped = W.normalize_loudness(spiky, target_rms_dbfs=-3.0, peak_limit_dbfs=-1.0)
    assert float(np.max(np.abs(capped))) <= 10.0 ** (-1.0 / 20.0) + 1e-5

    # Pure silence returns silence cleanly (no NaN)
    zero_out = W.normalize_loudness(np.zeros(2400, dtype=np.float32))
    assert np.all(zero_out == 0.0)


def test_chunk_and_clean_waxal_clip_trim_clicks_chunk_cap_loudness_and_cer_gate():
    vocab, id2tok, blank_id = _make_mock_vocab()
    sr = 48000
    total_sec = 32.0
    n_samples = int(sr * total_sec)
    wav = np.zeros(n_samples, dtype=np.float32)

    # Leading mouse click at 0.35 s and trailing click at 31.4 s (both well outside speech!)
    wav[int(0.35 * sr) : int(0.37 * sr)] = 0.75
    wav[int(31.40 * sr) : int(31.42 * sr)] = -0.80

    # 3 sentences spanning 2.5..29.0 s (raw > 30 s, requires chunking <= 15.0 s)
    # Quiet Speaker 2 level (-32 dBFS) to test loudness normalization to -24 dBFS
    spk2_amp = 10.0 ** (-32.0 / 20.0) * math.sqrt(2.0)
    raw_text = (
        "[10] Maakye pa ara na wo ho te sɛn.\n"
        "Aduane yi yɛ dɛ paa wɔ Kumasi.\n"
        "Kɔ fie ntɛm na nsuo bɛtɔ."
    )
    cleaned_words = W.clean_waxal_text(raw_text, keep_newlines=False).split()
    # 3 sentences: 8 words (0..8), 7 words (8..15), 6 words (15..21) = 21 words total
    sent_groups = [(0, 8, 2.5, 10.5), (8, 15, 11.5, 19.5), (15, 21, 20.5, 28.5)]
    assert len(cleaned_words) == 21
    word_spans: list[tuple[float, float]] = []
    for w0, w1, t0, t1 in sent_groups:
        cnt = w1 - w0
        step = (t1 - t0) / cnt
        for j in range(cnt):
            ws = t0 + j * step + 0.05
            we = t0 + (j + 1) * step - 0.05
            word_spans.append((ws, we))
            s0, s1 = int(ws * sr), int(we * sr)
            t = np.arange(s1 - s0, dtype=np.float32) / sr
            wav[s0:s1] = spk2_amp * np.sin(2.0 * np.pi * 240.0 * t)

    em_clean = _build_synthetic_emission(cleaned_words, word_spans, total_sec, vocab, blank_id, fps=50.0)
    aligner = MockAligner(em_clean, vocab, id2tok, blank_id)

    chunks, stats = W.chunk_and_clean_waxal_clip(
        wav,
        sr,
        raw_text,
        "twi_test_001",
        aligner,
        target_sr=24000,
        max_chunk_sec=15.0,
        min_chunk_sec=1.0,
        pad_sec=0.12,
        max_ctc_cer=0.45,
        target_rms_dbfs=-24.0,
    )

    assert not stats["align_failed"]
    assert len(chunks) == 3  # each sentence is ~8.2 s, so 2 would exceed 15 s
    assert stats["n_chunks_kept"] == 3
    assert stats["n_dropped_cer"] == 0
    assert stats["n_dropped_dur"] == 0

    for ch in chunks:
        assert ch["orig_id"] == "twi_test_001"
        assert "\n" not in ch["text"]
        assert "[10]" not in ch["text"]
        assert 1.0 <= ch["dur"] <= 15.0
        assert ch["ctc_cer"] <= 0.05
        # Verify edge clicks (0.75 / -0.80) were trimmed out and active speech normalized to -24 dBFS
        assert float(np.max(np.abs(ch["wav"]))) < 0.25
        # Active speech RMS close to -24 dBFS
        f_db, _ = W.compute_rms_db_10ms(ch["wav"], 24000)
        active = f_db[f_db >= -50.0]
        assert len(active) > 10
        assert abs(float(np.median(active)) - (-24.0)) < 1.0

    # Now test CER quality gate: corrupt sentence 2's emissions -> chunk 2 dropped cleanly!
    em_bad = _build_synthetic_emission(
        cleaned_words, word_spans, total_sec, vocab, blank_id, fps=50.0,
        corrupt_word_indices=set(range(8, 14)),
    )
    chunks_gated, stats_gated = W.chunk_and_clean_waxal_clip(
        wav,
        sr,
        raw_text,
        "twi_test_002",
        MockAligner(em_bad, vocab, id2tok, blank_id),
        target_sr=24000,
        max_chunk_sec=15.0,
        max_ctc_cer=0.45,
    )
    assert len(chunks_gated) == 2
    assert stats_gated["n_dropped_cer"] == 1


def test_oversized_single_sentence_splits_at_internal_word_pause():
    vocab, id2tok, blank_id = _make_mock_vocab()
    sr = 16000
    # One single unpunctuated sentence lasting 24 s with a clear pause at 12.0..12.8 s
    words = [f"asɛm{chr(ord('a') + i)}" for i in range(12)]
    raw_text = " ".join(words) + "."
    word_spans = []
    wav = np.zeros(int(26.0 * sr), dtype=np.float32)
    amp = 0.08
    for i in range(12):
        t0 = 1.0 + i * 1.8 if i < 6 else 1.8 + i * 1.8  # extra 0.8 s gap between word 5 and 6
        t1 = t0 + 1.5
        word_spans.append((t0, t1))
        s0, s1 = int(t0 * sr), int(t1 * sr)
        t = np.arange(s1 - s0, dtype=np.float32) / sr
        wav[s0:s1] = amp * np.sin(2.0 * np.pi * 220.0 * t)

    em = _build_synthetic_emission(words, word_spans, 26.0, vocab, blank_id, fps=50.0)
    chunks, stats = W.chunk_and_clean_waxal_clip(
        wav,
        sr,
        raw_text,
        "twi_long_sent",
        MockAligner(em, vocab, id2tok, blank_id),
        target_sr=24000,
        max_chunk_sec=16.0,
        max_ctc_cer=0.45,
    )
    assert len(chunks) == 2
    assert all(ch["dur"] <= 16.0 for ch in chunks)
    # All words preserved across the two split chunks
    assert " ".join(ch["text"] for ch in chunks) == raw_text


def test_mms_aligner_sliding_window_stitching_without_model_download():
    aligner = W.MMSForcedAligner(lazy=True)
    aligner.model = object()  # prevent real load()
    aligner.vocab = {"<blank>": 0, "a": 1}
    aligner.id2tok = {0: "<blank>", 1: "a"}
    aligner.blank_id = 0

    calls: list[int] = []

    def fake_infer(seg: np.ndarray) -> np.ndarray:
        calls.append(len(seg))
        n_frames = int(round(len(seg) / aligner.sr * 50.0))
        return np.zeros((n_frames, 2), dtype=np.float32)

    aligner._infer_window = fake_infer  # type: ignore[method-assign]

    # 60 s audio at 16 kHz -> 30 s window, 2 s overlap (28 s stride) -> 3 windows stitched to exact 3000 frames
    wav_60s = np.zeros(60 * 16000, dtype=np.float32)
    em = aligner.get_emissions(wav_60s, window_sec=30.0, overlap_sec=2.0)
    assert len(calls) == 3
    assert em.shape == (3000, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
