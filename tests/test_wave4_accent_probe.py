"""CPU unit tests for `scripts/wave4_accent_probe.py`.

Validates:
  1. Atomic-tone (`<|H|>/<|L|>`) & Chao-tone (`˥/˩`) conversions, roundtrip safety,
     `validate_ref_text_parity` across Arm 0 / Arm A / Arm B, and `normalize_for_match_wave4`.
  2. `register_arm_a_atomic_tokens` on BOTH `transformers 5.x` (`replace_extra_special_tokens`)
     and `transformers 4.x` (`replace_additional_special_tokens`) mocks — confirming all 7
     OmniVoice control tokens survive, IDs `151676/151677/151678`, and `Ɔ` is non-special.
  3. `assert_arm_a_tokenizer_invariants` passing on Eval-30 + CF-40 + `ref_text` (0 split-byte,
     0 `Mn` splits, 0 European-accented vowels, 100% exact roundtrip) AND rejecting split-byte,
     `Mn`, or European-vowel hijacks.
  4. `resize_and_init_arm_a_embeddings` exact deterministic math (`Ɔ == ɔ`, antipodal `<|H|>`
     vs `<|L|>` with cosine `-1.0` and norm `0.10 * mean_norm`, base rows untouched).
  5. `patch_rule_duration_estimator_for_atomic` preventing 3.0x weight inflation on `<|H|>/<|L|>`.
  6. 4-source zero-leakage exclusion (`build_wave4_exclusion_index` incl. `minimal_pairs_40.json`
     `twi_text`) + `filter_shared_step40_row` + `rewrite_omnivoice_shards_to_atomic`.
  7. Arm A Full-SFT config, Arm B `train_tts_f5.py` CLI flag verbatim validation & untoned
     duration frames, Decision Gate Matrix, and 7-clip matched ear-check WAV export.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_tts_f5 as F5  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402
import wave4_accent_probe as W4P  # noqa: E402


# ---------------------------------------------------------------------------
# Mock Tokenizers (Mirroring Transformers 5.x and 4.x Footguns) & Mock Model
# ---------------------------------------------------------------------------
class _MockQwenTokenizer5x:
    """Simulates `transformers 5.12.1` `Qwen2Tokenizer` on `checkpoint-45000` (len=151676),
    including the real 5.x footgun where omitting `replace_extra_special_tokens=False` wipes
    out OmniVoice's 7 existing `extra_special_tokens`!"""

    def __init__(self, *, inject_bad_token: str | None = None) -> None:
        self._base_size = W4P.OMNIVOICE_BASE_VOCAB_SIZE
        self._vocab: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}
        self._extra_specials: list[str] = list(W4P.OMNIVOICE_CONTROL_TOKENS)
        self._inject_bad_token = inject_bad_token

        # Populate core Akan characters & lowercase 'ɔ' at 145347
        self._vocab["ɔ"] = W4P.OMNIVOICE_LOWER_OPEN_O_ID
        self._id_to_tok[W4P.OMNIVOICE_LOWER_OPEN_O_ID] = "ɔ"
        for i, ctrl in enumerate(W4P.OMNIVOICE_CONTROL_TOKENS):
            tid = 151669 + i
            self._vocab[ctrl] = tid
            self._id_to_tok[tid] = ctrl

        next_id = 100
        for ch in (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZɛƐŋŊ .,!?'\"-;:()0123456789\n"
            "áàéèíìóòúùÁÀÉÈÍÌÓÒÚÙ\u0301\u0300"
        ):
            if ch not in self._vocab:
                self._vocab[ch] = next_id
                self._id_to_tok[next_id] = ch
                next_id += 1
        self._vocab["\ufffd"] = 99
        self._id_to_tok[99] = "\ufffd"

    def __len__(self) -> int:
        return self._base_size + sum(1 for t in (W4P.ATOMIC_H, W4P.ATOMIC_L, W4P.ATOMIC_OPEN_O_UPPER) if t in self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    @property
    def all_special_tokens(self) -> list[str]:
        return list(self._extra_specials)

    def add_special_tokens(self, special_tokens_dict: dict[str, Any], replace_extra_special_tokens: bool = True) -> int:
        toks = special_tokens_dict.get("extra_special_tokens") or special_tokens_dict.get("additional_special_tokens") or []
        if replace_extra_special_tokens:
            # Mirrors real transformers 5.x footgun!
            self._extra_specials = []
        added = 0
        for t in toks:
            s = str(t)
            if s not in self._vocab:
                tid = len(self)
                self._vocab[s] = tid
                self._id_to_tok[tid] = s
                added += 1
            if s not in self._extra_specials:
                self._extra_specials.append(s)
        return added

    def add_tokens(self, new_tokens: list[Any]) -> int:
        added = 0
        for item in new_tokens:
            s = item.content if hasattr(item, "content") else str(item)
            if s not in self._vocab:
                tid = len(self)
                self._vocab[s] = tid
                self._id_to_tok[tid] = s
                added += 1
        return added

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, -1)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id_to_tok.get(int(i), "<unk>") for i in ids]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith(W4P.ATOMIC_H, i) and W4P.ATOMIC_H in self._vocab:
                ids.append(self._vocab[W4P.ATOMIC_H])
                i += len(W4P.ATOMIC_H)
            elif text.startswith(W4P.ATOMIC_L, i) and W4P.ATOMIC_L in self._vocab:
                ids.append(self._vocab[W4P.ATOMIC_L])
                i += len(W4P.ATOMIC_L)
            else:
                ch = text[i]
                if ch in self._vocab:
                    ids.append(self._vocab[ch])
                else:
                    ids.append(self._vocab["\ufffd"])
                i += 1
        if self._inject_bad_token and self._inject_bad_token in self._vocab:
            ids.append(self._vocab[self._inject_bad_token])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        specials = set(self._extra_specials)
        out: list[str] = []
        for i in ids:
            t = self._id_to_tok.get(int(i), "")
            if skip_special_tokens and t in specials:
                continue
            out.append(t)
        return "".join(out)


class _MockQwenTokenizer4x(_MockQwenTokenizer5x):
    """Simulates `transformers 4.x` (`replace_additional_special_tokens=False`)."""

    def add_special_tokens(self, special_tokens_dict: dict[str, Any], replace_additional_special_tokens: bool = True) -> int:
        return super().add_special_tokens(
            special_tokens_dict,
            replace_extra_special_tokens=replace_additional_special_tokens,
        )


class _MockEmbeddingTable:
    def __init__(self, weight: np.ndarray) -> None:
        self.weight = weight


class _MockLLM:
    def __init__(self, vocab_size: int, hidden_dim: int = 32, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self._emb = _MockEmbeddingTable(rng.normal(0.0, 0.5, size=(vocab_size, hidden_dim)).astype(np.float32))
        self.last_mean_resizing: bool | None = None

    def get_input_embeddings(self) -> _MockEmbeddingTable:
        return self._emb

    def resize_token_embeddings(self, new_num_tokens: int, mean_resizing: bool = True) -> _MockEmbeddingTable:
        self.last_mean_resizing = mean_resizing
        old = self._emb.weight
        grown = np.zeros((new_num_tokens, old.shape[1]), dtype=old.dtype)
        grown[: old.shape[0]] = old
        self._emb.weight = grown
        return self._emb


# ---------------------------------------------------------------------------
# 1. Atomic & Chao Notation Conversion, Ref Parity & Leakage Normalizer
# ---------------------------------------------------------------------------
def test_atomic_and_chao_tone_roundtrip_on_eval30_and_cf40():
    eval30 = json.loads((WORKTREE_ROOT / "results/stage3_voice_round1/eval_sentences_30.json").read_text(encoding="utf-8"))
    for rec in eval30:
        untoned = str(rec["text"])
        tbus = W2.find_akan_tbu_positions(untoned)
        tones = [("H" if i % 2 == 0 else "L") for i in range(len(tbus))]
        uni = W4P.apply_wave4_tones(untoned, tones, style="unicode", strict=True)
        atomic = W4P.convert_tone_notation_wave4(uni, "atomic")
        chao = W4P.convert_tone_notation_wave4(uni, "chao")

        assert W4P.strip_wave4_tones(atomic) == unicodedata.normalize("NFC", untoned)
        assert W4P.strip_wave4_tones(chao) == unicodedata.normalize("NFC", untoned)
        assert atomic.count(W4P.ATOMIC_H) == tones.count("H") and atomic.count(W4P.ATOMIC_L) == tones.count("L")
        assert chao.count(W4P.CHAO_H) == tones.count("H") and chao.count(W4P.CHAO_L) == tones.count("L")
        assert W4P.convert_tone_notation_wave4(atomic, "chao") == chao
        assert W4P.convert_tone_notation_wave4(chao, "atomic") == atomic
        assert W4P.convert_tone_notation_wave4(atomic, "unicode") == uni
        assert W4P.convert_tone_notation_wave4(chao, "unicode") == uni
        assert all(c not in W4P.EUROPEAN_ACCENTED_VOWELS for c in atomic)
        assert all(c not in W4P.EUROPEAN_ACCENTED_VOWELS for c in chao)
        assert F5.is_latin_text(chao) is True
        assert F5.fold_map([W4P.CHAO_H, W4P.CHAO_L], set()) == {}

        # normalize_for_match_wave4 MUST agree across untoned, atomic, and Chao (no word splitting!)
        n_base = W4P.normalize_for_match_wave4(untoned)
        assert W4P.normalize_for_match_wave4(atomic) == n_base
        assert W4P.normalize_for_match_wave4(chao) == n_base


def test_validate_ref_text_parity_all_three_arms():
    base = "Ɔbaa baako bɛkɔ Kumase."
    tbus = W2.find_akan_tbu_positions(base)
    tones = ["H" if i % 2 == 0 else "L" for i in range(len(tbus))]
    ref_atomic = W4P.apply_wave4_tones(base, tones, style="atomic", strict=True)
    ref_chao = W4P.apply_wave4_tones(base, tones, style="chao", strict=True)
    ref_uni = W4P.apply_wave4_tones(base, tones, style="unicode", strict=True)

    assert W4P.validate_ref_text_parity(base, "arm0")["ok"] is True
    assert W4P.validate_ref_text_parity(ref_atomic, "arm_a")["ok"] is True
    assert W4P.validate_ref_text_parity(ref_chao, "arm_b")["ok"] is True

    # Reject mismatches
    with pytest.raises(ValueError):
        W4P.validate_ref_text_parity(ref_atomic, "arm0")
    with pytest.raises(ValueError):
        W4P.validate_ref_text_parity(ref_uni, "arm_a")
    with pytest.raises(ValueError):
        W4P.validate_ref_text_parity(ref_atomic, "arm_b")


# ---------------------------------------------------------------------------
# 2. Tokenizer Registration (4.x & 5.x), Automated Audit & Embedding Resize Math
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tok_cls", [_MockQwenTokenizer5x, _MockQwenTokenizer4x])
def test_register_arm_a_atomic_tokens_preserves_control_tokens_and_audits(tok_cls):
    tok = tok_cls()
    assert len(tok) == W4P.OMNIVOICE_BASE_VOCAB_SIZE
    W4P.register_arm_a_atomic_tokens(tok)

    assert len(tok) == W4P.ARM_A_VOCAB_SIZE
    assert tok.convert_tokens_to_ids("<|H|>") == 151676
    assert tok.convert_tokens_to_ids("<|L|>") == 151677
    assert tok.convert_tokens_to_ids("Ɔ") == 151678
    for ctrl in W4P.OMNIVOICE_CONTROL_TOKENS:
        assert ctrl in tok.all_special_tokens
    assert "Ɔ" not in tok.all_special_tokens

    # Audit over real Eval-30 + CF-40 converted to atomic + atomic ref_text (contains uppercase Ɔ!)
    eval30 = json.loads((WORKTREE_ROOT / "results/stage3_voice_round1/eval_sentences_30.json").read_text(encoding="utf-8"))
    cf40 = json.loads((WORKTREE_ROOT / "results/stage3_eval_v2/minimal_pairs_40.json").read_text(encoding="utf-8"))
    atomic_texts = []
    for txt in [r["text"] for r in eval30] + [r["twi_text"] for r in cf40]:
        tbus = W2.find_akan_tbu_positions(txt)
        tones = ["H" if i % 2 == 0 else "L" for i in range(len(tbus))]
        atomic_texts.append(W4P.apply_wave4_tones(txt, tones, style="atomic", strict=True))

    ref_atomic = W4P.apply_wave4_tones("Ɔkɔmfoɔ Anɔkye bɛkɔ Kumase.", ["H", "L", "H", "L", "H", "L", "H", "L", "H", "L", "H"], style="atomic")
    audit = W4P.assert_arm_a_tokenizer_invariants(tok, atomic_texts, ref_text_atomic=ref_atomic)
    assert audit["passed"] is True
    assert audit["split_byte_tokens"] == 0
    assert audit["mid_word_mn_splits"] == 0
    assert audit["european_accented_vowels"] == 0
    assert audit["roundtrip_failures"] == 0
    assert audit["upper_open_o_occurrences"] > 0

    # Negative tests: must catch split-byte, Mn combining mark, and European-accented vowels
    for bad_ch in ("\ufffd", "\u0301", "á"):
        bad_tok = _MockQwenTokenizer5x(inject_bad_token=bad_ch)
        W4P.register_arm_a_atomic_tokens(bad_tok)
        with pytest.raises(AssertionError, match="Arm A tokenizer invariant failure"):
            W4P.assert_arm_a_tokenizer_invariants(bad_tok, [ref_atomic])


def test_resize_and_init_arm_a_embeddings_exact_math():
    tok = _MockQwenTokenizer5x()
    W4P.register_arm_a_atomic_tokens(tok)
    llm = _MockLLM(vocab_size=W4P.OMNIVOICE_BASE_VOCAB_SIZE, hidden_dim=32, seed=9)
    orig_base = llm.get_input_embeddings().weight.copy()
    model = SimpleNamespace(llm=llm, config=SimpleNamespace(llm_config=SimpleNamespace(vocab_size=W4P.OMNIVOICE_BASE_VOCAB_SIZE)))

    info = W4P.resize_and_init_arm_a_embeddings(model, tok, seed=42)
    w = llm.get_input_embeddings().weight

    assert llm.last_mean_resizing is False
    assert model.config.llm_config.vocab_size == W4P.ARM_A_VOCAB_SIZE
    assert w.shape == (W4P.ARM_A_VOCAB_SIZE, 32)
    # Existing rows untouched
    assert np.allclose(w[: W4P.OMNIVOICE_BASE_VOCAB_SIZE], orig_base, atol=0.0)
    # Row 151678 (Ɔ) == exact copy of row 145347 (ɔ)
    assert info["open_o_copy_max_abs_diff"] == 0.0
    assert np.array_equal(w[151678], w[W4P.OMNIVOICE_LOWER_OPEN_O_ID])
    # Rows 151676 (<|H|>) and 151677 (<|L|>) antipodal at 0.10 * mean_norm
    assert info["h_l_cosine"] == pytest.approx(-1.0, abs=1e-5)
    assert info["h_norm_ratio"] == pytest.approx(0.10, abs=1e-4)
    assert info["l_norm_ratio"] == pytest.approx(0.10, abs=1e-4)
    assert np.allclose(w[151676], -w[151677], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. RuleDurationEstimator Patch & Arm B Untoned Duration Frames
# ---------------------------------------------------------------------------
def test_rule_duration_estimator_patch_strips_atomic_tags():
    class _FakeEstimator:
        def calculate_total_weight(self, text: str) -> float:
            # Simulates OmniVoice weighting special chars like '<|H|>' heavily
            return float(len(text))

    est = _FakeEstimator()
    untoned = "Ɔkɔmfoɔ Anɔkye bɛkɔ Kumase."
    atomic = "Ɔ<|H|>kɔ<|L|>m<|H|>fo<|L|>ɔ<|H|> A<|L|>nɔ<|H|>kye<|L|> bɛ<|H|>kɔ<|L|> Ku<|H|>ma<|L|>se<|H|>."
    assert est.calculate_total_weight(atomic) > 2.0 * est.calculate_total_weight(untoned)

    W4P.patch_rule_duration_estimator_for_atomic(est)
    W4P.patch_rule_duration_estimator_for_atomic(est)  # idempotent
    assert est.calculate_total_weight(atomic) == pytest.approx(est.calculate_total_weight(untoned))


def test_arm_b_untoned_duration_frames_ignores_chao_bars_and_applies_floor():
    ref_u = "Ɔbaa baako bɛkɔ Kumase."
    gen_u = "Me papa kɔɔ afuom anɔpa yi na ɔbaa fie ntɛm."
    ref_c = W4P.apply_wave4_tones(ref_u, ["H"] * len(W2.find_akan_tbu_positions(ref_u)), style="chao")
    gen_c = W4P.apply_wave4_tones(gen_u, ["L"] * len(W2.find_akan_tbu_positions(gen_u)), style="chao")

    d_untoned = W4P.compute_arm_b_untoned_duration_frames(500, ref_u, gen_u, min_duration_s=2.2)
    d_chao = W4P.compute_arm_b_untoned_duration_frames(500, ref_c, gen_c, min_duration_s=2.2)
    assert d_chao == d_untoned

    # Short CF-40 sentence hits 2.8 s floor cleanly
    d_short = W4P.compute_arm_b_untoned_duration_frames(500, ref_c, "Kɔ˥.", min_duration_s=2.8, sr=24000, hop_length=256)
    assert d_short >= 500 + int(np.ceil(2.8 * 24000 / 256))


# ---------------------------------------------------------------------------
# 4. 4-Source Exclusion Check (incl. CF-40 `twi_text`), Shards, Configs & Summary
# ---------------------------------------------------------------------------
def test_wave4_exclusion_blocks_eval30_eval220_and_cf40_twi_text(tmp_path: Path):
    waxal_dummy = tmp_path / "waxal_test.txt"
    waxal_dummy.write_text("Mekɔɔ Kumase anɔpa yi kɔtɔɔ aduane.\n", encoding="utf-8")

    excl = W4P.build_wave4_exclusion_index(
        waxal_test_file=waxal_dummy,
        eval_30_path=W4P.DEFAULT_EVAL30_PATH,
        eval_220_path=W4P.DEFAULT_EVAL220_PATH,
        cf40_path=W4P.DEFAULT_CF40_PATH,
        load_waxal_test=False,
    )
    assert set(excl.source_counts.keys()) == {"waxal_aka_test", "eval_sentences_30", "eval_sentences_220", "minimal_pairs_40"}
    assert excl.source_counts["minimal_pairs_40"]["rows"] >= 40

    # CF-40 `twi_text` leak caught
    ok_cf, reason_cf = W4P.filter_shared_step40_row(
        clip_id="jw_001", untoned_text="Saa aduane yi yɛ papa paa.", duration_s=4.0, excl=excl
    )
    assert ok_cf is False and "minimal_pairs_40" in reason_cf

    # Eval-30 leak caught
    ok_e30, reason_e30 = W4P.filter_shared_step40_row(
        clip_id="jw_002", untoned_text="Nnipa nnan bi gyinagyina baabi.", duration_s=4.0, excl=excl
    )
    assert ok_e30 is False and "eval_sentences_30" in reason_e30

    # Excluded WAXAL ref ID, digits, Fante, qc_pass=False, duration out of range
    assert W4P.filter_shared_step40_row(clip_id="twi_968", untoned_text="Kofi bɛba fie.", duration_s=4.0, excl=excl) == (False, "excluded_ref_id")
    assert W4P.filter_shared_step40_row(clip_id="jw_3", untoned_text="Kofi wɔ sika 50.", duration_s=4.0, excl=excl) == (False, "contains_digits")
    assert W4P.filter_shared_step40_row(clip_id="jw_4", untoned_text="Hɔn nyimpa wɔdze adze.", duration_s=4.0, excl=excl) == (False, "fante_marker")
    assert W4P.filter_shared_step40_row(clip_id="jw_5", untoned_text="Kofi bɛba fie.", duration_s=4.0, excl=excl, qc_pass=False) == (False, "qc_fail")
    assert W4P.filter_shared_step40_row(clip_id="jw_6", untoned_text="Kofi bɛba fie.", duration_s=25.0, excl=excl) == (False, "duration_out_of_range")

    # Clean native Asante Twi passes
    assert W4P.filter_shared_step40_row(
        clip_id="jw_ok", untoned_text="Kwame ne Ama kɔɔ sukuu anɔpa yi.", duration_s=5.2, excl=excl
    ) == (True, "keep")


def _write_npy_tar(tar_path: Path, members: dict[str, np.ndarray]) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for key, arr in members.items():
            buf = io.BytesIO()
            np.save(buf, arr)
            payload = buf.getvalue()
            info = tarfile.TarInfo(name=f"{key}.npy")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return tar_path


def test_decode_hf_audio_to_f32_decoded_dicts_bytes_path_and_torchcodec(tmp_path: Path):
    """P0 #1: decode_hf_audio_to_f32 handles decoded HF dicts (non-existent path), bytes, path, and torchcodec."""
    # (a1) Decoded HF Audio dict, mono 16 kHz, non-existent streaming filename
    t16 = np.arange(16000, dtype=np.float64) / 16000.0
    mono_16k = (0.3 * np.sin(2.0 * np.pi * 440.0 * t16)).astype(np.float32)
    wav1, dur1 = W4P.decode_hf_audio_to_f32(
        {"path": "6930-75918-0000.flac", "array": mono_16k, "sampling_rate": 16000},
        target_sr=16000,
    )
    assert wav1.dtype == np.float32 and wav1.ndim == 1 and len(wav1) == 16000
    assert dur1 == pytest.approx(1.0, abs=1e-4)
    assert np.allclose(wav1, mono_16k, atol=1e-6)

    # (a2) Decoded HF Audio dict, stereo 24 kHz (N, 2) with non-existent path -> mono 16 kHz
    t24 = np.arange(24000, dtype=np.float64) / 24000.0
    ch_l = (0.2 * np.sin(2.0 * np.pi * 300.0 * t24)).astype(np.float32)
    ch_r = (0.4 * np.sin(2.0 * np.pi * 300.0 * t24)).astype(np.float32)
    stereo_24k = np.stack([ch_l, ch_r], axis=1)
    wav2, dur2 = W4P.decode_hf_audio_to_f32(
        {"path": "missing_stream_file.flac", "array": stereo_24k, "sampling_rate": 24000},
        target_sr=16000,
    )
    assert wav2.dtype == np.float32 and wav2.ndim == 1 and len(wav2) == 16000
    assert dur2 == pytest.approx(1.0, abs=1e-4)

    # (b) Dict with raw WAV bytes & dict with existing local path
    buf = io.BytesIO()
    sf.write(buf, stereo_24k, 24000, format="WAV", subtype="PCM_16")
    wav_b, dur_b = W4P.decode_hf_audio_to_f32({"bytes": buf.getvalue(), "path": None}, target_sr=16000)
    assert wav_b.dtype == np.float32 and len(wav_b) == 16000 and dur_b == pytest.approx(1.0, abs=1e-3)

    local_wav = tmp_path / "local_24k.wav"
    sf.write(str(local_wav), stereo_24k, 24000, subtype="PCM_16")
    wav_p, dur_p = W4P.decode_hf_audio_to_f32({"path": str(local_wav)}, target_sr=16000)
    assert wav_p.dtype == np.float32 and len(wav_p) == 16000 and dur_p == pytest.approx(1.0, abs=1e-3)

    # (c) torchcodec AudioDecoder-like object with callable .get_all_samples() (channel-first (2, N))
    class _FakeAudioSamples:
        def __init__(self, data: np.ndarray, sample_rate: int) -> None:
            self.data = data
            self.sample_rate = sample_rate

    class _FakeTorchCodecDecoder:
        def get_all_samples(self) -> _FakeAudioSamples:
            return _FakeAudioSamples(np.stack([ch_l, ch_r], axis=0), 24000)

    wav_tc, dur_tc = W4P.decode_hf_audio_to_f32(_FakeTorchCodecDecoder(), target_sr=16000)
    assert wav_tc.dtype == np.float32 and wav_tc.ndim == 1 and len(wav_tc) == 16000
    assert dur_tc == pytest.approx(1.0, abs=1e-4)


def test_rewrite_omnivoice_shards_relocates_stale_tar_and_filters_dropped_members(tmp_path: Path):
    """P0 #2 & #3: Stale tar_p relocates to root/split/audios/; dropped rows produce a filtered tar
    under root/split/audios_v3_2cl_atomic/ with zero stale keys; empty shards omitted; missing tar errors."""
    tok_root = tmp_path / "waxal_tokens"
    (tok_root / "train" / "audios").mkdir(parents=True)
    (tok_root / "train" / "txts").mkdir(parents=True)

    # Shard 0: 2 clean rows (0 dropped -> should relocate stale tar_p directly without creating filtered tar)
    tar0 = _write_npy_tar(
        tok_root / "train" / "audios" / "shard_000.tar",
        {"clean_1": np.arange(8, dtype=np.int16), "clean_2": np.arange(16, dtype=np.int16)},
    )
    jsonl0 = tok_root / "train" / "txts" / "shard_000.jsonl"
    jsonl0.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (
                {"id": "clean_1", "text": "Kɔ̀fí bɛ́kɔ̀.", "duration": 2.5},
                {"id": "clean_2", "text": "Àmá bɛ̀bá fíé.", "duration": 3.0},
            )
        ),
        encoding="utf-8",
    )

    # Shard 1: 1 kept row + 2 excluded rows (twi_968 ref ID & CF-40 leak) -> must create filtered tar
    tar1 = _write_npy_tar(
        tok_root / "train" / "audios" / "shard_001.tar",
        {
            "kept_a": np.array([1, 2, 3, 4], dtype=np.int16),
            "twi_968": np.array([9, 9, 9], dtype=np.int16),
            "cf_leak": np.array([8, 8, 8], dtype=np.int16),
        },
    )
    jsonl1 = tok_root / "train" / "txts" / "shard_001.jsonl"
    jsonl1.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (
                {"id": "kept_a", "text": "Kwàmé kɔ̀ɔ́ sùkúù.", "duration": 3.1},
                {"id": "twi_968", "text": "Kwame bɛba fie.", "duration": 4.0},
                {"id": "cf_leak", "text": "Saa aduane yi yɛ papa paa.", "duration": 3.2},
            )
        ),
        encoding="utf-8",
    )

    # Shard 2: ALL rows excluded -> must be omitted from data_v3_2cl_atomic.lst
    _write_npy_tar(
        tok_root / "train" / "audios" / "shard_002.tar",
        {"twi_898": np.array([7, 7], dtype=np.int16)},
    )
    jsonl2 = tok_root / "train" / "txts" / "shard_002.jsonl"
    jsonl2.write_text(json.dumps({"id": "twi_898", "text": "Kofi bɛba.", "duration": 2.0}) + "\n", encoding="utf-8")

    # Write stale Wave 2 paths into data.lst (simulating untarred DRIVE_PROBE_TOKENS_TAR)
    stale_prefix = "/content/stale_wave2_probe/waxal_tokens/train"
    (tok_root / "train" / "data.lst").write_text(
        f"{stale_prefix}/audios/shard_000.tar {stale_prefix}/txts/shard_000.jsonl 2 5.5\n"
        f"{stale_prefix}/audios/shard_001.tar {stale_prefix}/txts/shard_001.jsonl 3 10.3\n"
        f"{stale_prefix}/audios/shard_002.tar {stale_prefix}/txts/shard_002.jsonl 1 2.0\n",
        encoding="utf-8",
    )

    waxal_dummy = tmp_path / "waxal_test_reloc.txt"
    waxal_dummy.write_text("Mekɔɔ Kumase anɔpa yi kɔtɔɔ aduane.\n", encoding="utf-8")
    excl = W4P.build_wave4_exclusion_index(
        waxal_test_file=waxal_dummy,
        eval_30_path=W4P.DEFAULT_EVAL30_PATH,
        eval_220_path=W4P.DEFAULT_EVAL220_PATH,
        cf40_path=W4P.DEFAULT_CF40_PATH,
        load_waxal_test=False,
    )

    rw = W4P.rewrite_omnivoice_shards_to_atomic(tok_root, {}, exclusion_index=excl)
    out_lst = Path(rw["manifests"]["train"])
    lines = [ln.strip().split() for ln in out_lst.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2  # shard_002 omitted because 0 rows remained
    assert rw["stats"]["train"]["omitted_shards"] == 1
    assert rw["stats"]["train"]["filtered_tars"] == 1

    # (a) Shard 0 had 0 dropped rows -> stale tar_p relocated to root/train/audios/shard_000.tar
    s0_tar, s0_jsonl, s0_cnt, _ = lines[0]
    assert Path(s0_tar) == tar0.resolve()
    assert s0_cnt == "2"
    assert not (tok_root / "train" / "audios_v3_2cl_atomic" / "shard_000.tar").exists()

    # (b) Shard 1 dropped 2 rows -> filtered tar created under root/train/audios_v3_2cl_atomic/
    s1_tar, s1_jsonl, s1_cnt, _ = lines[1]
    expected_filtered = (tok_root / "train" / "audios_v3_2cl_atomic" / "shard_001.tar").resolve()
    assert Path(s1_tar) == expected_filtered and expected_filtered.is_file()
    assert s1_cnt == "1"
    s1_ids = {json.loads(ln)["id"] for ln in Path(s1_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert s1_ids == {"kept_a"}
    with tarfile.open(expected_filtered, "r") as tf:
        tar_keys = {Path(m.name).name.split(".", 1)[0] for m in tf.getmembers() if m.isfile()}
        assert tar_keys == s1_ids  # no dropped keys (twi_968, cf_leak) remain!
        fh = tf.extractfile("kept_a.npy")
        assert fh is not None
        assert np.array_equal(np.load(io.BytesIO(fh.read())), np.array([1, 2, 3, 4], dtype=np.int16))
    # Original tar1 untouched
    with tarfile.open(tar1, "r") as tf:
        assert len(tf.getmembers()) == 3

    # (d) Missing tar raises clear FileNotFoundError
    bad_root = tmp_path / "missing_tar_tokens"
    (bad_root / "train" / "txts").mkdir(parents=True)
    (bad_root / "train" / "txts" / "s.jsonl").write_text(json.dumps({"id": "a", "text": "Kofi"}) + "\n", encoding="utf-8")
    (bad_root / "train" / "data.lst").write_text("/nonexistent/s.tar /nonexistent/s.jsonl 1 1.0\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="audio token tar shard not found"):
        W4P.rewrite_omnivoice_shards_to_atomic(bad_root, {})


def test_rewrite_omnivoice_shards_and_arm_configs_and_f5_argparse_parity(tmp_path: Path):
    # Shard rewrite test with 4-source exclusion (P2 #13: drops CF-40 twi_text, Eval-30 & twi_968)
    tok_root = tmp_path / "tokens"
    (tok_root / "train" / "audios").mkdir(parents=True)
    (tok_root / "train" / "txts").mkdir(parents=True)
    tar_p = _write_npy_tar(
        tok_root / "train" / "audios" / "shard_000.tar",
        {
            "w1": np.zeros((8, 10), dtype=np.int16),
            "twi_968": np.zeros((8, 10), dtype=np.int16),
            "w_cf_leak": np.zeros((8, 10), dtype=np.int16),
            "w_e30_leak": np.zeros((8, 10), dtype=np.int16),
        },
    )
    src_jsonl = tok_root / "train" / "txts" / "shard_000.jsonl"
    src_rows = [
        {"id": "w1", "text": "Kɔ̀fí bɛ́kɔ̀.", "duration": 3.5},
        {"id": "twi_968", "text": "Kwame bɛba fie.", "duration": 4.0},
        {"id": "w_cf_leak", "text": "Saa aduane yi yɛ papa paa.", "duration": 3.0},
        {"id": "w_e30_leak", "text": "Nnipa nnan bi gyinagyina baabi.", "duration": 3.2},
    ]
    src_jsonl.write_text("".join(json.dumps(r) + "\n" for r in src_rows), encoding="utf-8")
    (tok_root / "train" / "data.lst").write_text(f"{tar_p} {src_jsonl} 4 13.7\n", encoding="utf-8")

    waxal_dummy = tmp_path / "waxal_test_rw.txt"
    waxal_dummy.write_text("Mekɔɔ Kumase anɔpa yi kɔtɔɔ aduane.\n", encoding="utf-8")
    excl = W4P.build_wave4_exclusion_index(
        waxal_test_file=waxal_dummy,
        eval_30_path=W4P.DEFAULT_EVAL30_PATH,
        eval_220_path=W4P.DEFAULT_EVAL220_PATH,
        cf40_path=W4P.DEFAULT_CF40_PATH,
        load_waxal_test=False,
    )
    rw = W4P.rewrite_omnivoice_shards_to_atomic(tok_root, {"w1": "Kɔ̀fí bɛ́kɔ̀."}, exclusion_index=excl)
    out_lst = Path(rw["manifests"]["train"])
    assert out_lst.is_file()
    lst_parts = out_lst.read_text(encoding="utf-8").strip().split()
    assert lst_parts[2] == "1"
    assert rw["stats"]["train"]["samples"] == 1
    assert rw["stats"]["train"]["excluded_ref_ids"] == 1
    assert rw["stats"]["train"]["excluded_leakage"] == 2
    assert rw["stats"]["train"]["leakage_by_source"].get("minimal_pairs_40") == 1
    new_jsonl = Path(lst_parts[1])
    rec = json.loads(new_jsonl.read_text(encoding="utf-8").strip())
    assert rec["id"] == "w1"
    assert "<|H|>" in rec["text"] and "<|L|>" in rec["text"]
    assert W4P.strip_wave4_tones(rec["text"]) == "Kɔfi bɛkɔ."

    # Arm A config invariants (P0 #2: manifest_path MUST be list[str] and use "repeat": 1, NOT "weight")
    tc, dc = W4P.build_arm_a_train_config(
        init_checkpoint_dir="/tmp/init",
        output_dir="/tmp/run",
        waxal_train_lst="/tmp/waxal.lst",
        jw_train_lst="/tmp/jw.lst",
        dev_lst="/tmp/dev.lst",
    )
    assert tc["use_lora"] is False and tc["steps"] == 400 and tc["learning_rate"] == pytest.approx(1.5e-5)
    for split_key in ("train", "dev"):
        for entry in dc[split_key]:
            assert isinstance(entry["manifest_path"], list) and len(entry["manifest_path"]) == 1
            assert entry["repeat"] == 1
            assert "weight" not in entry

    # Arm B commands MUST parse cleanly with real `train_tts_f5.build_parser()`!
    cmds = W4P.build_arm_b_f5_commands(
        python_exe=sys.executable,
        chao_audio_folder="/tmp/chao",
        f5_data_out="/tmp/f5_data",
        f5_ckpt_out="/tmp/f5_ckpt",
        init_ckpt="/tmp/f5_r1/model_backup_a.pt",
        init_vocab="/tmp/f5_r1/vocab.txt",
        backup_dir="/tmp/drive_b",
    )
    f5_parser = F5.build_parser()
    parsed_prep = f5_parser.parse_args(cmds["prepare_cmd"][2:])
    assert parsed_prep.cmd == "prepare" and parsed_prep.grow_vocab is True and parsed_prep.no_leakage_check is True
    parsed_tr = f5_parser.parse_args(cmds["train_cmd"][2:])
    assert parsed_tr.cmd == "train" and parsed_tr.epochs == 3 and parsed_tr.init_ckpt == "/tmp/f5_r1/model_backup_a.pt"


def test_step40_decision_matrix_and_unified_summary_with_7_ear_wavs(tmp_path: Path):
    # Decision matrix branches
    assert W4P.decide_step40_outcome(
        {"arm0": {"native_accent_score": 0.78}, "arm_a": {"native_accent_score": 0.80, "cf40_flip_accuracy": 0.82}, "arm_b": {"native_accent_score": 0.55, "cf40_flip_accuracy": 0.75}}
    )["verdict"] == "PROMOTE_ARM_A_ATOMIC_OMNIVOICE"

    assert W4P.decide_step40_outcome(
        {"arm0": {"native_accent_score": 0.35}, "arm_a": {"native_accent_score": 0.42, "cf40_flip_accuracy": 0.80}, "arm_b": {"native_accent_score": 0.79, "cf40_flip_accuracy": 0.76}}
    )["verdict"] == "PIVOT_ARM_B_TONED_F5"

    assert W4P.decide_step40_outcome(
        {"arm0": {"native_accent_score": 0.75}, "arm_a": {"native_accent_score": 0.82, "cf40_flip_accuracy": 0.82}, "arm_b": {"native_accent_score": 0.79, "cf40_flip_accuracy": 0.78}}
    )["verdict"] == "BOTH_NATIVE_HEAD_TO_HEAD"

    # End-to-end summarizer + 7 matched ear-check WAVs per arm
    arm_inputs = {}
    for arm, acc, cf in (("arm0", 0.74, 0.50), ("arm_a", 0.81, 0.82), ("arm_b", 0.62, 0.75)):
        adir = tmp_path / arm
        wdir = adir / "wavs"
        wdir.mkdir(parents=True)
        for k in W4P.EAR_CHECK_KS:
            sf.write(str(wdir / f"k{k:03d}_s0.wav"), np.zeros(2400, dtype=np.float32), 24000, subtype="PCM_16")
        ev_p = adir / "eval.json"
        cf_p = adir / "cf40.json"
        ac_p = adir / "accent.json"
        ev_p.write_text(
            json.dumps(
                {
                    "n_candidates": 30,
                    "support_gate": {
                        "verdict": "STRONG_SUPPORT",
                        "single_take": {
                            "tone_bacc_2class": 0.74,
                            "unit_r": 0.48,
                            "cer_pct": 7.9,
                            "hnr_db": 15.5,
                            "slices": {"asante_24": {"tone_bacc_2class": 0.76, "unit_r": 0.50}},
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        cf_p.write_text(
            json.dumps(
                {
                    "flip_accuracy": cf,
                    "mean_signed_delta_f0_st": 1.6,
                    "valid_pairs": 39,
                    "no_voiced_f0_count": 1,
                }
            ),
            encoding="utf-8",
        )
        ac_p.write_text(json.dumps({"slices": {"asante_24": {"native_accent_score": {"median": acc}, "native_manifold_score": {"median": acc}, "accent_native_prob": {"median": acc}}}}), encoding="utf-8")
        arm_inputs[arm] = {"eval_json": ev_p, "cf40_json": cf_p, "accent_json": ac_p, "eval_wav_dir": wdir}

    out_dir = tmp_path / "summary"
    ear_dir = tmp_path / "ear"
    summary = W4P.summarize_step40(arm_inputs=arm_inputs, out_dir=out_dir, ear_out_dir=ear_dir, require_all_7=True)
    assert summary["decision"]["verdict"] == "PROMOTE_ARM_A_ATOMIC_OMNIVOICE"
    assert summary["arms"]["arm_a"]["tone_bacc_2class"] == pytest.approx(0.74)
    assert summary["arms"]["arm_a"]["asante_24_tone_bacc_2class"] == pytest.approx(0.76)
    assert summary["arms"]["arm_a"]["cer_pct"] == pytest.approx(7.9)
    assert summary["arms"]["arm_a"]["cf40_flip_accuracy"] == pytest.approx(0.82)
    assert summary["arms"]["arm_a"]["cf40_signed_delta_f0_st"] == pytest.approx(1.6)
    assert summary["arms"]["arm_a"]["cf40_no_voiced_f0"] == 1
    assert (out_dir / "step40_summary.json").is_file()
    assert (out_dir / "step40_summary.md").is_file()
    ear_m = json.loads((ear_dir / "ear_test_manifest.json").read_text(encoding="utf-8"))
    for arm in ("arm0", "arm_a", "arm_b"):
        assert len(ear_m["exported_by_arm"][arm]) == 7
        for fname in ear_m["exported_by_arm"][arm]:
            assert (ear_dir / fname).is_file()


# ---------------------------------------------------------------------------
# 5. Subfolder Snapshot Download (P0 #5), Speaker Column Resolution (P1 #8),
#    Duration Estimator + CF-40 Retry Loops (P1 #10) & Real Cached Tokenizer (P2 #16)
# ---------------------------------------------------------------------------
def _make_voiced_sine_24k(dur_s: float = 0.6, f0: float = 160.0, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float64) / sr
    return (0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.1 * np.sin(4.0 * np.pi * f0 * t)).astype(np.float32)


def test_cmd_synth_omnivoice_arm_subfolder_duration_estimator_and_cf40_retry(tmp_path: Path, monkeypatch, capsys):
    """Tests P0 #5 (snapshot_download subfolder), P1 #10 (3-arg estimate_duration + stderr log + voiced retry)."""
    import contextlib
    import io
    import types

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), _make_voiced_sine_24k(dur_s=2.0), 24000, subtype="PCM_16")
    out_wav = tmp_path / "out_cf0.wav"
    out_wav_fail_est = tmp_path / "out_cf1.wav"
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "refs": {"r0": {"ref_wav": str(ref_wav), "ref_text": "Kofi bɛkɔ Kumase."}},
                "jobs": [
                    {
                        "job_id": "j0",
                        "ref_id": "r0",
                        "text": "Kofi bɛba.",
                        "wav_path": str(out_wav),
                        "seed": 10,
                        "min_duration_s": 2.8,
                        "min_voiced_frac": 0.35,
                        "max_retries": 2,
                    },
                    {
                        "job_id": "j1_est_err",
                        "ref_id": "r0",
                        "text": "Ama bɛba.",
                        "wav_path": str(out_wav_fail_est),
                        "seed": 20,
                        "min_duration_s": 2.8,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    fake_snap = tmp_path / "hf_snap"
    (fake_snap / "checkpoint-45000").mkdir(parents=True)
    recorded: dict[str, Any] = {"snap_calls": [], "from_pretrained": [], "est_calls": [], "gen_calls": []}

    def _fake_snapshot_download(repo_id: str, allow_patterns: list[str] | None = None) -> str:
        recorded["snap_calls"].append((repo_id, allow_patterns))
        return str(fake_snap)

    class _FakeDurEstimator:
        def calculate_total_weight(self, text: str) -> float:
            return float(len(text))

        def estimate_duration(self, text: str, ref_text: str, ref_duration_s: float) -> float:
            recorded["est_calls"].append((text, ref_text, ref_duration_s))
            if "Ama" in text:
                raise RuntimeError("boom_est")
            return 1.2  # triggers min_duration_s=2.8 override

    class _FakeOmniVoice:
        sampling_rate = 24000

        def __init__(self) -> None:
            self.duration_estimator = _FakeDurEstimator()
            self._j0_calls = 0

        @classmethod
        def from_pretrained(cls, pretrained_path: str, **kwargs: Any) -> "_FakeOmniVoice":
            assert "subfolder" not in kwargs, f"subfolder must NOT be passed to OmniVoice.from_pretrained: {kwargs}"
            recorded["from_pretrained"].append((pretrained_path, kwargs))
            return cls()

        def create_voice_clone_prompt(self, **_kw: Any) -> dict[str, Any]:
            return {"ref_audio_tokens": np.zeros((8, 50), dtype=np.int16), "frame_rate": 25.0}

        def generate(self, text: str, duration: float | None = None, **_kw: Any) -> list[np.ndarray]:
            recorded["gen_calls"].append((text, duration))
            if "Kofi" in text:
                self._j0_calls += 1
                # Attempt 1: silent -> fails min_voiced_frac=0.35; Attempt 2: voiced sine -> passes!
                if self._j0_calls == 1:
                    return [np.zeros(24000, dtype=np.float32)]
                return [_make_voiced_sine_24k(dur_s=0.8)]
            return [_make_voiced_sine_24k(dur_s=0.8)]

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        manual_seed=lambda _s: None,
        cuda=types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda _s: None),
        inference_mode=contextlib.nullcontext,
    )
    fake_lang_map = types.SimpleNamespace(LANG_IDS=set())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_snapshot_download))
    monkeypatch.setitem(sys.modules, "omnivoice", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "omnivoice.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "omnivoice.models.omnivoice", types.SimpleNamespace(OmniVoice=_FakeOmniVoice))
    monkeypatch.setitem(sys.modules, "omnivoice.utils", types.SimpleNamespace(lang_map=fake_lang_map))
    monkeypatch.setitem(sys.modules, "omnivoice.utils.lang_map", fake_lang_map)

    sum_p = tmp_path / "ov_sum.json"
    rc = W4P.main(
        [
            "synth-omnivoice-arm",
            "--arm", "arm0",
            "--manifest", str(manifest_p),
            "--ckpt-dir", W4P.OMNIVOICE_BASE_REPO,
            "--subfolder", "checkpoint-45000",
            "--device", "cpu",
            "--summary-json", str(sum_p),
        ]
    )
    assert rc == 0
    # P0 #5 assertions
    assert recorded["snap_calls"] == [(W4P.OMNIVOICE_BASE_REPO, ["checkpoint-45000/*"])]
    assert recorded["from_pretrained"][0][0] == str(fake_snap / "checkpoint-45000")
    # P1 #10 assertions: 3-arg estimate_duration, duration floor applied, error logged to stderr, retry executed
    assert len(recorded["est_calls"]) == 2
    assert recorded["est_calls"][0] == ("Kofi bɛba.", "Kofi bɛkɔ Kumase.", 2.0)
    assert recorded["gen_calls"][0][1] == pytest.approx(2.8)
    assert sum(1 for t, _ in recorded["gen_calls"] if t == "Kofi bɛba.") == 2
    captured = capsys.readouterr()
    assert "boom_est" in captured.err
    assert json.loads(sum_p.read_text(encoding="utf-8"))["n_retries_total"] == 1
    assert out_wav.is_file() and out_wav_fail_est.is_file()


def test_cmd_synth_f5_arm_cf40_voiced_retry_loop(tmp_path: Path, monkeypatch):
    """P1 #10: Verify cmd_synth_f5_arm retries low-voiced CF-40 clips up to max_retries."""
    import contextlib
    import types

    ref_wav = tmp_path / "ref_f5.wav"
    sf.write(str(ref_wav), _make_voiced_sine_24k(dur_s=1.5), 24000, subtype="PCM_16")
    vocab_p = tmp_path / "vocab.txt"
    vocab_p.write_text("\n".join([" ", "a", "b", "e", "ɛ", "k", "ɔ", W4P.CHAO_H, W4P.CHAO_L]) + "\n", encoding="utf-8")
    out_wav = tmp_path / "f5_cf0.wav"
    manifest_p = tmp_path / "f5_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "refs": {"r0": {"ref_wav": str(ref_wav), "ref_text": "Kɔ˥fi˩ bɛ˥kɔ˩."}},
                "jobs": [
                    {
                        "job_id": "f5_j0",
                        "ref_id": "r0",
                        "text": "Kɔ˥fi˩.",
                        "wav_path": str(out_wav),
                        "seed": 7,
                        "min_duration_s": 2.8,
                        "min_voiced_frac": 0.35,
                        "max_retries": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    seen_seeds: list[int] = []

    class _FakeArr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def to(self, *_a: Any, **_kw: Any) -> "_FakeArr":
            return self

        def unsqueeze(self, _ax: int) -> "_FakeArr":
            return self

        def permute(self, *_dims: int) -> "_FakeArr":
            return self

        def __getitem__(self, _idx: Any) -> "_FakeArr":
            return self

        def squeeze(self) -> "_FakeArr":
            return self

        def float(self) -> "_FakeArr":
            return self

        def cpu(self) -> "_FakeArr":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeF5Batch:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.device = "cpu"
            self.model = types.SimpleNamespace(sample=self._sample)
            self.vocoder = types.SimpleNamespace(decode=self._decode)
            self._attempt = 0

        def _sample(self, **kw: Any) -> tuple[_FakeArr, None]:
            seen_seeds.append(int(kw["seed"]))
            self._attempt += 1
            return _FakeArr(np.zeros((1, 10, 8), dtype=np.float32)), None

        def _decode(self, _mel: Any) -> _FakeArr:
            if self._attempt == 1:
                return _FakeArr(np.zeros(24000, dtype=np.float32))
            return _FakeArr(_make_voiced_sine_24k(dur_s=0.8))

    fake_p0 = types.SimpleNamespace(
        F5Batch=_FakeF5Batch,
        F5_SR=24000,
        F5_HOP=256,
        load_ref_audio=lambda _p: (_make_voiced_sine_24k(dur_s=1.5), 0.12),
        f5_ref_text=lambda t: t.strip() + " ",
    )
    fake_torch = types.SimpleNamespace(
        float32="fp32",
        long="int64",
        from_numpy=lambda a: _FakeArr(a),
        tensor=lambda v, **_kw: _FakeArr(np.asarray(v)),
        inference_mode=contextlib.nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "phase0_checks", fake_p0)
    monkeypatch.setitem(sys.modules, "f5_tts", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "f5_tts.model", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "f5_tts.model.utils",
        types.SimpleNamespace(convert_char_to_pinyin=lambda texts: [list(t) for t in texts]),
    )

    sum_p = tmp_path / "f5_sum.json"
    rc = W4P.main(
        [
            "synth-f5-arm",
            "--manifest", str(manifest_p),
            "--ckpt-path", str(tmp_path / "model.pt"),
            "--vocab-path", str(vocab_p),
            "--device", "cpu",
            "--summary-json", str(sum_p),
        ]
    )
    assert rc == 0
    assert seen_seeds == [7, 1016]
    assert json.loads(sum_p.read_text(encoding="utf-8"))["n_retries_total"] == 1
    assert out_wav.is_file()


def test_cmd_prepare_shared_data_reads_speaker_and_speaker_idx_columns(tmp_path: Path, monkeypatch):
    """P1 #8: Verify speaker_id falls back cleanly through speaker_id -> speaker -> speaker_idx (incl. 0)."""
    import io
    import types

    buf = io.BytesIO()
    sf.write(buf, _make_voiced_sine_24k(dur_s=1.5), 24000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    pq_speaker = tmp_path / "shard_speaker.parquet"
    pq_speaker.write_bytes(b"mock-parquet-1")
    pq_spk_idx = tmp_path / "shard_speaker_idx.parquet"
    pq_spk_idx.write_bytes(b"mock-parquet-2")

    shard_tables: dict[str, dict[str, list[Any]]] = {
        str(pq_speaker): {
            "id": ["jw_a", "jw_b"],
            "speaker": ["spk_alpha", "spk_beta"],
            "text": ["Kwame ne Ama kɔɔ sukuu anɔpa yi.", "Yaa bɛba fie nnɛ anwummere."],
            "qc_pass": [True, True],
            "duration": [1.5, 1.5],
            "audio": [{"bytes": wav_bytes}, {"bytes": wav_bytes}],
        },
        str(pq_spk_idx): {
            "id": ["jw_c"],
            "speaker_idx": [0],
            "text": ["Kofi kɔɔ dwam kɔtɔɔ borɔdeɛ."],
            "qc_pass": [True],
            "duration": [1.5],
            "audio": [{"bytes": wav_bytes}],
        },
    }

    class _FakeRowGroup:
        def __init__(self, data: dict[str, list[Any]]) -> None:
            self._data = data

        def to_pydict(self) -> dict[str, list[Any]]:
            return dict(self._data)

    class _FakeParquetFile:
        def __init__(self, path: str) -> None:
            self._tbl = shard_tables[str(path)]
            self.schema_arrow = types.SimpleNamespace(names=list(self._tbl.keys()))
            self.num_row_groups = 1

        def read_row_group(self, _rg: int, columns: list[str] | None = None) -> _FakeRowGroup:
            cols = columns if columns is not None else list(self._tbl.keys())
            return _FakeRowGroup({c: self._tbl[c] for c in cols})

    fake_pq = types.SimpleNamespace(ParquetFile=_FakeParquetFile)
    fake_pa = types.SimpleNamespace(parquet=fake_pq)
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)

    waxal_dummy = tmp_path / "waxal_test_dummy.txt"
    waxal_dummy.write_text("Mekɔɔ Kumase anɔpa yi kɔtɔɔ aduane.\n", encoding="utf-8")

    out_dir = tmp_path / "shared_out"
    rc = W4P.main(
        [
            "prepare-shared-data",
            "--out-dir", str(out_dir),
            "--jw-parquet-files", str(pq_speaker), str(pq_spk_idx),
            "--waxal-aka-test-file", str(waxal_dummy),
            "--no-exclude-waxal-test",
        ]
    )
    assert rc == 0
    rows = [json.loads(ln) for ln in (out_dir / "jw_twi_4shards_untoned.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {r["id"]: r["speaker_id"] for r in rows}
    assert by_id == {"jw_a": "spk_alpha", "jw_b": "spk_beta", "jw_c": "0"}
    stats = json.loads((out_dir / "shared_data_prep_stats.json").read_text(encoding="utf-8"))
    assert stats["unique_speakers"] == 3


def _find_cached_ckpt45000_dir() -> Path | None:
    roots: list[Path] = []
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for hub in roots:
        snaps = hub / "models--ghananlpcommunity--omnivoice-ghana" / "snapshots"
        if snaps.is_dir():
            for cand in sorted(snaps.glob("*/checkpoint-45000/tokenizer.json")):
                if cand.is_file():
                    return cand.parent
    return None


_CACHED_CKPT45000_DIR = _find_cached_ckpt45000_dir()


@pytest.mark.skipif(
    _CACHED_CKPT45000_DIR is None,
    reason="Locally cached checkpoint-45000/tokenizer.json not found in HuggingFace cache",
)
def test_real_cached_checkpoint45000_register_and_audit_invariants():
    """P2 #16: Run register_arm_a_atomic_tokens + assert_arm_a_tokenizer_invariants on real cached checkpoint-45000."""
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(str(_CACHED_CKPT45000_DIR), local_files_only=True)
    assert len(tok) == W4P.OMNIVOICE_BASE_VOCAB_SIZE

    W4P.register_arm_a_atomic_tokens(tok)
    assert len(tok) == W4P.ARM_A_VOCAB_SIZE
    assert tok.convert_tokens_to_ids(W4P.ATOMIC_H) == 151676
    assert tok.convert_tokens_to_ids(W4P.ATOMIC_L) == 151677
    assert tok.convert_tokens_to_ids(W4P.ATOMIC_OPEN_O_UPPER) == 151678
    for ctrl in W4P.OMNIVOICE_CONTROL_TOKENS:
        assert ctrl in tok.all_special_tokens
    assert W4P.ATOMIC_OPEN_O_UPPER not in tok.all_special_tokens

    eval30 = json.loads((WORKTREE_ROOT / "results/stage3_voice_round1/eval_sentences_30.json").read_text(encoding="utf-8"))
    cf40 = json.loads((WORKTREE_ROOT / "results/stage3_eval_v2/minimal_pairs_40.json").read_text(encoding="utf-8"))
    atomic_texts = []
    for txt in [r["text"] for r in eval30] + [r["twi_text"] for r in cf40]:
        tbus = W2.find_akan_tbu_positions(txt)
        tones = ["H" if i % 2 == 0 else "L" for i in range(len(tbus))]
        atomic_texts.append(W4P.apply_wave4_tones(txt, tones, style="atomic", strict=True))

    ref_atomic = W4P.apply_wave4_tones(
        "Ɔkɔmfoɔ Anɔkye bɛkɔ Kumase.",
        ["H", "L", "H", "L", "H", "L", "H", "L", "H", "L", "H"],
        style="atomic",
    )
    audit = W4P.assert_arm_a_tokenizer_invariants(
        tok,
        atomic_texts,
        ref_text_atomic=ref_atomic,
        label="real_ckpt45000_eval30+cf40",
    )
    assert audit["passed"] is True
    assert audit["split_byte_tokens"] == 0
    assert audit["mid_word_mn_splits"] == 0
    assert audit["european_accented_vowels"] == 0
    assert audit["roundtrip_failures"] == 0
    assert audit["upper_open_o_occurrences"] > 0
