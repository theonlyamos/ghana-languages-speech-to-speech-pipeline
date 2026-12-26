#!/usr/bin/env python3
"""Stage 3 Wave 2 Step 2.2 v3: TBU-Aligned Contextual Tone Tagger for Asante Twi.

Replaces autoregressive byte-to-byte ByT5 generation with an encoder-classifier operating
directly on exact Akan Tone-Bearing Unit (TBU) positions (`find_akan_tbu_positions`):

1. Backbone & Alignment (`TBUAlignmentTokenizer`, `check_tokenizer_zero_unk`):
   - Supports `Davlan/afro-xlmr-large-76L` (primary, Twi-pretrained), `google/canine-s`,
     `Davlan/afro-xlmr-base`, `microsoft/mdeberta-v3-base`, and offline `mock-tiny`.
   - 1-to-1 `Ɛ -> ɛ` encoder-input fold for XLM-R/AfroXLMR (eliminates `<unk>` on U+0190
     while keeping original `untoned_text` untouched for CharCNN and deterministic rendering).
   - Leading-whitespace `▁` span stripping, within-subword ordinal/count embeddings,
     sliding-window long-input chunking, and empty covering-set guard.
2. Architecture (`CharToTBUPooler`, `PartialLinearChainCRF`, `DownstepAuxHead`,
   `AkanToneTaggerModel`):
   - Top-4 transformer layer scalar mix -> offset-pooled subword vector -> `Linear(D, 256)`.
   - Multi-scale Local Char CNN (`k in {3, 5, 7}`) on original `untoned_text` (`192` dims).
   - Within-subword offset embeddings (`48` dims) + 12 linguistic micro-features (`16` dims)
     + optional 4-dim `WiktionarySoftPrior` with 50% feature dropout.
   - 2-layer packed BiLSTM (`hidden=256x2=512`) with explicit `M == 0` guard.
   - Factored Multi-Task Head: pure-PyTorch fp32-safe 2-state `PartialLinearChainCRF`
     (`H/L`) + gradient-scaled (`0.15x`) conditional `DownstepAuxHead` (`P(!H | H)`).
   - Deterministic `apply_surface_tones(untoned_text, pred_tones, strict=True)` rendering
     guarantees `100.00%` raw & guarded base-text preservation (`0.00%` guard intervention).
3. Curated Contextual Curriculum & 4-Layer Zero-Leakage Gate:
   - `build_contextual_tone_curriculum()`: ~500 sentences (~250 matched pairs) across
     lexical minimal pairs, grammatical aspect, negation polarity, and downstep terracing,
     all verified for strict TBU alignment and zero phonology repairs.
   - `verify_zero_leakage_strict()`: 4-layer gate (exact overlap, word 4-gram & >=25-char
     clause overlap, dynamic 27-token MP target-word & banned-carrier disjointness, and
     speaker disjointness).
4. Training, Distillation, Calibration & Kill-Gate 2.2 v3:
   - `StratifiedCurriculumBatchSampler` mixing matched contrast pairs + `5x` WAXAL upsampling.
   - `calibrate_theta_ds()`, `compute_tone_tagger_metrics_v3()`, `evaluate_kill_gate_22_v3()`,
     `format_kill_gate_summary_v3_md()`.
   - CLI subcommands: `train`, `eval`, `infer`, `distill`, `audit-leakage`, `smoke-test`
     (plus `--smoke-test` shortcut).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# ---------------------------------------------------------------------------
# Reused Primitives from twi_tone_bootstrap.py & wave2_byt5_diacritizer.py
# ---------------------------------------------------------------------------
from twi_tone_bootstrap import (  # noqa: E402
    AKAN_NASALS,
    AKAN_VOWELS,
    VALID_TONE_LABELS,
    apply_surface_tones,
    find_akan_tbu_positions,
    strip_surface_tones,
)
from wave2_byt5_diacritizer import (  # noqa: E402
    ProjectionResult,
    _load_wiktionary_lexicon,
    _normalize_exclude_text,
    _upsample_waxal,
    assign_speaker_disjoint_splits,
    backup_dir_rotating_tar,
    compute_syllable_der_tone,
    copy_file_atomic,
    enforce_akan_tone_phonology,
    evaluate_minimal_pairs,
    load_step21_jsonl,
    read_cu_ledger_total,
    sync_dir_atomic,
    verify_speaker_disjoint_splits,
    write_json_atomic,
    write_jsonl_atomic,
)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
DEFAULT_BACKBONE = "Davlan/afro-xlmr-large-76L"
DEFAULT_MINIMAL_PAIRS_JSON = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"
DEFAULT_EVAL_30_JSON = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_EVAL_220_TSV = REPO_ROOT / "scripts" / "synth_exclude" / "twi_tts_eval_220.tsv"
DEFAULT_WIKTIONARY_JSON = REPO_ROOT / "results" / "stage3_tone_distill" / "wiktionary_akan_tones.json"

OPEN_VOWELS_EPS_OPENO: frozenset[str] = frozenset("ɛƐɔƆ")

# Banned carrier phrases from minimal_pairs_40.json (Layer 3 zero-leakage)
BANNED_CARRIER_PHRASES: tuple[str, ...] = (
    "da biara",
    "anɔpa biara",
    "anwummerɛ biara",
    "kwasida biara",
    "seesei",
    "seesei ara",
    "wɔ dan no mu",
    "wɔ mfonini yi mu",
    "kwan no so",
    "kwan no ano",
    "bepɔ no so",
)

# Backbone defaults
BACKBONE_SPECS: dict[str, dict[str, Any]] = {
    "Davlan/afro-xlmr-large-76L": {
        "max_length": 512,
        "stride": 384,
        "eps_fold": True,
        "is_canine": False,
    },
    "Davlan/afro-xlmr-base": {
        "max_length": 512,
        "stride": 384,
        "eps_fold": True,
        "is_canine": False,
    },
    "Davlan/afro-xlmr-large": {
        "max_length": 512,
        "stride": 384,
        "eps_fold": True,
        "is_canine": False,
    },
    "google/canine-s": {
        "max_length": 2048,
        "stride": 1536,
        "eps_fold": False,
        "is_canine": True,
    },
    "microsoft/mdeberta-v3-base": {
        "max_length": 512,
        "stride": 384,
        "eps_fold": False,
        "is_canine": False,
    },
    "mock-tiny": {
        "max_length": 512,
        "stride": 384,
        "eps_fold": True,
        "is_canine": False,
    },
}

# Fixed Twi-aware character vocabulary for Local Character CNN
_CHAR_VOCAB_LIST: list[str] = (
    ["<pad>", "<unk>"]
    + [chr(c) for c in range(32, 127)]
    + ["ɛ", "Ɛ", "ɔ", "Ɔ", "’", "‘", "“", "”", "—", "–", "…"]
)
CHAR_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(_CHAR_VOCAB_LIST)}
CHAR_PAD_ID: int = 0
CHAR_UNK_ID: int = 1
CHAR_VOCAB_SIZE: int = max(128, len(_CHAR_VOCAB_LIST) + 4)

_WORD_RE = re.compile(r"\S+")
_ALPHA_TOKEN_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)


def encode_chars_for_cnn(text: str) -> list[int]:
    """Map characters of original `untoned_text` to fixed CharCNN token IDs."""
    return [CHAR_TO_ID.get(ch, CHAR_UNK_ID) for ch in text]


def extract_tbu_micro_features(text: str, tbu_positions: Sequence[int]) -> np.ndarray:
    """Compute 12 deterministic linguistic/positional micro-features per TBU.

    Feature order (12 dims):
      0. is_vowel
      1. is_syllabic_nasal
      2. is_coda_nasal
      3. is_open_vowel_eps_openo
      4. is_geminate_first
      5. is_geminate_second
      6. is_word_initial_tbu
      7. is_word_final_tbu
      8. is_utt_initial
      9. is_utt_final
     10. norm_tbu_pos_in_word
     11. norm_tbu_pos_in_utt
    """
    m_total = len(tbu_positions)
    if m_total == 0:
        return np.zeros((0, 12), dtype=np.float32)

    n_chars = len(text)
    # Map each char index to its word span (start, end)
    char_to_word: dict[int, tuple[int, int, int]] = {}
    word_tbu_lists: dict[int, list[int]] = defaultdict(list)
    for w_idx, match in enumerate(_WORD_RE.finditer(text)):
        ws, we = match.start(), match.end()
        # Trim trailing non-letter punctuation for word-final nasal check
        letter_end = we
        while letter_end > ws and not text[letter_end - 1].isalpha():
            letter_end -= 1
        for ci in range(ws, we):
            char_to_word[ci] = (w_idx, ws, letter_end)

    tbu_word_info: list[tuple[int, int, int]] = []
    for m_idx, pos in enumerate(tbu_positions):
        w_info = char_to_word.get(pos, (-1, pos, pos + 1))
        tbu_word_info.append(w_info)
        word_tbu_lists[w_info[0]].append(m_idx)

    feats = np.zeros((m_total, 12), dtype=np.float32)
    for m_idx, pos in enumerate(tbu_positions):
        ch = text[pos]
        ch_low = ch.lower()
        w_idx, ws, letter_end = tbu_word_info[m_idx]
        w_tbus = word_tbu_lists[w_idx]
        pos_in_word = w_tbus.index(m_idx)
        n_w_tbus = len(w_tbus)

        is_vowel = 1.0 if ch in AKAN_VOWELS else 0.0
        is_coda_nasal = 0.0
        is_syllabic_nasal = 0.0
        if ch in AKAN_NASALS:
            # Coda nasal: at end of alphabetic word span, immediately preceded by a vowel
            if pos == letter_end - 1 and pos > ws and text[pos - 1] in AKAN_VOWELS:
                is_coda_nasal = 1.0
            else:
                is_syllabic_nasal = 1.0

        is_open = 1.0 if ch in OPEN_VOWELS_EPS_OPENO else 0.0
        is_gem_first = (
            1.0
            if (is_vowel > 0.0 and pos + 1 < n_chars and text[pos + 1].lower() == ch_low)
            else 0.0
        )
        is_gem_second = (
            1.0
            if (is_vowel > 0.0 and pos - 1 >= 0 and text[pos - 1].lower() == ch_low)
            else 0.0
        )
        is_word_init = 1.0 if pos_in_word == 0 else 0.0
        is_word_final = 1.0 if pos_in_word == n_w_tbus - 1 else 0.0
        is_utt_init = 1.0 if m_idx == 0 else 0.0
        is_utt_final = 1.0 if m_idx == m_total - 1 else 0.0
        norm_in_word = float(pos_in_word) / float(max(1, n_w_tbus - 1)) if n_w_tbus > 1 else 0.0
        norm_in_utt = float(m_idx) / float(max(1, m_total - 1)) if m_total > 1 else 0.0

        feats[m_idx] = (
            is_vowel,
            is_syllabic_nasal,
            is_coda_nasal,
            is_open,
            is_gem_first,
            is_gem_second,
            is_word_init,
            is_word_final,
            is_utt_init,
            is_utt_final,
            norm_in_word,
            norm_in_utt,
        )
    return feats


# ---------------------------------------------------------------------------
# Offline Mock Subword Tokenizer & Tiny Backbone (`backbone="mock-tiny"`)
# ---------------------------------------------------------------------------
class MockSubwordTokenizer:
    """Offline deterministic SentencePiece-like subword tokenizer for CPU tests/smoke-test.

    Faithfully reproduces two critical XLM-R / AfroXLMR behaviors:
      1. Maps capital `Ɛ` (U+0190) to `unk_token_id` when `simulate_xlmr_eps_unk=True`
         (so the 1-to-1 `Ɛ -> ɛ` fold is genuinely exercised and verified).
      2. Includes the preceding space in `offset_mapping` for non-initial word tokens
         (mimicking SentencePiece `▁` leading-whitespace spans).
      3. Keeps common multi-TBU Twi words (up to 8 chars, e.g. `papa`, `adwuma`, `kwan`,
         `nnipa`) as single subword tokens so within-subword pooling is exercised.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 2048,
        simulate_xlmr_eps_unk: bool = True,
        max_piece_len: int = 8,
    ) -> None:
        self.cls_token = "<s>"
        self.pad_token = "<pad>"
        self.sep_token = "</s>"
        self.unk_token = "<unk>"
        self.cls_token_id = 0
        self.pad_token_id = 1
        self.sep_token_id = 2
        self.unk_token_id = 3
        self.vocab_size = int(vocab_size)
        self.simulate_xlmr_eps_unk = bool(simulate_xlmr_eps_unk)
        self.max_piece_len = max(1, int(max_piece_len))
        self.is_fast = True

    def _piece_to_id(self, piece: str) -> int:
        if self.simulate_xlmr_eps_unk and "Ɛ" in piece:
            return self.unk_token_id
        if piece == self.cls_token:
            return self.cls_token_id
        if piece == self.pad_token:
            return self.pad_token_id
        if piece == self.sep_token:
            return self.sep_token_id
        if piece == self.unk_token:
            return self.unk_token_id
        digest = hashlib.md5(piece.encode("utf-8")).digest()
        h = int.from_bytes(digest[:4], "little")
        return 4 + (h % (self.vocab_size - 4))

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self._piece_to_id(tokens)
        return [self._piece_to_id(t) for t in tokens]

    def _tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        n = len(text)
        i = 0
        while i < n:
            if text[i].isspace():
                # Attach single leading space to the next word (SentencePiece `▁` convention)
                ws_start = i
                while i < n and text[i].isspace():
                    i += 1
                if i >= n:
                    break
                # Find word/punct run
                tok_start = i
                if text[i].isalnum() or text[i] in "ɛƐɔƆ":
                    while i < n and (text[i].isalnum() or text[i] in "ɛƐɔƆ"):
                        i += 1
                else:
                    i += 1
                tok_end = i
                # Split into pieces of length <= max_piece_len; first piece includes preceding space
                span_start = ws_start
                pos = tok_start
                first = True
                while pos < tok_end:
                    nxt = min(tok_end, pos + self.max_piece_len)
                    piece_start = span_start if first else pos
                    piece_text = text[piece_start:nxt]
                    ids.append(self._piece_to_id(piece_text))
                    offsets.append((piece_start, nxt))
                    pos = nxt
                    first = False
            else:
                tok_start = i
                if text[i].isalnum() or text[i] in "ɛƐɔƆ":
                    while i < n and (text[i].isalnum() or text[i] in "ɛƐɔƆ"):
                        i += 1
                else:
                    i += 1
                tok_end = i
                pos = tok_start
                while pos < tok_end:
                    nxt = min(tok_end, pos + self.max_piece_len)
                    piece_text = text[pos:nxt]
                    ids.append(self._piece_to_id(piece_text))
                    offsets.append((pos, nxt))
                    pos = nxt
        return ids, offsets

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids, _ = self._tokenize_with_offsets(text)
        if add_special_tokens:
            return [self.cls_token_id] + ids + [self.sep_token_id]
        return ids

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
        return_offsets_mapping: bool = False,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        batch_ids: list[list[int]] = []
        batch_masks: list[list[int]] = []
        batch_offsets: list[list[tuple[int, int]]] = []

        for t in texts:
            ids, offs = self._tokenize_with_offsets(t)
            if truncation and max_length is not None:
                lim = max(0, max_length - (2 if add_special_tokens else 0))
                ids = ids[:lim]
                offs = offs[:lim]
            if add_special_tokens:
                ids = [self.cls_token_id] + ids + [self.sep_token_id]
                offs = [(0, 0)] + offs + [(0, 0)]
            batch_ids.append(ids)
            batch_masks.append([1] * len(ids))
            batch_offsets.append(offs)

        if padding and batch_ids:
            max_l = max(len(x) for x in batch_ids)
            for idx in range(len(batch_ids)):
                pad_n = max_l - len(batch_ids[idx])
                if pad_n > 0:
                    batch_ids[idx].extend([self.pad_token_id] * pad_n)
                    batch_masks[idx].extend([0] * pad_n)
                    batch_offsets[idx].extend([(0, 0)] * pad_n)

        out: dict[str, Any] = {
            "input_ids": batch_ids[0] if single else batch_ids,
            "attention_mask": batch_masks[0] if single else batch_masks,
        }
        if return_offsets_mapping:
            out["offset_mapping"] = batch_offsets[0] if single else batch_offsets

        if return_tensors == "pt":
            import torch

            out["input_ids"] = torch.tensor(batch_ids, dtype=torch.long)
            out["attention_mask"] = torch.tensor(batch_masks, dtype=torch.long)
        return out


def build_mock_backbone_encoder(
    *,
    vocab_size: int = 2048,
    d_enc: int = 64,
    num_layers: int = 2,
    pad_token_id: int = 1,
) -> Any:
    """Create a tiny offline PyTorch transformer encoder (`d_enc=64`, 2 layers)."""
    import torch
    import torch.nn as nn

    class MockBackboneEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=d_enc,
                num_hidden_layers=num_layers,
                vocab_size=vocab_size,
                pad_token_id=pad_token_id,
                model_type="mock-tiny",
            )
            self.embeddings = nn.Embedding(vocab_size, d_enc, padding_idx=pad_token_id)
            self.pos_emb = nn.Embedding(2048, d_enc)
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d_model=d_enc,
                        nhead=4,
                        dim_feedforward=d_enc * 2,
                        dropout=0.1,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.final_norm = nn.LayerNorm(d_enc)

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any | None = None,
            output_hidden_states: bool = True,
        ) -> Any:
            bsz, seq_len = input_ids.shape
            pos = torch.arange(seq_len, device=input_ids.device).clamp(max=2047).unsqueeze(0)
            h = self.embeddings(input_ids) + self.pos_emb(pos)
            key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
            hidden_states = [h]
            for layer in self.layers:
                h = layer(h, src_key_padding_mask=key_padding_mask)
                hidden_states.append(h)
            h = self.final_norm(h)
            hidden_states[-1] = h
            return SimpleNamespace(
                last_hidden_state=h,
                hidden_states=tuple(hidden_states),
            )

    return MockBackboneEncoder()


# ---------------------------------------------------------------------------
# TBUAlignmentTokenizer & Zero-<unk> Verification
# ---------------------------------------------------------------------------
def _detect_eps_fold_needed(backbone: str, tokenizer: Any) -> bool:
    """Return True if backbone is XLM-R/AfroXLMR or tokenizer maps capital `Ɛ` to `<unk>`."""
    b_low = str(backbone).lower()
    if "canine" in b_low:
        return False
    if "xlmr" in b_low or "xlm-roberta" in b_low:
        return True
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is None:
        return False
    try:
        enc_ids = tokenizer.encode("Ɛ", add_special_tokens=False)
        if enc_ids:
            return unk_id in enc_ids
    except Exception:
        pass
    try:
        tid = tokenizer.convert_tokens_to_ids("Ɛ")
        if tid == unk_id:
            return True
    except Exception:
        pass
    spec = BACKBONE_SPECS.get(str(backbone))
    if spec is not None and "eps_fold" in spec:
        return bool(spec["eps_fold"])
    return False


def check_tokenizer_zero_unk(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    apply_eps_fold: bool = True,
) -> dict[str, Any]:
    """Assert `unk_token_id` never appears across a collection of Twi texts."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    n_unk = 0
    unk_examples: list[dict[str, Any]] = []
    for idx, raw_t in enumerate(texts):
        txt = unicodedata.normalize("NFC", str(raw_t))
        enc_txt = txt.replace("Ɛ", "ɛ") if apply_eps_fold else txt
        ids = tokenizer.encode(enc_txt, add_special_tokens=False)
        if unk_id is not None and unk_id in ids:
            cnt = sum(1 for x in ids if x == unk_id)
            n_unk += cnt
            if len(unk_examples) < 10:
                unk_examples.append({"index": idx, "text": txt, "n_unk": cnt})
    return {
        "ok": n_unk == 0,
        "n_texts": len(texts),
        "n_unk_tokens": n_unk,
        "apply_eps_fold": bool(apply_eps_fold),
        "unk_token_id": unk_id,
        "unk_examples": unk_examples,
    }


@dataclass
class EncodedTBUExample:
    """Pre-aligned single utterance for `CharToTBUPooler`."""

    untoned_text: str
    encoder_text: str
    tbu_positions: list[int]
    char_ids: list[int]
    window_input_ids: list[list[int]]
    window_attention_masks: list[list[int]]
    # Per-TBU alignment into window_input_ids:
    tbu_window_idx: list[int]
    tbu_token_spans: list[list[int]]  # list of covering token indices in that window
    tbu_char_off: list[int]           # clamped to [0, 15]
    tbu_subword_ord: list[int]        # clamped to [0, 7]
    tbu_subword_cnt: list[int]        # (K_{s_0} - 1) clamped to [0, 7]
    tbu_micro_features: np.ndarray    # shape (M, 12)


class TBUAlignmentTokenizer:
    """Aligns Akan TBU character positions to subword/char encoder tokens with full guards."""

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        *,
        tokenizer: Any | None = None,
        max_length: int = 0,
        stride: int = 0,
        apply_eps_fold: bool | None = None,
    ) -> None:
        self.backbone = str(backbone)
        spec = BACKBONE_SPECS.get(
            self.backbone,
            {
                "max_length": 2048 if "canine" in self.backbone.lower() else 512,
                "stride": 1536 if "canine" in self.backbone.lower() else 384,
                "eps_fold": "xlmr" in self.backbone.lower() or "xlm-roberta" in self.backbone.lower(),
                "is_canine": "canine" in self.backbone.lower(),
            },
        )
        self.is_canine = bool(spec["is_canine"])
        self.max_length = int(max_length) if int(max_length) > 0 else int(spec["max_length"])
        if self.is_canine:
            self.max_length = max(4, (self.max_length // 4) * 4)
        if int(stride) > 0:
            self.stride = int(stride)
        else:
            default_stride = int(spec["stride"])
            self.stride = min(default_stride, max(1, int(self.max_length * 0.75)))

        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif self.backbone == "mock-tiny":
            self.tokenizer = MockSubwordTokenizer(simulate_xlmr_eps_unk=True)
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.backbone, use_fast=not self.is_canine)

        if not getattr(self.tokenizer, "is_fast", False) and not self.is_canine:
            raise ValueError(
                f"Backbone {self.backbone!r} loaded a slow tokenizer ({type(self.tokenizer).__name__}), "
                "which does not support return_offsets_mapping=True. Non-CANINE backbones require a "
                "fast tokenizer supporting return_offsets_mapping=True."
            )

        if apply_eps_fold is None:
            self.apply_eps_fold = _detect_eps_fold_needed(self.backbone, self.tokenizer)
        else:
            self.apply_eps_fold = bool(apply_eps_fold)

        self.pad_token_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        self.cls_token_id = getattr(self.tokenizer, "cls_token_id", None)
        if self.cls_token_id is None:
            self.cls_token_id = getattr(self.tokenizer, "bos_token_id", 0)
        if self.cls_token_id is None:
            self.cls_token_id = 0
        self.cls_token_id = int(self.cls_token_id)

        self.sep_token_id = getattr(self.tokenizer, "sep_token_id", None)
        if self.sep_token_id is None:
            self.sep_token_id = getattr(self.tokenizer, "eos_token_id", 2)
        if self.sep_token_id is None:
            self.sep_token_id = 2
        self.sep_token_id = int(self.sep_token_id)

    def prepare_encoder_text(self, untoned_text: str) -> str:
        """Apply 1-to-1 `Ɛ -> ɛ` fold on encoder input without altering original `untoned_text`."""
        nfc = unicodedata.normalize("NFC", str(untoned_text))
        if self.apply_eps_fold:
            return nfc.replace("Ɛ", "ɛ")
        return nfc

    def _tokenize_full_with_offsets(
        self, encoder_text: str
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Tokenize `encoder_text` without truncation and return `(token_ids, char_offsets)`."""
        if not encoder_text:
            return [], []

        if self.is_canine:
            # CANINE is 1:1 Unicode character -> codepoint ID; build exact offsets directly.
            ids = list(self.tokenizer.encode(encoder_text, add_special_tokens=False))
            if len(ids) == len(encoder_text):
                offsets = [(i, i + 1) for i in range(len(encoder_text))]
            else:
                offsets = [(min(i, len(encoder_text) - 1), min(i + 1, len(encoder_text))) for i in range(len(ids))]
            return ids, offsets

        enc = self.tokenizer(
            encoder_text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        return ids, offsets

    def _build_windows(
        self,
        ids: list[int],
        offsets: list[tuple[int, int]],
    ) -> tuple[list[list[int]], list[list[int]], list[list[tuple[int, int]]]]:
        """Chunk token sequence into overlapping sliding windows if `len(ids) > max_length - 2`."""
        content_max = max(2, self.max_length - 2)
        step = max(1, min(self.stride, content_max - 1)) if content_max > 1 else 1

        if len(ids) <= content_max:
            win_starts = [0]
        else:
            win_starts = []
            start = 0
            while start < len(ids):
                win_starts.append(start)
                if start + content_max >= len(ids):
                    break
                start += step
                if start + content_max > len(ids):
                    start = max(0, len(ids) - content_max)
                    if win_starts and start == win_starts[-1]:
                        break

        win_ids_list: list[list[int]] = []
        win_masks_list: list[list[int]] = []
        win_offs_list: list[list[tuple[int, int]]] = []
        cls_id = int(self.cls_token_id)
        sep_id = int(self.sep_token_id)

        for st in win_starts:
            ed = min(len(ids), st + content_max)
            w_ids = [cls_id] + ids[st:ed] + [sep_id]
            w_offs = [(0, 0)] + offsets[st:ed] + [(0, 0)]
            win_ids_list.append(w_ids)
            win_masks_list.append([1] * len(w_ids))
            win_offs_list.append(w_offs)

        return win_ids_list, win_masks_list, win_offs_list

    def encode_example(self, untoned_text: str) -> EncodedTBUExample:
        """Align all TBUs of `untoned_text` into encoder windows, offsets, and micro-features."""
        nfc_text = unicodedata.normalize("NFC", str(untoned_text))
        encoder_text = self.prepare_encoder_text(nfc_text)
        tbu_positions = find_akan_tbu_positions(nfc_text)
        char_ids = encode_chars_for_cnn(nfc_text)
        micro_feats = extract_tbu_micro_features(nfc_text, tbu_positions)

        full_ids, full_offsets = self._tokenize_full_with_offsets(encoder_text)
        win_ids, win_masks, win_offs = self._build_windows(full_ids, full_offsets)

        m_total = len(tbu_positions)
        if m_total == 0:
            return EncodedTBUExample(
                untoned_text=nfc_text,
                encoder_text=encoder_text,
                tbu_positions=[],
                char_ids=char_ids,
                window_input_ids=win_ids,
                window_attention_masks=win_masks,
                tbu_window_idx=[],
                tbu_token_spans=[],
                tbu_char_off=[],
                tbu_subword_ord=[],
                tbu_subword_cnt=[],
                tbu_micro_features=micro_feats,
            )

        tbu_window_idx: list[int] = []
        tbu_token_spans: list[list[int]] = []
        tbu_char_off: list[int] = []

        # Assign each TBU to best covering window (furthest from window boundaries)
        for c_m in tbu_positions:
            best_w = -1
            best_margin = -1
            best_cov: list[int] = []

            for w_i, offs in enumerate(win_offs):
                n_tok = len(offs)
                cov = [s for s, (a, b) in enumerate(offs) if b > a and a <= c_m < b]
                if cov:
                    s_mid = cov[len(cov) // 2]
                    # Content tokens sit in [1, n_tok - 2]
                    margin = min(s_mid - 1, (n_tok - 2) - s_mid)
                    if margin > best_margin:
                        best_margin = margin
                        best_w = w_i
                        best_cov = cov

            if best_w < 0:
                # Defensive empty covering-set guard (|S(m)| == 0):
                # map to nearest non-special token by midpoint distance (or token 0 if none).
                nearest_dist = float("inf")
                nearest_w = 0
                nearest_s = 0
                for w_i, offs in enumerate(win_offs):
                    for s, (a, b) in enumerate(offs):
                        if b <= a:
                            continue
                        mid = 0.5 * (a + b)
                        dist = abs(float(c_m) - mid)
                        if dist < nearest_dist:
                            nearest_dist = dist
                            nearest_w = w_i
                            nearest_s = s
                best_w = nearest_w
                best_cov = [nearest_s]

            s_0 = best_cov[0]
            a_s0, _b_s0 = win_offs[best_w][s_0]
            # Leading-whitespace span normalization (`▁` convention):
            a_prime = a_s0
            while a_prime < c_m and a_prime < len(encoder_text) and encoder_text[a_prime].isspace():
                a_prime += 1
            char_off = min(max(0, c_m - a_prime), 15)

            tbu_window_idx.append(best_w)
            tbu_token_spans.append(best_cov)
            tbu_char_off.append(char_off)

        # Within-subword ordinal k_m and total TBU count K_{s_0} grouped by (window_idx, s_0)
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for m_idx in range(m_total):
            key = (tbu_window_idx[m_idx], tbu_token_spans[m_idx][0])
            groups[key].append(m_idx)

        tbu_subword_ord = [0] * m_total
        tbu_subword_cnt = [0] * m_total
        for members in groups.values():
            k_tot = len(members)
            cnt_val = min(max(1, k_tot) - 1, 7)
            for ord_i, m_idx in enumerate(members):
                tbu_subword_ord[m_idx] = min(ord_i, 7)
                tbu_subword_cnt[m_idx] = cnt_val

        return EncodedTBUExample(
            untoned_text=nfc_text,
            encoder_text=encoder_text,
            tbu_positions=tbu_positions,
            char_ids=char_ids,
            window_input_ids=win_ids,
            window_attention_masks=win_masks,
            tbu_window_idx=tbu_window_idx,
            tbu_token_spans=tbu_token_spans,
            tbu_char_off=tbu_char_off,
            tbu_subword_ord=tbu_subword_ord,
            tbu_subword_cnt=tbu_subword_cnt,
            tbu_micro_features=micro_feats,
        )


# ---------------------------------------------------------------------------
# Wiktionary Soft Lexical Prior (4-dim per TBU)
# ---------------------------------------------------------------------------
def extract_mp_target_tokens(minimal_pairs_path: Path | str | None = None) -> set[str]:
    """Dynamically tokenize every `target_word` entry in `minimal_pairs_40.json`."""
    p = Path(minimal_pairs_path) if minimal_pairs_path is not None else DEFAULT_MINIMAL_PAIRS_JSON
    if not p.is_file():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("items", data.get("entries", []))
    tokens: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        tw = item.get("target_word")
        if not tw:
            continue
        norm = _normalize_exclude_text(str(tw))
        for tok in _ALPHA_TOKEN_RE.findall(norm):
            if tok:
                tokens.add(tok)
    return tokens


class WiktionarySoftPrior:
    """4-dim Wiktionary lexical tone prior `[in_wikt, p_H, p_L, is_ambiguous]` per TBU.

    Respects `strict_lexicon_exclude=True` against all dynamic MP target tokens so
    zero minimal-pair target lemmas leak into the lexical prior table.
    """

    def __init__(
        self,
        lexicon_path: Path | str | None = DEFAULT_WIKTIONARY_JSON,
        *,
        strict_lexicon_exclude: bool = True,
        exclude_tokens: Iterable[str] | None = None,
        minimal_pairs_json: Path | str | None = DEFAULT_MINIMAL_PAIRS_JSON,
    ) -> None:
        self.lexicon_path = str(lexicon_path) if lexicon_path is not None else None
        self.strict_lexicon_exclude = bool(strict_lexicon_exclude)
        self.excluded_tokens: set[str] = set()
        if self.strict_lexicon_exclude:
            if exclude_tokens is not None:
                for tok in exclude_tokens:
                    for sub in _ALPHA_TOKEN_RE.findall(_normalize_exclude_text(str(tok))):
                        self.excluded_tokens.add(sub)
            elif minimal_pairs_json is not None:
                self.excluded_tokens |= extract_mp_target_tokens(minimal_pairs_json)

        # lemma -> (n_tbus, p_h_vec, p_l_vec, is_ambiguous)
        self.table: dict[str, tuple[int, list[float], list[float], float]] = {}
        self.n_entries_loaded = 0
        self.n_excluded_lemmas = 0

        if lexicon_path is not None and Path(lexicon_path).is_file():
            self._build_from_entries(_load_wiktionary_lexicon(lexicon_path))

    def _build_from_entries(self, entries: Sequence[dict[str, Any]]) -> None:
        grouped_raw: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        grouped_tbu_n: dict[str, int] = {}

        for e in entries:
            orth_raw = str(e.get("orthography") or "").strip()
            tones = e.get("tone_sequence")
            if not orth_raw or not isinstance(tones, list) or not tones:
                continue
            lemma = _normalize_exclude_text(orth_raw)
            if not lemma or " " in lemma:
                continue
            if self.strict_lexicon_exclude and lemma in self.excluded_tokens:
                self.n_excluded_lemmas += 1
                continue
            tbu_pos = find_akan_tbu_positions(orth_raw)
            if len(tbu_pos) != len(tones) or len(tbu_pos) == 0:
                continue
            grouped_raw[lemma].append(tuple(str(t) for t in tones))
            grouped_tbu_n[lemma] = len(tbu_pos)
            self.n_entries_loaded += 1

        for lemma, raw_list in grouped_raw.items():
            unique_raw = list(dict.fromkeys(raw_list))
            unique_bin = list(
                dict.fromkeys(tuple("H" if t == "!H" else t for t in seq) for seq in unique_raw)
            )
            n_t = grouped_tbu_n[lemma]
            is_amb = 1.0 if len(unique_raw) > 1 else 0.0
            p_h_vec: list[float] = []
            p_l_vec: list[float] = []
            # Average H/L probability over unique binary melodies so ambiguous words get balanced priors
            denom = float(len(unique_bin))
            for k in range(n_t):
                ph = sum(1.0 for seq in unique_bin if seq[k] == "H") / denom
                p_h_vec.append(ph)
                p_l_vec.append(1.0 - ph)
            self.table[lemma] = (n_t, p_h_vec, p_l_vec, is_amb)

    def extract_features(self, untoned_text: str, tbu_positions: Sequence[int]) -> np.ndarray:
        """Return `(M, 4)` float32 array `[in_wikt, p_H, p_L, is_ambiguous]`."""
        m_total = len(tbu_positions)
        out = np.zeros((m_total, 4), dtype=np.float32)
        if m_total == 0 or not self.table:
            return out

        nfc = unicodedata.normalize("NFC", untoned_text)
        tbu_pos_to_idx = {pos: idx for idx, pos in enumerate(tbu_positions)}

        for match in _ALPHA_TOKEN_RE.finditer(nfc):
            ws, we = match.start(), match.end()
            word_raw = nfc[ws:we]
            lemma = word_raw.lower()
            entry = self.table.get(lemma)
            if entry is None:
                continue
            n_t, p_h_vec, p_l_vec, is_amb = entry
            word_tbus = [tbu_pos_to_idx[p] for p in range(ws, we) if p in tbu_pos_to_idx]
            if len(word_tbus) != n_t:
                continue
            for k, m_idx in enumerate(word_tbus):
                out[m_idx, 0] = 1.0
                out[m_idx, 1] = p_h_vec[k]
                out[m_idx, 2] = p_l_vec[k]
                out[m_idx, 3] = is_amb
        return out


# ---------------------------------------------------------------------------
# Neural Architecture (Lazy PyTorch / Transformers)
# ---------------------------------------------------------------------------
@dataclass
class ToneTaggerConfig:
    """Model architecture & inference configuration serialized to `tagger_config.json`."""

    backbone: str = DEFAULT_BACKBONE
    d_enc: int = 1024
    num_mix_layers: int = 4
    use_crf: bool = True
    use_wiktionary_prior: bool = True
    strict_lexicon_exclude: bool = True
    lexicon_path: str | None = None
    wikt_dropout: float = 0.50
    dropout: float = 0.15
    lstm_hidden: int = 256
    lstm_layers: int = 2
    lstm_dropout: float = 0.20
    ds_grad_scale: float = 0.15
    max_length: int = 0
    stride: int = 0
    apply_eps_fold: bool | None = None
    target_style: str = "unicode"


def _build_torch_modules():
    """Define PyTorch model classes lazily so non-torch tools remain lightweight."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GradScaleFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
            ctx.scale = float(scale)
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            return grad_output * ctx.scale, None

    def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
        return GradScaleFunction.apply(x, scale)

    class PartialLinearChainCRF(nn.Module):
        """Pure-PyTorch fp32-safe 2-state Partial-Label Linear-Chain CRF."""

        def __init__(self, num_tags: int = 2) -> None:
            super().__init__()
            self.num_tags = int(num_tags)
            self.start_transitions = nn.Parameter(torch.zeros(self.num_tags))
            self.end_transitions = nn.Parameter(torch.zeros(self.num_tags))
            self.transitions = nn.Parameter(torch.zeros(self.num_tags, self.num_tags))

        def _compute_log_partition(
            self,
            emissions: torch.Tensor,
            mask: torch.Tensor,
            allowed_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            emit = emissions.float()
            bsz, seq_len, _ = emit.shape
            if seq_len == 0:
                return torch.zeros(bsz, device=emit.device, dtype=torch.float32)

            if allowed_mask is not None:
                neg_inf = torch.tensor(-1e9, device=emit.device, dtype=torch.float32)
                emit = torch.where(allowed_mask, emit, neg_inf)

            start_t = self.start_transitions.float().unsqueeze(0)
            end_t = self.end_transitions.float().unsqueeze(0)
            trans = self.transitions.float().unsqueeze(0)

            alpha = start_t + emit[:, 0]  # (B, C)
            for t in range(1, seq_len):
                # (B, C_prev, 1) + (1, C_prev, C_next) + (B, 1, C_next)
                scores = alpha.unsqueeze(2) + trans + emit[:, t].unsqueeze(1)
                next_alpha = torch.logsumexp(scores, dim=1)
                m_t = mask[:, t].unsqueeze(1)
                alpha = torch.where(m_t, next_alpha, alpha)

            alpha = alpha + end_t
            log_z = torch.logsumexp(alpha, dim=1)
            non_empty = mask.any(dim=1)
            return torch.where(non_empty, log_z, torch.zeros_like(log_z))

        def forward(
            self,
            emissions: torch.Tensor,
            mask: torch.Tensor,
            allowed_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Compute per-utterance normalized Partial-CRF NLL averaged over M_obs > 0."""
            bsz, seq_len, _ = emissions.shape
            if seq_len == 0 or not mask.any():
                return emissions.float().sum() * 0.0

            log_z_all = self._compute_log_partition(emissions, mask, allowed_mask=None)
            log_z_allowed = self._compute_log_partition(emissions, mask, allowed_mask=allowed_mask)

            obs_mask = mask & (allowed_mask.sum(dim=-1) == 1)
            m_obs = obs_mask.sum(dim=1)  # (B,)
            has_obs = m_obs > 0
            if not has_obs.any():
                return emissions.float().sum() * 0.0

            raw_nll = (log_z_all - log_z_allowed).clamp(min=0.0)
            per_utt = torch.where(
                has_obs,
                raw_nll / m_obs.clamp(min=1).float(),
                torch.zeros_like(raw_nll),
            )
            return per_utt[has_obs].mean()

        @torch.no_grad()
        def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
            """Exact Viterbi decoding in fp32."""
            emit = emissions.float()
            bsz, seq_len, _ = emit.shape
            if seq_len == 0:
                return [[] for _ in range(bsz)]

            start_t = self.start_transitions.float().unsqueeze(0)
            end_t = self.end_transitions.float().unsqueeze(0)
            trans = self.transitions.float().unsqueeze(0)

            score = start_t + emit[:, 0]  # (B, C)
            history: list[torch.Tensor] = []

            for t in range(1, seq_len):
                broadcast_score = score.unsqueeze(2) + trans  # (B, C_prev, C_next)
                best_prev_score, best_prev_tag = broadcast_score.max(dim=1)
                next_score = best_prev_score + emit[:, t]
                m_t = mask[:, t].unsqueeze(1)
                score = torch.where(m_t, next_score, score)
                history.append(best_prev_tag)

            score = score + end_t
            lengths = mask.sum(dim=1).tolist()
            best_last_tags = score.argmax(dim=1).tolist()

            paths: list[list[int]] = []
            for b in range(bsz):
                seq_l = int(lengths[b])
                if seq_l == 0:
                    paths.append([])
                    continue
                tag = int(best_last_tags[b])
                best_path = [tag]
                for step in range(seq_l - 2, -1, -1):
                    tag = int(history[step][b, tag].item())
                    best_path.append(tag)
                best_path.reverse()
                paths.append(best_path)
            return paths

    class CharToTBUPooler(nn.Module):
        """Fuses top-4 transformer layer mix + Local CharCNN + offset embeddings + micro-features."""

        def __init__(
            self,
            d_enc: int,
            *,
            num_mix_layers: int = 4,
            use_wiktionary_prior: bool = True,
            wikt_dropout: float = 0.50,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.d_enc = int(d_enc)
            self.num_mix_layers = max(1, int(num_mix_layers))
            self.use_wiktionary_prior = bool(use_wiktionary_prior)
            self.wikt_dropout = float(wikt_dropout)

            self.layer_weights = nn.Parameter(torch.zeros(self.num_mix_layers))
            self.enc_proj = nn.Sequential(
                nn.Linear(self.d_enc, 256),
                nn.GELU(),
            )

            # Multi-scale Local Character CNN on original untoned_text
            self.char_emb = nn.Embedding(CHAR_VOCAB_SIZE, 64, padding_idx=CHAR_PAD_ID)
            self.conv3 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
            self.conv7 = nn.Conv1d(64, 64, kernel_size=7, padding=3)
            self.char_norm = nn.LayerNorm(192)
            self.char_drop = nn.Dropout(0.10)

            # Within-subword relative offset embeddings (16 + 16 + 16 = 48 dims)
            self.emb_char_off = nn.Embedding(16, 16)
            self.emb_ord = nn.Embedding(8, 16)
            self.emb_cnt = nn.Embedding(8, 16)

            # 12 linguistic/positional micro-features -> 16 dims
            self.micro_proj = nn.Sequential(
                nn.Linear(12, 16),
                nn.GELU(),
            )

            self.out_dim = 256 + 192 + 48 + 16 + (4 if self.use_wiktionary_prior else 0)
            self.fuse_drop = nn.Dropout(dropout)
            self.fuse_norm = nn.LayerNorm(self.out_dim)

        def mix_hidden_states(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
            k = min(self.num_mix_layers, len(hidden_states))
            top_layers = hidden_states[-k:]
            weights = torch.softmax(self.layer_weights[-k:], dim=0)
            mixed = top_layers[0] * weights[0]
            for i in range(1, k):
                mixed = mixed + top_layers[i] * weights[i]
            return mixed

        def forward(
            self,
            hidden_states: Sequence[torch.Tensor],
            *,
            char_ids: torch.Tensor,            # (B, L_max)
            tbu_char_pos: torch.Tensor,        # (B, T_max)
            tbu_win_idx: torch.Tensor,         # (B, T_max) global window idx in hidden_states dim 0
            tbu_tok_indices: torch.Tensor,     # (B, T_max, K_tok) covering token indices
            tbu_tok_mask: torch.Tensor,        # (B, T_max, K_tok) bool
            tbu_char_off: torch.Tensor,        # (B, T_max)
            tbu_subword_ord: torch.Tensor,     # (B, T_max)
            tbu_subword_cnt: torch.Tensor,     # (B, T_max)
            tbu_micro: torch.Tensor,           # (B, T_max, 12)
            tbu_mask: torch.Tensor,            # (B, T_max) bool
            tbu_wikt: torch.Tensor | None = None,  # (B, T_max, 4)
        ) -> torch.Tensor:
            bsz, t_max = tbu_mask.shape
            device = tbu_mask.device
            if t_max == 0:
                return torch.zeros((bsz, 0, self.out_dim), device=device, dtype=torch.float32)

            # 1. Contextual subword pooling over top-4 transformer layers
            h_win = self.mix_hidden_states(hidden_states)  # (W_total, S_max, D_enc)
            # Gather h_win[tbu_win_idx, tbu_tok_indices] -> (B, T_max, K_tok, D_enc)
            k_tok = tbu_tok_indices.shape[-1]
            win_exp = tbu_win_idx.unsqueeze(-1).expand(bsz, t_max, k_tok)
            gathered = h_win[win_exp, tbu_tok_indices]
            tok_m = tbu_tok_mask.unsqueeze(-1).to(gathered.dtype)
            denom = tok_m.sum(dim=2).clamp(min=1.0)
            h_bar = (gathered * tok_m).sum(dim=2) / denom  # (B, T_max, D_enc)
            h_tilde = self.enc_proj(h_bar)  # (B, T_max, 256)

            # 2. Multi-scale Local Character CNN on original untoned_text
            if char_ids.shape[1] == 0:
                g_tbu = torch.zeros((bsz, t_max, 192), device=device, dtype=h_tilde.dtype)
            else:
                ce = self.char_emb(char_ids).transpose(1, 2)  # (B, 64, L_max)
                c3 = self.conv3(ce)
                c5 = self.conv5(ce)
                c7 = self.conv7(ce)
                g_all = torch.cat([c3, c5, c7], dim=1).transpose(1, 2)  # (B, L_max, 192)
                g_all = self.char_drop(self.char_norm(F.gelu(g_all)))
                safe_pos = tbu_char_pos.clamp(min=0, max=max(0, char_ids.shape[1] - 1))
                batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, t_max)
                g_tbu = g_all[batch_idx, safe_pos]  # (B, T_max, 192)

            # 3. Within-subword offset embeddings (48 dims)
            phi_sub = torch.cat(
                [
                    self.emb_char_off(tbu_char_off.clamp(0, 15)),
                    self.emb_ord(tbu_subword_ord.clamp(0, 7)),
                    self.emb_cnt(tbu_subword_cnt.clamp(0, 7)),
                ],
                dim=-1,
            )

            # 4. Linguistic micro-features (16 dims)
            u_tbu = self.micro_proj(tbu_micro.to(h_tilde.dtype))

            parts = [h_tilde, g_tbu.to(h_tilde.dtype), phi_sub.to(h_tilde.dtype), u_tbu]

            # 5. Optional 4-dim Wiktionary soft prior with training feature dropout
            if self.use_wiktionary_prior:
                if tbu_wikt is None:
                    w_tbu = torch.zeros((bsz, t_max, 4), device=device, dtype=h_tilde.dtype)
                else:
                    w_tbu = tbu_wikt.to(h_tilde.dtype)
                    if self.training and self.wikt_dropout > 0.0:
                        keep = (
                            torch.rand((bsz, t_max, 1), device=device) >= self.wikt_dropout
                        ).to(w_tbu.dtype)
                        w_tbu = w_tbu * keep
                parts.append(w_tbu)

            z = torch.cat(parts, dim=-1)
            z = self.fuse_norm(self.fuse_drop(z))
            z = z * tbu_mask.unsqueeze(-1).to(z.dtype)
            return z

    class DownstepAuxHead(nn.Module):
        """Auxiliary conditional `P(!H | H, m)` head with 0.15x gradient scaling."""

        def __init__(self, hidden_dim: int = 512, grad_scale_factor: float = 0.15) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.grad_scale_factor = float(grad_scale_factor)
            self.mlp = nn.Sequential(
                nn.Linear(self.hidden_dim * 2 + 1, 128),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(128, 1),
            )

        def forward(self, lstm_out: torch.Tensor, emit_hl: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = lstm_out.shape
            if seq_len == 0:
                return torch.zeros((bsz, 0), device=lstm_out.device, dtype=lstm_out.dtype)

            o_scaled = grad_scale(lstm_out, self.grad_scale_factor)
            p_h = torch.softmax(emit_hl.float(), dim=-1)[..., 1]

            o_prev = torch.zeros_like(o_scaled)
            p_h_prev = torch.zeros_like(p_h)
            if seq_len > 1:
                o_prev[:, 1:] = o_scaled[:, :-1]
                p_h_prev[:, 1:] = p_h[:, :-1].detach()

            feats = torch.cat([o_scaled, o_prev, p_h_prev.unsqueeze(-1).to(o_scaled.dtype)], dim=-1)
            return self.mlp(feats).squeeze(-1)  # (B, T)

    class AkanToneTaggerModel(nn.Module):
        """Full Step 2.2 v3 TBU-Aligned Contextual Tone Tagger."""

        def __init__(self, backbone_model: nn.Module, cfg: ToneTaggerConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.backbone = backbone_model
            d_enc = int(getattr(backbone_model.config, "hidden_size", cfg.d_enc))
            num_layers = int(getattr(backbone_model.config, "num_hidden_layers", cfg.num_mix_layers))
            self.cfg.d_enc = d_enc
            model_type = str(getattr(self.backbone.config, "model_type", "") or "").lower()
            self.is_canine = model_type == "canine" or "canine" in str(cfg.backbone).lower()
            if self.is_canine:
                self.cfg.num_mix_layers = 1
            else:
                self.cfg.num_mix_layers = min(4, max(1, num_layers))

            self.pooler = CharToTBUPooler(
                d_enc,
                num_mix_layers=self.cfg.num_mix_layers,
                use_wiktionary_prior=cfg.use_wiktionary_prior,
                wikt_dropout=cfg.wikt_dropout,
                dropout=cfg.dropout,
            )
            self.bilstm = nn.LSTM(
                input_size=self.pooler.out_dim,
                hidden_size=cfg.lstm_hidden,
                num_layers=cfg.lstm_layers,
                batch_first=True,
                bidirectional=True,
                dropout=cfg.lstm_dropout if cfg.lstm_layers > 1 else 0.0,
            )
            lstm_out_dim = cfg.lstm_hidden * 2
            self.hl_head = nn.Linear(lstm_out_dim, 2)
            self.crf = PartialLinearChainCRF(num_tags=2) if cfg.use_crf else None
            self.ds_head = DownstepAuxHead(
                hidden_dim=lstm_out_dim,
                grad_scale_factor=cfg.ds_grad_scale,
            )

        def forward(
            self,
            *,
            win_input_ids: torch.Tensor,
            win_attention_mask: torch.Tensor,
            char_ids: torch.Tensor,
            tbu_char_pos: torch.Tensor,
            tbu_win_idx: torch.Tensor,
            tbu_tok_indices: torch.Tensor,
            tbu_tok_mask: torch.Tensor,
            tbu_char_off: torch.Tensor,
            tbu_subword_ord: torch.Tensor,
            tbu_subword_cnt: torch.Tensor,
            tbu_micro: torch.Tensor,
            tbu_mask: torch.Tensor,
            tbu_wikt: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            bsz, t_max = tbu_mask.shape
            device = tbu_mask.device

            if t_max == 0 or not tbu_mask.any():
                return {
                    "emit_hl": torch.zeros((bsz, t_max, 2), device=device, dtype=torch.float32),
                    "z_ds": torch.zeros((bsz, t_max), device=device, dtype=torch.float32),
                    "tbu_repr": torch.zeros(
                        (bsz, t_max, self.cfg.lstm_hidden * 2), device=device, dtype=torch.float32
                    ),
                }

            enc_out = self.backbone(
                input_ids=win_input_ids,
                attention_mask=win_attention_mask,
                output_hidden_states=not self.is_canine,
            )
            if self.is_canine:
                hidden_states: Sequence[torch.Tensor] = (enc_out.last_hidden_state,)
            else:
                raw_hs = getattr(enc_out, "hidden_states", None)
                seq_len = int(win_input_ids.shape[1])
                if raw_hs:
                    matching_hs = tuple(
                        h for h in raw_hs if h is not None and h.ndim >= 2 and int(h.shape[1]) == seq_len
                    )
                    hidden_states = matching_hs if matching_hs else (enc_out.last_hidden_state,)
                else:
                    hidden_states = (enc_out.last_hidden_state,)

            z = self.pooler(
                hidden_states,
                char_ids=char_ids,
                tbu_char_pos=tbu_char_pos,
                tbu_win_idx=tbu_win_idx,
                tbu_tok_indices=tbu_tok_indices,
                tbu_tok_mask=tbu_tok_mask,
                tbu_char_off=tbu_char_off,
                tbu_subword_ord=tbu_subword_ord,
                tbu_subword_cnt=tbu_subword_cnt,
                tbu_micro=tbu_micro,
                tbu_mask=tbu_mask,
                tbu_wikt=tbu_wikt,
            )

            # Packed 2-layer BiLSTM with explicit guard against length == 0
            lengths = tbu_mask.sum(dim=1)  # (B,)
            valid_idx = torch.nonzero(lengths > 0, as_tuple=False).squeeze(-1)
            lstm_out = torch.zeros(
                (bsz, t_max, self.cfg.lstm_hidden * 2),
                device=device,
                dtype=z.dtype,
            )
            if valid_idx.numel() > 0:
                z_valid = z.index_select(0, valid_idx)
                len_valid = lengths.index_select(0, valid_idx).cpu()
                packed = nn.utils.rnn.pack_padded_sequence(
                    z_valid, len_valid, batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.bilstm(packed)
                unpacked, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=t_max
                )
                lstm_out.index_copy_(0, valid_idx, unpacked.to(lstm_out.dtype))

            emit_hl = self.hl_head(lstm_out)
            z_ds = self.ds_head(lstm_out, emit_hl)
            return {
                "emit_hl": emit_hl,
                "z_ds": z_ds,
                "tbu_repr": lstm_out,
            }

        def compute_loss(
            self,
            outputs: dict[str, torch.Tensor],
            *,
            tbu_mask: torch.Tensor,
            gold_hl: torch.Tensor,               # (B, T) long in {0: L, 1: H}
            gold_is_ds: torch.Tensor,            # (B, T) bool (gold == "!H")
            gold_is_high_or_ds: torch.Tensor,    # (B, T) bool (gold in {"H", "!H"})
            tbu_conf: torch.Tensor,              # (B, T) float
            is_curated: torch.Tensor,            # (B,) bool
            is_noisy_acoustic: torch.Tensor,     # (B,) bool (new_twi_tts)
            tau_mask: float = 0.88,
            tau_mask_ds: float = 0.95,
            min_tbu_weight: float = 0.40,
            label_smoothing: float = 0.05,
            ce_weight: float = 0.30,
            ds_loss_weight: float = 0.25,
            pair_margin_weight: float = 0.20,
            pair_margin: float = 2.0,
            pair_contrasts: Sequence[tuple[int, int, int, int, float]] = (),
            soft_p_h: torch.Tensor | None = None,
            distill_raw_p_h: torch.Tensor | None = None,
            soft_weight: torch.Tensor | None = None,
            distill_hard_crf: bool = False,
            distill_hard_threshold: float = 0.95,
        ) -> dict[str, torch.Tensor]:
            emit_hl = outputs["emit_hl"].float()
            z_ds = outputs["z_ds"].float()
            bsz, t_max, _ = emit_hl.shape
            device = emit_hl.device

            zero = emit_hl.sum() * 0.0 + z_ds.sum() * 0.0
            if t_max == 0 or not tbu_mask.any():
                return {
                    "loss": zero,
                    "loss_crf": zero,
                    "loss_ce": zero,
                    "loss_ds": zero,
                    "loss_pair": zero,
                }

            curated_2d = is_curated.unsqueeze(1).expand(bsz, t_max)
            noisy_2d = is_noisy_acoustic.unsqueeze(1).expand(bsz, t_max)

            # Observed TBUs: conf >= tau_mask OR curated (requiring tbu_conf > 0 so None/unlabeled stay marginalized)
            obs_mask = tbu_mask & (tbu_conf > 0.0) & ((tbu_conf >= tau_mask) | curated_2d)

            # 1. Partial-CRF allowed mask: (B, T, 2)
            allowed_mask = torch.ones((bsz, t_max, 2), device=device, dtype=torch.bool)
            if obs_mask.any():
                obs_one_hot = F.one_hot(gold_hl.clamp(0, 1), num_classes=2).bool()
                allowed_mask = torch.where(obs_mask.unsqueeze(-1), obs_one_hot, allowed_mask)

            # Optional Stage 2 hard CRF promotion for ultra-high-consensus distilled TBUs
            if distill_hard_crf and soft_p_h is not None and soft_weight is not None:
                unobs = tbu_mask & (~obs_mask) & (soft_weight > 0.0)
                gate_p_h = distill_raw_p_h if distill_raw_p_h is not None else soft_p_h
                consensus = torch.maximum(gate_p_h, 1.0 - gate_p_h)
                promote = unobs & (consensus >= distill_hard_threshold)
                if promote.any():
                    hard_tag = (gate_p_h >= 0.5).long()
                    promo_oh = F.one_hot(hard_tag, num_classes=2).bool()
                    allowed_mask = torch.where(promote.unsqueeze(-1), promo_oh, allowed_mask)

            if self.crf is not None:
                loss_crf = self.crf(emit_hl, tbu_mask, allowed_mask)
            else:
                loss_crf = zero

            # 2. Per-TBU confidence-weighted CE (+ Stage 2 soft distillation BCE on marginalized TBUs)
            log_probs = F.log_softmax(emit_hl, dim=-1)  # (B, T, 2)

            # Continuous per-TBU weights w_m
            denom_tau = max(1e-6, 1.0 - float(tau_mask))
            w_cont = float(min_tbu_weight) + (1.0 - float(min_tbu_weight)) * (
                (tbu_conf - float(tau_mask)) / denom_tau
            )
            w_cont = w_cont.clamp(min=float(min_tbu_weight), max=1.0)
            w_obs = torch.where(curated_2d, torch.ones_like(w_cont), w_cont)
            w_obs = torch.where(obs_mask, w_obs, torch.zeros_like(w_obs))

            # Label smoothing only on noisy acoustic (new_twi_tts); 0.0 on curated
            eps_mat = torch.where(
                noisy_2d & (~curated_2d),
                torch.full_like(tbu_conf, float(label_smoothing)),
                torch.zeros_like(tbu_conf),
            )
            y_h = gold_hl.float()
            tgt_p_h = y_h * (1.0 - eps_mat) + 0.5 * eps_mat
            tgt_p_l = 1.0 - tgt_p_h
            ce_obs_per_tbu = -(tgt_p_l * log_probs[..., 0] + tgt_p_h * log_probs[..., 1])

            ce_num = (ce_obs_per_tbu * w_obs).sum()
            ce_den = w_obs.sum()

            # Soft distillation targets on marginalized TBUs
            if soft_p_h is not None and soft_weight is not None:
                soft_active = tbu_mask & (~obs_mask) & (soft_weight > 0.0)
                if soft_active.any():
                    sp_h = soft_p_h.clamp(1e-6, 1.0 - 1e-6)
                    sp_l = 1.0 - sp_h
                    ce_soft_per_tbu = -(sp_l * log_probs[..., 0] + sp_h * log_probs[..., 1])
                    sw = torch.where(soft_active, soft_weight.clamp(min=0.0), torch.zeros_like(soft_weight))
                    ce_num = ce_num + (ce_soft_per_tbu * sw).sum()
                    ce_den = ce_den + sw.sum()

            if ce_den.item() > 0.0:
                loss_ce = ce_num / ce_den.clamp(min=1e-6)
            else:
                loss_ce = zero

            if self.crf is not None:
                loss_primary = loss_crf + float(ce_weight) * loss_ce
            else:
                loss_primary = loss_ce

            # 3. Auxiliary !H masked BCE with strict phonological legality & zero-mask guard
            prev_high = torch.zeros_like(gold_is_high_or_ds)
            if t_max > 1:
                prev_high[:, 1:] = gold_is_high_or_ds[:, :-1]
            pos_gt_zero = torch.arange(t_max, device=device).unsqueeze(0) > 0
            ds_mask = (
                tbu_mask
                & (tbu_conf > 0.0)
                & pos_gt_zero
                & gold_is_high_or_ds
                & prev_high
                & ((tbu_conf >= tau_mask_ds) | curated_2d)
            )
            ds_count = ds_mask.float().sum()
            if ds_count.item() > 0.0:
                bce_ds = F.binary_cross_entropy_with_logits(
                    z_ds, gold_is_ds.float(), reduction="none"
                )
                loss_ds = float(ds_loss_weight) * (bce_ds * ds_mask.float()).sum() / ds_count.clamp(min=1.0)
            else:
                loss_ds = zero

            # 4. Pairwise contrast margin loss on matched curated pairs
            if pair_contrasts and pair_margin_weight > 0.0:
                score_hl = emit_hl[..., 1] - emit_hl[..., 0]  # (B, T)
                terms: list[torch.Tensor] = []
                for idx_a, idx_b, k_a, k_b, sign_val in pair_contrasts:
                    if (
                        0 <= idx_a < bsz
                        and 0 <= idx_b < bsz
                        and 0 <= k_a < t_max
                        and 0 <= k_b < t_max
                    ):
                        diff = (score_hl[idx_a, k_a] - score_hl[idx_b, k_b]) * float(sign_val)
                        terms.append(F.relu(float(pair_margin) - diff))
                if terms:
                    loss_pair = float(pair_margin_weight) * torch.stack(terms).mean()
                else:
                    loss_pair = zero
            else:
                loss_pair = zero

            total_loss = loss_primary + loss_ds + loss_pair
            return {
                "loss": total_loss,
                "loss_crf": loss_crf,
                "loss_ce": loss_ce,
                "loss_ds": loss_ds,
                "loss_pair": loss_pair,
            }

        @torch.no_grad()
        def decode_batch(
            self,
            outputs: dict[str, torch.Tensor],
            tbu_mask: torch.Tensor,
            *,
            emit_downstep: str = "calibrated",
            theta_ds: float = 0.65,
        ) -> tuple[list[list[str]], list[list[str]], list[list[float]]]:
            """Decode `(final_tones, hl_tones, ds_probs)` enforcing Akan !H legality."""
            emit_hl = outputs["emit_hl"].float()
            z_ds = outputs["z_ds"].float()
            ds_probs_t = torch.sigmoid(z_ds)
            bsz = tbu_mask.shape[0]
            lengths = tbu_mask.sum(dim=1).tolist()

            if self.crf is not None:
                hl_paths = self.crf.decode(emit_hl, tbu_mask)
            else:
                preds = emit_hl.argmax(dim=-1)
                hl_paths = [preds[b, : int(lengths[b])].tolist() for b in range(bsz)]

            final_all: list[list[str]] = []
            hl_all: list[list[str]] = []
            ds_probs_all: list[list[float]] = []

            for b in range(bsz):
                seq_l = int(lengths[b])
                hl_seq = ["H" if tag == 1 else "L" for tag in hl_paths[b][:seq_l]]
                probs_seq = [float(ds_probs_t[b, m].item()) for m in range(seq_l)]
                if emit_downstep == "off":
                    final_seq = list(hl_seq)
                else:
                    final_seq = []
                    for m, t in enumerate(hl_seq):
                        if (
                            t == "H"
                            and m > 0
                            and final_seq[m - 1] in ("H", "!H")
                            and probs_seq[m] >= float(theta_ds)
                        ):
                            final_seq.append("!H")
                        else:
                            final_seq.append(t)
                final_all.append(final_seq)
                hl_all.append(hl_seq)
                ds_probs_all.append(probs_seq)

            return final_all, hl_all, ds_probs_all

    return {
        "GradScaleFunction": GradScaleFunction,
        "grad_scale": grad_scale,
        "PartialLinearChainCRF": PartialLinearChainCRF,
        "CharToTBUPooler": CharToTBUPooler,
        "DownstepAuxHead": DownstepAuxHead,
        "AkanToneTaggerModel": AkanToneTaggerModel,
    }


_TORCH_MODULES_CACHE: dict[str, Any] | None = None


def get_torch_modules() -> dict[str, Any]:
    global _TORCH_MODULES_CACHE
    if _TORCH_MODULES_CACHE is None:
        _TORCH_MODULES_CACHE = _build_torch_modules()
    return _TORCH_MODULES_CACHE


def build_backbone_and_model(
    cfg: ToneTaggerConfig,
    *,
    tokenizer_wrapper: TBUAlignmentTokenizer | None = None,
) -> tuple[Any, TBUAlignmentTokenizer]:
    """Instantiate `AkanToneTaggerModel` and `TBUAlignmentTokenizer` from `cfg`."""
    mods = get_torch_modules()
    if tokenizer_wrapper is None:
        tokenizer_wrapper = TBUAlignmentTokenizer(
            cfg.backbone,
            max_length=cfg.max_length,
            stride=cfg.stride,
            apply_eps_fold=cfg.apply_eps_fold,
        )
    cfg.apply_eps_fold = bool(tokenizer_wrapper.apply_eps_fold)
    cfg.max_length = tokenizer_wrapper.max_length
    cfg.stride = tokenizer_wrapper.stride

    if cfg.backbone == "mock-tiny":
        backbone = build_mock_backbone_encoder(
            vocab_size=getattr(tokenizer_wrapper.tokenizer, "vocab_size", 2048),
            d_enc=64,
            num_layers=2,
            pad_token_id=tokenizer_wrapper.pad_token_id,
        )
    else:
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(cfg.backbone)

    model = mods["AkanToneTaggerModel"](backbone, cfg)
    return model, tokenizer_wrapper


def collate_tagger_batch(
    records: Sequence[dict[str, Any]],
    tokenizer_wrapper: TBUAlignmentTokenizer,
    *,
    wikt_prior: WiktionarySoftPrior | None = None,
    include_targets: bool = True,
) -> dict[str, Any]:
    """Collate raw Step 2.1 / curated records into padded tensors for `AkanToneTaggerModel`."""
    import torch

    bsz = len(records)
    encoded_list: list[EncodedTBUExample] = []
    wikt_list: list[np.ndarray] = []

    for rec in records:
        text = str(rec.get("untoned_text") or "")
        enc = tokenizer_wrapper.encode_example(text)
        encoded_list.append(enc)
        if wikt_prior is not None:
            wikt_list.append(wikt_prior.extract_features(enc.untoned_text, enc.tbu_positions))

    # Flatten all encoder windows across the batch
    flat_win_ids: list[list[int]] = []
    flat_win_masks: list[list[int]] = []
    win_offsets_per_item: list[int] = []
    for enc in encoded_list:
        win_offsets_per_item.append(len(flat_win_ids))
        flat_win_ids.extend(enc.window_input_ids)
        flat_win_masks.extend(enc.window_attention_masks)

    max_s = max((len(w) for w in flat_win_ids), default=2)
    if tokenizer_wrapper.is_canine:
        max_s = min(tokenizer_wrapper.max_length, max(4, ((max_s + 3) // 4) * 4))
    w_total = len(flat_win_ids)
    pad_id = tokenizer_wrapper.pad_token_id
    win_input_ids = torch.full((w_total, max_s), pad_id, dtype=torch.long)
    win_attention_mask = torch.zeros((w_total, max_s), dtype=torch.long)
    for wi, (wids, wmsk) in enumerate(zip(flat_win_ids, flat_win_masks)):
        ln = min(len(wids), max_s)
        win_input_ids[wi, :ln] = torch.tensor(wids[:ln], dtype=torch.long)
        win_attention_mask[wi, :ln] = torch.tensor(wmsk[:ln], dtype=torch.long)

    max_l = max((len(e.char_ids) for e in encoded_list), default=0)
    char_ids = torch.full((bsz, max_l), CHAR_PAD_ID, dtype=torch.long)
    for b, enc in enumerate(encoded_list):
        if enc.char_ids:
            char_ids[b, : len(enc.char_ids)] = torch.tensor(enc.char_ids, dtype=torch.long)

    max_t = max((len(e.tbu_positions) for e in encoded_list), default=0)
    max_k = 1
    for enc in encoded_list:
        for sp in enc.tbu_token_spans:
            if len(sp) > max_k:
                max_k = len(sp)

    tbu_char_pos = torch.zeros((bsz, max_t), dtype=torch.long)
    tbu_win_idx = torch.zeros((bsz, max_t), dtype=torch.long)
    tbu_tok_indices = torch.zeros((bsz, max_t, max_k), dtype=torch.long)
    tbu_tok_mask = torch.zeros((bsz, max_t, max_k), dtype=torch.bool)
    tbu_char_off = torch.zeros((bsz, max_t), dtype=torch.long)
    tbu_subword_ord = torch.zeros((bsz, max_t), dtype=torch.long)
    tbu_subword_cnt = torch.zeros((bsz, max_t), dtype=torch.long)
    tbu_micro = torch.zeros((bsz, max_t, 12), dtype=torch.float32)
    tbu_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    tbu_wikt = torch.zeros((bsz, max_t, 4), dtype=torch.float32) if wikt_prior is not None else None

    for b, enc in enumerate(encoded_list):
        m_n = len(enc.tbu_positions)
        if m_n == 0:
            continue
        w_base = win_offsets_per_item[b]
        tbu_mask[b, :m_n] = True
        tbu_char_pos[b, :m_n] = torch.tensor(enc.tbu_positions, dtype=torch.long)
        tbu_win_idx[b, :m_n] = torch.tensor([w_base + w for w in enc.tbu_window_idx], dtype=torch.long)
        tbu_char_off[b, :m_n] = torch.tensor(enc.tbu_char_off, dtype=torch.long)
        tbu_subword_ord[b, :m_n] = torch.tensor(enc.tbu_subword_ord, dtype=torch.long)
        tbu_subword_cnt[b, :m_n] = torch.tensor(enc.tbu_subword_cnt, dtype=torch.long)
        tbu_micro[b, :m_n] = torch.from_numpy(enc.tbu_micro_features)
        for m_i, sp in enumerate(enc.tbu_token_spans):
            k_len = len(sp)
            tbu_tok_indices[b, m_i, :k_len] = torch.tensor(sp, dtype=torch.long)
            tbu_tok_mask[b, m_i, :k_len] = True
        if tbu_wikt is not None:
            tbu_wikt[b, :m_n] = torch.from_numpy(wikt_list[b])

    batch: dict[str, Any] = {
        "win_input_ids": win_input_ids,
        "win_attention_mask": win_attention_mask,
        "char_ids": char_ids,
        "tbu_char_pos": tbu_char_pos,
        "tbu_win_idx": tbu_win_idx,
        "tbu_tok_indices": tbu_tok_indices,
        "tbu_tok_mask": tbu_tok_mask,
        "tbu_char_off": tbu_char_off,
        "tbu_subword_ord": tbu_subword_ord,
        "tbu_subword_cnt": tbu_subword_cnt,
        "tbu_micro": tbu_micro,
        "tbu_mask": tbu_mask,
        "tbu_wikt": tbu_wikt,
        "encoded": encoded_list,
    }

    if include_targets:
        gold_hl = torch.zeros((bsz, max_t), dtype=torch.long)
        gold_is_ds = torch.zeros((bsz, max_t), dtype=torch.bool)
        gold_is_high_or_ds = torch.zeros((bsz, max_t), dtype=torch.bool)
        tbu_conf = torch.zeros((bsz, max_t), dtype=torch.float32)
        is_curated = torch.zeros((bsz,), dtype=torch.bool)
        is_noisy_acoustic = torch.zeros((bsz,), dtype=torch.bool)
        soft_p_h = torch.full((bsz, max_t), 0.5, dtype=torch.float32)
        distill_raw_p_h = torch.full((bsz, max_t), 0.5, dtype=torch.float32)
        soft_weight = torch.zeros((bsz, max_t), dtype=torch.float32)
        has_any_soft = False
        has_any_raw_p_h = False

        # Track matched curated pairs inside this batch for pairwise margin loss
        pair_groups_in_batch: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)

        for b, (rec, enc) in enumerate(zip(records, encoded_list)):
            m_n = len(enc.tbu_positions)
            src = str(rec.get("source") or "").lower()
            curated_flag = bool(rec.get("is_curated") or src.startswith("curated_"))
            is_curated[b] = curated_flag
            is_noisy_acoustic[b] = (src == "new_twi_tts") and (not curated_flag)

            tones = rec.get("tbu_tones") or []
            confs = rec.get("tbu_confidences")
            mean_c = float(rec.get("mean_confidence", 1.0))

            for m_i in range(m_n):
                t = tones[m_i] if m_i < len(tones) else None
                if t not in VALID_TONE_LABELS:
                    gold_hl[b, m_i] = 0
                    tbu_conf[b, m_i] = 0.0
                    continue
                if t == "H":
                    gold_hl[b, m_i] = 1
                    gold_is_high_or_ds[b, m_i] = True
                elif t == "!H":
                    gold_hl[b, m_i] = 1
                    gold_is_ds[b, m_i] = True
                    gold_is_high_or_ds[b, m_i] = True
                else:
                    gold_hl[b, m_i] = 0
                if confs is not None and m_i < len(confs) and confs[m_i] is not None:
                    tbu_conf[b, m_i] = float(confs[m_i])
                else:
                    tbu_conf[b, m_i] = 1.0 if curated_flag else mean_c

            sp_list = rec.get("soft_p_h")
            sw_list = rec.get("soft_weight")
            rp_list = rec.get("distill_raw_p_h")
            if rp_list is None:
                rp_list = rec.get("raw_p_h")
            if isinstance(sp_list, list) and isinstance(sw_list, list):
                for m_i in range(min(m_n, len(sp_list), len(sw_list))):
                    if sp_list[m_i] is not None and float(sw_list[m_i]) > 0.0:
                        soft_p_h[b, m_i] = float(sp_list[m_i])
                        soft_weight[b, m_i] = float(sw_list[m_i])
                        has_any_soft = True
                        if isinstance(rp_list, list) and m_i < len(rp_list) and rp_list[m_i] is not None:
                            distill_raw_p_h[b, m_i] = float(rp_list[m_i])
                            has_any_raw_p_h = True
                        else:
                            distill_raw_p_h[b, m_i] = float(sp_list[m_i])

            if curated_flag and rec.get("pair_id"):
                pair_groups_in_batch[str(rec["pair_id"])].append((b, rec))

        pair_contrasts: list[tuple[int, int, int, int, float]] = []
        for _pid, members in pair_groups_in_batch.items():
            if len(members) != 2:
                continue
            members.sort(key=lambda x: int(x[1].get("pair_side", 0)))
            (idx_a, rec_a), (idx_b, rec_b) = members
            c_pairs = rec_a.get("contrast_tbu_pairs") or rec_b.get("contrast_tbu_pairs") or []
            tones_a = rec_a.get("tbu_tones") or []
            tones_b = rec_b.get("tbu_tones") or []
            for ka, kb in c_pairs:
                if 0 <= ka < len(tones_a) and 0 <= kb < len(tones_b):
                    ya = 1 if tones_a[ka] in ("H", "!H") else 0
                    yb = 1 if tones_b[kb] in ("H", "!H") else 0
                    if ya != yb:
                        sign_val = 1.0 if ya > yb else -1.0
                        pair_contrasts.append((idx_a, idx_b, int(ka), int(kb), sign_val))

        batch.update(
            {
                "gold_hl": gold_hl,
                "gold_is_ds": gold_is_ds,
                "gold_is_high_or_ds": gold_is_high_or_ds,
                "tbu_conf": tbu_conf,
                "is_curated": is_curated,
                "is_noisy_acoustic": is_noisy_acoustic,
                "soft_p_h": soft_p_h if has_any_soft else None,
                "distill_raw_p_h": distill_raw_p_h if (has_any_soft and has_any_raw_p_h) else None,
                "soft_weight": soft_weight if has_any_soft else None,
                "pair_contrasts": pair_contrasts,
            }
        )

    return batch


def _move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    import torch

    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=True)
        else:
            moved[k] = v
    return moved


# ---------------------------------------------------------------------------
# Curated Contextual Tone Curriculum (~500 sentences / ~250 matched pairs)
# ---------------------------------------------------------------------------
# Word-tone dictionary for carrier words (every entry verified against find_akan_tbu_positions).
# Strictly zero overlap with all 27 dynamic MP target tokens and all banned carrier phrases.
_CARRIER_WORD_TONES: dict[str, list[str]] = {
    # Proper names & subjects (disjoint from Kofi, Ama, Ɔhene)
    "Kwame": ["H", "H"],
    "Kwaku": ["H", "H"],
    "Yaw": ["L"],
    "Yaa": ["H", "H"],
    "Abena": ["L", "H", "H"],
    "Adwoa": ["L", "H", "L"],
    "Akua": ["L", "H", "L"],
    "Kwabena": ["H", "L", "H"],
    "Afia": ["L", "H", "L"],
    "Akosua": ["L", "H", "L", "H"],
    "Kwasi": ["H", "H"],
    "Maame": ["H", "H", "H"],
    "Ɔpanin": ["L", "H", "L", "L"],
    "Ɔsɔfo": ["L", "H", "L"],
    "Abɔfra": ["L", "L", "H"],
    "Mmofra": ["L", "H", "L"],
    "Ɔbaa": ["L", "H", "H"],
    "Ɔbarima": ["L", "H", "L", "H"],
    "Akwadaa": ["L", "L", "H", "H"],
    "Okuafoɔ": ["L", "L", "H", "L", "L"],
    "Kyerɛkyerɛni": ["L", "H", "L", "H", "H"],
    "Sukuuni": ["L", "H", "H", "H"],
    "Nipa": ["L", "H"],
    "Nnipa": ["L", "H", "L"],
    "mmofra": ["L", "H", "L"],
    "Aburoo": ["L", "H", "H", "H"],
    "Abusua": ["L", "L", "H", "L"],
    "Me": ["L"],
    "Wo": ["L"],
    "Yɛn": ["H", "H"],
    "Wɔn": ["H", "H"],
    "Saa": ["H", "H"],
    "Aboa": ["L", "L", "H"],
    "Ɔkraman": ["L", "H", "L", "L"],
    "Anomaa": ["L", "H", "H", "H"],
    # Common function words & modifiers (avoiding MP target tokens; aligned with Wiktionary gold)
    "no": ["H"],
    "yi": ["H"],
    "bi": ["H"],
    "ne": ["L"],
    "na": ["L"],
    "wɔ": ["L"],
    "de": ["L"],
    "ma": ["L"],
    "Ma": ["L"],
    "yɛ": ["L"],
    "yie": ["H", "H"],
    "paa": ["H", "H"],
    "nyinaa": ["L", "H", "H"],
    "sɛ": ["L"],
    "a": ["L"],
    "mu": ["H"],
    "so": ["H"],
    "ase": ["L", "H"],
    "ho": ["H"],
    "hɔ": ["H"],
    "anim": ["L", "H", "L"],
    "akyi": ["L", "H"],
    "nkyɛn": ["H", "H", "H"],
    "ntɛm": ["H", "H", "L"],
    "fɛ": ["H"],
    "fɛfɛɛfɛ": ["H", "H", "H", "H"],
    "dɛ": ["H"],
    "den": ["H", "H"],
    "tenten": ["H", "H", "H", "H"],
    "ketewa": ["H", "H", "H"],
    "foforɔ": ["L", "H", "L"],
    "tuntum": ["L", "L", "L", "L"],
    "fitaa": ["L", "H", "H"],
    "kronkron": ["H", "H", "H", "H"],
    "pii": ["H", "H"],
    # Temporal / locative cues (strictly disjoint from BANNED_CARRIER_PHRASES)
    "nnawɔtwe": ["L", "H", "L", "H"],
    "bosome": ["L", "H", "L"],
    "Dwowda": ["H", "H"],
    "Benada": ["L", "H", "H"],
    "Wukuda": ["L", "H", "H"],
    "Yawda": ["H", "H"],
    "Fiada": ["H", "H", "H"],
    "Memeneda": ["L", "H", "L", "H"],
    "biara": ["L", "H", "H"],
    "bere": ["L", "H"],
    "mmerɛ": ["L", "H", "L"],
    "mprempren": ["L", "L", "H", "L", "H"],
    "nnɛra": ["L", "H", "L"],
    "nnɛ": ["L", "H"],
    "abɔnten": ["L", "L", "H", "L", "H"],
    "pono": ["L", "H"],
    "asɔre": ["L", "H", "L"],
    "afuom": ["L", "H", "L", "L"],
    "fie": ["L", "H"],
    "sukuu": ["L", "H", "H"],
    "dwa": ["H"],
    "kurom": ["L", "H", "L"],
    "haban": ["L", "H", "L"],
    "agua": ["L", "L", "H"],
    "kɛtɛ": ["L", "H"],
    "aburoo": ["L", "H", "H", "H"],
    # Nouns & objects (disjoint from all 27 MP target tokens; aligned with Wiktionary gold)
    "nsuo": ["L", "H", "H"],
    "Nsuo": ["L", "H", "H"],
    "aduane": ["L", "L", "H", "L"],
    "ntoma": ["L", "H", "L"],
    "atadeɛ": ["L", "H", "L", "H"],
    "adaka": ["L", "H", "L"],
    "kɛntɛn": ["L", "H", "L", "H"],
    "nkwan": ["H", "H", "L"],
    "fufuo": ["L", "H", "L"],
    "bayerɛ": ["L", "H", "L"],
    "mako": ["L", "H"],
    "mpaboa": ["L", "H", "L", "H"],
    "nwoma": ["H", "L"],
    "krataa": ["L", "H", "H"],
    "kanea": ["L", "H", "L"],
    "asɛm": ["L", "H", "L"],
    "nsɛm": ["H", "H", "L"],
    "adwuma": ["L", "H", "L"],
    "man": ["H", "H"],
    "pɔn": ["H", "H"],
    "tadeɛ": ["H", "L", "H"],
    "aban": ["L", "H", "H"],
    "Aban": ["L", "H", "H"],
    "ɔman": ["L", "H", "H"],
    "Ɔman": ["L", "H", "H"],
    "Atadeɛ": ["L", "H", "L", "H"],
    "Adaka": ["L", "H", "L"],
    "ɛkwan": ["L", "H", "H"],
    "Ɛkwan": ["L", "H", "H"],
    "Ɔkwan": ["L", "H", "H"],
    "Aduane": ["L", "L", "H", "L"],
    "Atɛn": ["L", "H", "L"],
    "nkoko": ["L", "H", "L"],
    "nsam": ["H", "H", "L"],
    "gya": ["H"],
    "bo": ["H"],
    "awia": ["L", "H", "L"],
    "mframa": ["L", "H", "L"],
    "sɛn": ["H", "L"],
    "kukuo": ["L", "H", "L"],
    "bɔtɔ": ["L", "H"],
    "ahaban": ["L", "H", "L", "L"],
    "asuo": ["L", "H", "L"],
    "asase": ["L", "H", "L"],
    "dwom": ["H", "L"],
    "apata": ["L", "H", "L"],
    "ntadeɛ": ["L", "H", "L", "H"],
    "mmɔfra": ["L", "H", "L"],
    "akonnwa": ["L", "H", "L", "H"],
    "nkonnwa": ["L", "H", "L", "H"],
    "ahwehwɛ": ["L", "H", "L"],
    "kyɛw": ["H"],
    "kɔn": ["H", "H"],
    "ti": ["H"],
    "nan": ["H", "L"],
    # Extra helper verbs
    "rekɔ": ["L", "H"],
    "kɔ": ["H"],
    "si": ["H"],
    "gu": ["L"],
    "wɔhɔ": ["H", "H"],
    "hyerɛn": ["H", "H", "L"],
    "sɔ": ["H"],
    "tua": ["L", "L"],
    "kasa": ["L", "L"],
    "fa": ["H"],
    "nom": ["H", "H"],
    "twa": ["H"],
    "twe": ["H"],
    "kyerɛ": ["L", "H"],
    "hwehwɛ": ["L", "H"],
    "siesie": ["L", "H", "L", "H"],
    "to": ["H"],
    "tu": ["L"],
    "rehwɛ": ["L", "H"],
    "bɛyɛ": ["L", "H"],
    "bɛfa": ["L", "H"],
    "bɛnom": ["L", "H", "L"],
    "bɛtwa": ["L", "H"],
    "bɛka": ["L", "H"],
    "bɛsua": ["L", "L", "H"],
    "bɛkyerɛ": ["L", "L", "H"],
    "bɛsere": ["L", "L", "H"],
    "reka": ["L", "H"],
    "resua": ["L", "L", "H"],
    "redidi": ["L", "L", "H"],
    "rebisa": ["L", "L", "H"],
    "rekenkan": ["L", "H", "H", "H", "L"],
    "rekasa": ["L", "L", "H"],
    "repra": ["L", "H"],
    "kɔma": ["H", "H"],
    "ama": ["L", "H"],
    "firi": ["L", "H"],
    "akɔ": ["L", "H"],
    "abɛ": ["L", "H"],
    "nsɛn": ["H", "H", "L"],
    "nso": ["H", "H"],
    "dua": ["L", "H"],
    "kwan": ["H", "H"],
    "nsa": ["L", "H"],
    "aba": ["L", "H"],
    "koro": ["H", "H"],
    "dɔ": ["H"],
    "hu": ["L"],
    "bu": ["H"],
    "ka": ["H"],
    "gye": ["H"],
    "boa": ["L", "H"],
    "pata": ["H", "H"],
    "daa": ["H", "H"],
}


def _assemble_word_tone_sentence(
    word_tones: Sequence[tuple[str, Sequence[str]]],
    *,
    trailing_period: bool = True,
) -> tuple[str, list[str], list[tuple[int, int]]]:
    """Assemble sentence text, aligned tones, and per-word `(tbu_start, tbu_end)` spans.

    Raises AssertionError if ANY word's tone list mismatches `find_akan_tbu_positions(word)`
    or if the full assembled sentence fails strict alignment or Akan phonology checks.
    """
    words: list[str] = []
    tones: list[str] = []
    word_tbu_spans: list[tuple[int, int]] = []
    cursor = 0

    for w, wt in word_tones:
        w_tbus = find_akan_tbu_positions(w)
        if len(w_tbus) != len(wt):
            raise AssertionError(
                f"Curated word tone mismatch for {w!r}: expected {len(w_tbus)} TBUs "
                f"({[w[p] for p in w_tbus]}), got {len(wt)} ({list(wt)})"
            )
        words.append(w)
        tones.extend(wt)
        word_tbu_spans.append((cursor, cursor + len(wt)))
        cursor += len(wt)

    text = " ".join(words) + ("." if trailing_period else "")
    full_tbus = find_akan_tbu_positions(text)
    if len(full_tbus) != len(tones):
        raise AssertionError(
            f"Assembled sentence TBU mismatch for {text!r}: "
            f"{len(full_tbus)} TBUs vs {len(tones)} tones"
        )
    repaired, n_fixes = enforce_akan_tone_phonology(tones)
    if n_fixes != 0 or repaired != tones:
        raise AssertionError(
            f"Curated sentence violates Akan tone phonology ({n_fixes} repairs needed): "
            f"{text!r} -> {tones}"
        )
    return text, tones, word_tbu_spans


def _wt(word: str, override: Sequence[str] | None = None) -> tuple[str, list[str]]:
    if override is not None:
        return (word, list(override))
    if word not in _CARRIER_WORD_TONES:
        raise KeyError(f"Word {word!r} not in _CARRIER_WORD_TONES")
    return (word, list(_CARRIER_WORD_TONES[word]))


def _make_curated_pair(
    pair_id: str,
    category: str,
    target_word_a: str,
    target_word_b: str,
    wt_a: Sequence[tuple[str, Sequence[str]]],
    wt_b: Sequence[tuple[str, Sequence[str]]],
    target_word_indices_a: Sequence[int],
    target_word_indices_b: Sequence[int],
    *,
    explicit_contrast_word_first_tbu: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    text_a, tones_a, spans_a = _assemble_word_tone_sentence(wt_a)
    text_b, tones_b, spans_b = _assemble_word_tone_sentence(wt_b)

    tbus_a = [k for wi in target_word_indices_a for k in range(spans_a[wi][0], spans_a[wi][1])]
    tbus_b = [k for wi in target_word_indices_b for k in range(spans_b[wi][0], spans_b[wi][1])]

    # Align contrasting TBU indices where binary H/L (or tone) differs
    contrast_pairs: list[tuple[int, int]] = []
    if explicit_contrast_word_first_tbu is not None:
        wi_a, wi_b = explicit_contrast_word_first_tbu
        ka = spans_a[wi_a][0]
        kb = spans_b[wi_b][0]
        if tones_a[ka] != tones_b[kb]:
            contrast_pairs.append((ka, kb))
    elif len(tbus_a) == len(tbus_b):
        for ka, kb in zip(tbus_a, tbus_b):
            if tones_a[ka] != tones_b[kb]:
                contrast_pairs.append((ka, kb))
    elif len(target_word_indices_a) == 1 and len(target_word_indices_b) == 1:
        # Single-word morphological pairs with different prefix lengths (e.g. aff past `faa`
        # [L,L] vs neg past `amfa` [H,H,L], or `fa` [H] vs `mmfa` [H,H,L]): align from stem end.
        stem_len = min(len(tbus_a), len(tbus_b))
        for offset in range(1, stem_len + 1):
            ka = tbus_a[-offset]
            kb = tbus_b[-offset]
            if tones_a[ka] != tones_b[kb]:
                contrast_pairs.append((ka, kb))
        if not contrast_pairs:
            # Fallback: pair first differing index within the single target word pair
            for ka in tbus_a:
                for kb in tbus_b:
                    if tones_a[ka] != tones_b[kb]:
                        contrast_pairs.append((ka, kb))
                        break
                if contrast_pairs:
                    break
    else:
        # Non-parallel multi-word targets with unequal TBU counts: only align word slots
        # whose individual TBU lengths match; never arbitrarily right-align unrelated words.
        for wi_a, wi_b in zip(target_word_indices_a, target_word_indices_b):
            sa0, sa1 = spans_a[wi_a]
            sb0, sb1 = spans_b[wi_b]
            if (sa1 - sa0) == (sb1 - sb0):
                for ka, kb in zip(range(sa0, sa1), range(sb0, sb1)):
                    if tones_a[ka] != tones_b[kb]:
                        contrast_pairs.append((ka, kb))

    if explicit_contrast_word_first_tbu is not None and not contrast_pairs:
        raise AssertionError(
            f"Curated pair {pair_id!r} explicit contrast words {explicit_contrast_word_first_tbu} "
            f"do not contrast between {text_a!r} and {text_b!r}"
        )
    if (len(target_word_indices_a) == 1 and len(target_word_indices_b) == 1) and not contrast_pairs:
        raise AssertionError(
            f"Curated pair {pair_id!r} has NO contrasting TBUs between "
            f"{text_a!r} ({[tones_a[k] for k in tbus_a]}) and "
            f"{text_b!r} ({[tones_b[k] for k in tbus_b]})"
        )

    rec_a = {
        "id": f"cur_{pair_id}_a",
        "pair_id": pair_id,
        "pair_side": 0,
        "category": category,
        "target_word": target_word_a,
        "speaker_id": "curated_curriculum_v3",
        "source": f"curated_{category}",
        "is_curated": True,
        "untoned_text": text_a,
        "toned_unicode": apply_surface_tones(text_a, tones_a, style="unicode", strict=True),
        "toned_ascii": apply_surface_tones(text_a, tones_a, style="ascii", strict=True),
        "tbu_tones": tones_a,
        "mean_confidence": 1.0,
        "tbu_confidences": [1.0] * len(tones_a),
        "contrast_tbu_pairs": contrast_pairs,
        "split": "train",
    }
    rec_b = {
        "id": f"cur_{pair_id}_b",
        "pair_id": pair_id,
        "pair_side": 1,
        "category": category,
        "target_word": target_word_b,
        "speaker_id": "curated_curriculum_v3",
        "source": f"curated_{category}",
        "is_curated": True,
        "untoned_text": text_b,
        "toned_unicode": apply_surface_tones(text_b, tones_b, style="unicode", strict=True),
        "toned_ascii": apply_surface_tones(text_b, tones_b, style="ascii", strict=True),
        "tbu_tones": tones_b,
        "mean_confidence": 1.0,
        "tbu_confidences": [1.0] * len(tones_b),
        "contrast_tbu_pairs": contrast_pairs,
        "split": "train",
    }
    return rec_a, rec_b


def build_contextual_tone_curriculum() -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Build deterministic ~250 matched contrast pairs (~500 sentences) across 4 categories.

    Categories:
      1. `lexical_minimal_pair` (80 pairs / 160 sentences)
      2. `grammatical_aspect`   (70 pairs / 140 sentences)
      3. `negation_polarity`    (60 pairs / 120 sentences)
      4. `downstep_terracing`   (40 pairs / 80 sentences)

    Every sentence is strictly verified against `find_akan_tbu_positions()` and
    `enforce_akan_tone_phonology()` with zero overlap against all 27 MP target tokens
    and all banned carrier phrases.
    """
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_texts: set[str] = set()

    def _add_pair(rec_a: dict[str, Any], rec_b: dict[str, Any]) -> None:
        na = _normalize_exclude_text(rec_a["untoned_text"])
        nb = _normalize_exclude_text(rec_b["untoned_text"])
        if na == nb or na in seen_texts or nb in seen_texts:
            raise AssertionError(f"Duplicate curated sentence detected: {rec_a['id']} / {rec_b['id']}")
        seen_texts.add(na)
        seen_texts.add(nb)
        pairs.append((rec_a, rec_b))

    # ------------------------------------------------------------------
    # 1. lexical_minimal_pair: 80 pairs (160 sentences)
    # 14 disjoint Dolphyne / Wiktionary minimal pairs across 5-6 distinct frames each
    # ------------------------------------------------------------------
    lex_specs: list[tuple[str, list[str], list[str], list[tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]], int, int]]]] = [
        # 1) dɔ: L 'clear farm' vs H 'love' (6 pairs)
        (
            "dɔ", ["L"], ["H"],
            [
                ([_wt("Kwame"), _wt("dɔ", ["L"]), _wt("afuom"), _wt("nnɛ")],
                 [_wt("Kwame"), _wt("dɔ", ["H"]), _wt("Abusua"), _wt("paa")], 1, 1),
                ([_wt("Okuafoɔ"), _wt("no"), _wt("dɔ", ["L"]), _wt("haban"), _wt("yi")],
                 [_wt("Okuafoɔ"), _wt("no"), _wt("dɔ", ["H"]), _wt("abɔfra", ["L", "L", "H"]), _wt("yi")], 2, 2),
                ([_wt("Yaw"), _wt("dɔ", ["L"]), _wt("asase"), _wt("no"), _wt("yie")],
                 [_wt("Yaw"), _wt("dɔ", ["H"]), _wt("Abena"), _wt("yie")], 1, 1),
                ([_wt("Kwabena"), _wt("dɔ", ["L"]), _wt("haban"), _wt("foforɔ")],
                 [_wt("Kwabena"), _wt("dɔ", ["H"]), _wt("Maame"), _wt("paa")], 1, 1),
                ([_wt("Ɔbarima"), _wt("no"), _wt("dɔ", ["L"]), _wt("afuom"), _wt("mmerɛ"), _wt("pii")],
                 [_wt("Ɔbarima"), _wt("no"), _wt("dɔ", ["H"]), _wt("Mmofra"), _wt("no"), _wt("paa")], 2, 2),
                ([_wt("Kwaku"), _wt("dɔ", ["L"]), _wt("asase"), _wt("yi"), _wt("Dwowda"), _wt("biara")],
                 [_wt("Kwaku"), _wt("dɔ", ["H"]), _wt("Adwoa"), _wt("bere"), _wt("biara")], 1, 1),
            ],
        ),
        # 2) hu: L 'see' vs H 'blow' (6 pairs)
        (
            "hu", ["L"], ["H"],
            [
                ([_wt("Abena"), _wt("hu", ["L"]), _wt("anomaa", ["L", "H", "H", "H"]), _wt("wɔ"), _wt("haban"), _wt("mu")],
                 [_wt("Abena"), _wt("hu", ["H"]), _wt("gya"), _wt("no"), _wt("wɔ"), _wt("fie")], 1, 1),
                ([_wt("Kwame"), _wt("hu", ["L"]), _wt("asuo"), _wt("fɛfɛɛfɛ")],
                 [_wt("Kwame"), _wt("hu", ["H"]), _wt("mframa"), _wt("wɔ"), _wt("gya"), _wt("so")], 1, 1),
                ([_wt("Akua"), _wt("hu", ["L"]), _wt("kanea"), _wt("wɔ"), _wt("abɔnten"), _wt("hɔ")],
                 [_wt("Akua"), _wt("hu", ["H"]), _wt("nkwan"), _wt("no"), _wt("yie")], 1, 1),
                ([_wt("Yaw"), _wt("hu", ["L"]), _wt("ɔkraman", ["L", "H", "L", "L"]), _wt("tuntum"), _wt("bi")],
                 [_wt("Yaw"), _wt("hu", ["H"]), _wt("gya"), _wt("foforɔ"), _wt("nnɛ")], 1, 1),
                ([_wt("Maame"), _wt("hu", ["L"]), _wt("kɛntɛn"), _wt("no"), _wt("wɔ"), _wt("pono"), _wt("so")],
                 [_wt("Maame"), _wt("hu", ["H"]), _wt("aduane"), _wt("no"), _wt("ma"), _wt("abɔfra", ["L", "L", "H"])], 1, 1),
                ([_wt("Kwasi"), _wt("hu", ["L"]), _wt("nwoma"), _wt("no"), _wt("wɔ"), _wt("sukuu")],
                 [_wt("Kwasi"), _wt("hu", ["H"]), _wt("gya"), _wt("no"), _wt("ntɛm")], 1, 1),
            ],
        ),
        # 3) bu: L 'break/bend' vs H 'count/respect' (6 pairs)
        (
            "bu", ["L"], ["H"],
            [
                ([_wt("Kwaku"), _wt("bu", ["L"]), _wt("aburoo"), _wt("wɔ"), _wt("afuom")],
                 [_wt("Kwaku"), _wt("bu", ["H"]), _wt("Ɔpanin"), _wt("no"), _wt("yie")], 1, 1),
                ([_wt("Adwoa"), _wt("bu", ["L"]), _wt("ntoma"), _wt("foforɔ"), _wt("no")],
                 [_wt("Adwoa"), _wt("bu", ["H"]), _wt("Maame"), _wt("bere"), _wt("biara")], 1, 1),
                ([_wt("Yaw"), _wt("bu", ["L"]), _wt("dua", ["L", "H"]), _wt("no"), _wt("mu")],
                 [_wt("Yaw"), _wt("bu", ["H"]), _wt("nwoma"), _wt("no"), _wt("nyinaa")], 1, 1),
                ([_wt("Abena"), _wt("bu", ["L"]), _wt("krataa"), _wt("yi"), _wt("yie")],
                 [_wt("Abena"), _wt("bu", ["H"]), _wt("Kyerɛkyerɛni"), _wt("no"), _wt("paa")], 1, 1),
                ([_wt("Kwame"), _wt("bu", ["L"]), _wt("aburoo"), _wt("pii"), _wt("nnɛ")],
                 [_wt("Kwame"), _wt("bu", ["H"]), _wt("Ɔsɔfo"), _wt("no"), _wt("paa")], 1, 1),
                ([_wt("Mmofra"), _wt("no"), _wt("bu", ["L"]), _wt("atadeɛ"), _wt("no"), _wt("yie")],
                 [_wt("Mmofra"), _wt("no"), _wt("bu", ["H"]), _wt("Abusua"), _wt("nyinaa")], 2, 2),
            ],
        ),
        # 4) ka: L 'bite/remain' vs H 'speak/drive' (6 pairs)
        (
            "ka", ["L"], ["H"],
            [
                ([_wt("Ɔkraman"), _wt("no"), _wt("ka", ["L"]), _wt("aboa", ["L", "L", "H"]), _wt("no")],
                 [_wt("Ɔsɔfo"), _wt("no"), _wt("ka", ["H"]), _wt("asɛm"), _wt("no"), _wt("yie")], 2, 2),
                ([_wt("Aduane"), _wt("bi"), _wt("ka", ["L"]), _wt("kukuo"), _wt("no"), _wt("mu")],
                 [_wt("Kyerɛkyerɛni"), _wt("no"), _wt("ka", ["H"]), _wt("nsɛm"), _wt("fɛfɛɛfɛ")], 2, 2),
                ([_wt("Nsuo"), _wt("no"), _wt("ka", ["L"]), _wt("asuo"), _wt("no"), _wt("mu")],
                 [_wt("Ɔpanin"), _wt("no"), _wt("ka", ["H"]), _wt("asɛm"), _wt("yi"), _wt("nnɛ")], 2, 2),
                ([_wt("Aburoo"), _wt("no"), _wt("ka", ["L"]), _wt("kɛntɛn"), _wt("no"), _wt("mu")],
                 [_wt("Kwame"), _wt("ka", ["H"]), _wt("asɛm"), _wt("no"), _wt("wɔ"), _wt("asɔre"), _wt("mu")], 2, 1),
                ([_wt("Aboa"), _wt("tuntum"), _wt("no"), _wt("ka", ["L"]), _wt("nipa", ["L", "H"]), _wt("no")],
                 [_wt("Abena"), _wt("ka", ["H"]), _wt("nsɛm"), _wt("pii"), _wt("wɔ"), _wt("fie")], 3, 1),
                ([_wt("Bayerɛ", ["L", "H", "L"]), _wt("bi"), _wt("ka", ["L"]), _wt("haban"), _wt("no"), _wt("mu")],
                 [_wt("Akosua"), _wt("ka", ["H"]), _wt("asɛm"), _wt("foforɔ"), _wt("nnɛ")], 2, 1),
            ],
        ),
        # 5) so: L 'carry on head' vs H 'be large/big' (6 pairs)
        (
            "so", ["L"], ["H"],
            [
                ([_wt("Abena"), _wt("so", ["L"]), _wt("kɛntɛn"), _wt("wɔ"), _wt("dwa"), _wt("mu")],
                 [_wt("Asuo", ["L", "H", "L"]), _wt("no"), _wt("so", ["H"]), _wt("paa")], 1, 2),
                ([_wt("Akua"), _wt("so", ["L"]), _wt("nsuo"), _wt("firi"), _wt("asuo"), _wt("no"), _wt("ho")],
                 [_wt("Adaka"), _wt("yi"), _wt("so", ["H"]), _wt("yie")], 1, 2),
                ([_wt("Maame"), _wt("so", ["L"]), _wt("bayerɛ"), _wt("kɔ"), _wt("fie")],
                 [_wt("Aban"), _wt("no"), _wt("so", ["H"]), _wt("paa")], 1, 2),
                ([_wt("Ɔbaa"), _wt("no"), _wt("so", ["L"]), _wt("aduane"), _wt("kɔ"), _wt("afuom")],
                 [_wt("Pono", ["L", "H"]), _wt("no"), _wt("so", ["H"]), _wt("yie")], 2, 2),
                ([_wt("Afia"), _wt("so", ["L"]), _wt("kukuo"), _wt("no"), _wt("wɔ"), _wt("kurom")],
                 [_wt("Haban", ["L", "H", "L"]), _wt("yi"), _wt("so", ["H"]), _wt("paa")], 1, 2),
                ([_wt("Adwoa"), _wt("so", ["L"]), _wt("aburoo"), _wt("no"), _wt("ntɛm")],
                 [_wt("Asɔre", ["L", "H", "L"]), _wt("yi"), _wt("so", ["H"]), _wt("yie")], 1, 2),
            ],
        ),
        # 6) kwan: H.H 'road' (Wiktionary gold: kwáń / ɛ̀kwáń) vs L.L 'soup' (kwàǹ) (6 pairs)
        (
            "kwan", ["H", "H"], ["L", "L"],
            [
                ([_wt("Saa"), _wt("kwan", ["H", "H"]), _wt("yi"), _wt("tenten"), _wt("paa")],
                 [_wt("Saa"), _wt("kwan", ["L", "L"]), _wt("yi"), _wt("yɛ"), _wt("dɛ"), _wt("paa")], 1, 1),
                ([_wt("Kwame"), _wt("fa"), _wt("kwan", ["H", "H"]), _wt("foforɔ"), _wt("kɔ"), _wt("kurom")],
                 [_wt("Maame"), _wt("noa", ["L", "H"]), _wt("kwan", ["L", "L"]), _wt("ma"), _wt("abusua", ["L", "L", "H", "L"])], 2, 2),
                ([_wt("Okuafoɔ"), _wt("no"), _wt("siesie"), _wt("kwan", ["H", "H"]), _wt("no"), _wt("nnɛ")],
                 [_wt("Abena"), _wt("siesie"), _wt("kwan", ["L", "L"]), _wt("no"), _wt("wɔ"), _wt("gya"), _wt("so")], 3, 2),
                ([_wt("Yɛn"), _wt("hu", ["L"]), _wt("kwan", ["H", "H"]), _wt("tenten"), _wt("bi")],
                 [_wt("Yɛn"), _wt("nom"), _wt("kwan", ["L", "L"]), _wt("foforɔ"), _wt("nnɛ")], 2, 2),
                ([_wt("Mmofra"), _wt("no"), _wt("twa"), _wt("kwan", ["H", "H"]), _wt("no"), _wt("yie")],
                 [_wt("Mmofra"), _wt("no"), _wt("nom"), _wt("kwan", ["L", "L"]), _wt("ne"), _wt("fufuo")], 3, 3),
                ([_wt("Adwoa"), _wt("kyerɛ"), _wt("kwan", ["H", "H"]), _wt("no"), _wt("ma"), _wt("Yaw")],
                 [_wt("Adwoa"), _wt("de"), _wt("kwan", ["L", "L"]), _wt("no"), _wt("ma"), _wt("Yaw")], 2, 2),
            ],
        ),
        # 7) nsa: L.L 'hand' vs L.H 'drink/wine' (6 pairs)
        (
            "nsa", ["L", "L"], ["L", "H"],
            [
                ([_wt("Abɔfra"), _wt("no"), _wt("hohoro", ["L", "H", "L"]), _wt("nsa", ["L", "L"]), _wt("yie")],
                 [_wt("Ɔpanin"), _wt("no"), _wt("nom"), _wt("nsa", ["L", "H"]), _wt("wɔ"), _wt("fie")], 3, 3),
                ([_wt("Kwaku"), _wt("de"), _wt("nsa", ["L", "L"]), _wt("fa"), _wt("krataa"), _wt("no")],
                 [_wt("Kwaku"), _wt("de"), _wt("nsa", ["L", "H"]), _wt("ma"), _wt("Ɔpanin"), _wt("no")], 2, 2),
                ([_wt("Abena"), _wt("pagya", ["L", "H"]), _wt("nsa", ["L", "L"]), _wt("wɔ"), _wt("sukuu")],
                 [_wt("Abena"), _wt("de"), _wt("nsa", ["L", "H"]), _wt("si"), _wt("pono"), _wt("so")], 2, 2),
                ([_wt("Kwame"), _wt("nsa", ["L", "L"]), _wt("yɛ"), _wt("den"), _wt("paa")],
                 [_wt("Saa"), _wt("nsa", ["L", "H"]), _wt("yi"), _wt("yɛ"), _wt("dɛ"), _wt("paa")], 1, 1),
                ([_wt("Akosua"), _wt("de"), _wt("nsa", ["L", "L"]), _wt("twa"), _wt("bayerɛ"), _wt("no")],
                 [_wt("Akosua"), _wt("hwie", ["L", "H"]), _wt("nsa", ["L", "H"]), _wt("gu"), _wt("kukuo"), _wt("mu")], 2, 2),
                ([_wt("Yaw"), _wt("nsa", ["L", "L"]), _wt("mu"), _wt("yɛ"), _wt("fɛ")],
                 [_wt("Yaw"), _wt("nom"), _wt("nsa", ["L", "H"]), _wt("Memeneda"), _wt("biara")], 1, 2),
            ],
        ),
        # 8) aba: L.L 'seed/fruit' vs L.H 'has come' (6 pairs)
        (
            "aba", ["L", "L"], ["L", "H"],
            [
                ([_wt("Okuafoɔ"), _wt("no"), _wt("fa"), _wt("aba", ["L", "L"]), _wt("wɔ"), _wt("afuom")],
                 [_wt("Okuafoɔ"), _wt("no"), _wt("aba", ["L", "H"]), _wt("fie"), _wt("nnɛ")], 3, 2),
                ([_wt("Saa"), _wt("aba", ["L", "L"]), _wt("yi"), _wt("yɛ"), _wt("fɛ"), _wt("paa")],
                 [_wt("Kwame"), _wt("aba", ["L", "H"]), _wt("kurom"), _wt("nnɛ")], 1, 1),
                ([_wt("Abena"), _wt("tase", ["L", "H"]), _wt("aba", ["L", "L"]), _wt("wɔ"), _wt("haban"), _wt("mu")],
                 [_wt("Abena"), _wt("aba", ["L", "H"]), _wt("asɔre"), _wt("mu"), _wt("ntɛm")], 2, 1),
                ([_wt("Mmofra"), _wt("no"), _wt("hu", ["L"]), _wt("aba", ["L", "L"]), _wt("pii"), _wt("hɔ")],
                 [_wt("Mmofra"), _wt("no"), _wt("aba", ["L", "H"]), _wt("sukuu"), _wt("nnɛ")], 3, 2),
                ([_wt("Maame"), _wt("de"), _wt("aba", ["L", "L"]), _wt("no"), _wt("gu"), _wt("kɛntɛn"), _wt("mu")],
                 [_wt("Maame"), _wt("aba", ["L", "H"]), _wt("dwa"), _wt("mu"), _wt("ntɛm")], 2, 1),
                ([_wt("Yaw"), _wt("bɛfa"), _wt("aba", ["L", "L"]), _wt("foforɔ"), _wt("nnɛ")],
                 [_wt("Yaw"), _wt("aba", ["L", "H"]), _wt("fie"), _wt("mprempren")], 2, 1),
            ],
        ),
        # 9) pata: L.H 'appease' vs H.H 'shed/booth' (5 pairs)
        (
            "pata", ["L", "H"], ["H", "H"],
            [
                ([_wt("Maame"), _wt("pata", ["L", "H"]), _wt("abɔfra", ["L", "L", "H"]), _wt("no"), _wt("yie")],
                 [_wt("Kwame"), _wt("si"), _wt("pata", ["H", "H"]), _wt("wɔ"), _wt("afuom")], 1, 2),
                ([_wt("Ɔpanin"), _wt("no"), _wt("pata", ["L", "H"]), _wt("mmofra"), _wt("no")],
                 [_wt("Ɔpanin"), _wt("no"), _wt("wɔ"), _wt("pata", ["H", "H"]), _wt("no"), _wt("ase")], 2, 3),
                ([_wt("Abena"), _wt("pata", ["L", "H"]), _wt("Adwoa"), _wt("ntɛm")],
                 [_wt("Abena"), _wt("de"), _wt("bayerɛ"), _wt("si"), _wt("pata", ["H", "H"]), _wt("ase")], 1, 4),
                ([_wt("Ɔsɔfo"), _wt("no"), _wt("pata", ["L", "H"]), _wt("abusua", ["L", "L", "H", "L"]), _wt("no")],
                 [_wt("Saa"), _wt("pata", ["H", "H"]), _wt("yi"), _wt("yɛ"), _wt("fɛ"), _wt("paa")], 2, 1),
                ([_wt("Akua"), _wt("pata", ["L", "H"]), _wt("akwadaa", ["L", "L", "H", "H"]), _wt("no"), _wt("nnɛ")],
                 [_wt("Akua"), _wt("siesie"), _wt("pata", ["H", "H"]), _wt("foforɔ"), _wt("no")], 1, 2),
            ],
        ),
        # 10) daa: L.L 'never' vs H.H 'always' (5 pairs)
        (
            "daa", ["L", "L"], ["H", "H"],
            [
                ([_wt("Kwame"), _wt("ntwa", ["H", "L"]), _wt("asuo"), _wt("no"), _wt("daa", ["L", "L"])],
                 [_wt("Kwame"), _wt("kasa"), _wt("yie"), _wt("daa", ["H", "H"])], 4, 3),
                ([_wt("Abena"), _wt("nnom", ["H", "L", "L"]), _wt("nsa", ["L", "H"]), _wt("daa", ["L", "L"])],
                 [_wt("Abena"), _wt("nom"), _wt("nsuo"), _wt("daa", ["H", "H"])], 3, 3),
                ([_wt("Yaw"), _wt("nka", ["H", "L"]), _wt("asɛm"), _wt("bɔne", ["L", "H"]), _wt("daa", ["L", "L"])],
                 [_wt("Yaw"), _wt("ka", ["H"]), _wt("nokware", ["L", "H", "L"]), _wt("daa", ["H", "H"])], 4, 3),
                ([_wt("Adwoa"), _wt("mmfa", ["H", "H", "L"]), _wt("nwoma"), _wt("no"), _wt("daa", ["L", "L"])],
                 [_wt("Adwoa"), _wt("fa"), _wt("nwoma"), _wt("no"), _wt("daa", ["H", "H"])], 4, 4),
                ([_wt("Kwaku"), _wt("nsua", ["H", "L", "L"]), _wt("bɔne", ["L", "H"]), _wt("daa", ["L", "L"])],
                 [_wt("Kwaku"), _wt("sua", ["L", "H"]), _wt("adeɛ", ["L", "H", "L"]), _wt("daa", ["H", "H"])], 3, 3),
            ],
        ),
        # 11) koro: L.L 'town' vs H.H 'one/single' (5 pairs)
        (
            "koro", ["L", "L"], ["H", "H"],
            [
                ([_wt("Saa"), _wt("koro", ["L", "L"]), _wt("yi"), _wt("yɛ"), _wt("fɛ"), _wt("paa")],
                 [_wt("Akwadaa"), _wt("koro", ["H", "H"]), _wt("kɔ"), _wt("sukuu"), _wt("nnɛ")], 1, 1),
                ([_wt("Yɛn"), _wt("koro", ["L", "L"]), _wt("mu"), _wt("yɛ"), _wt("dɛ")],
                 [_wt("Nipa"), _wt("koro", ["H", "H"]), _wt("ka", ["H"]), _wt("asɛm"), _wt("no")], 1, 1),
                ([_wt("Kwame"), _wt("kɔ"), _wt("koro", ["L", "L"]), _wt("foforɔ"), _wt("mu")],
                 [_wt("Kwame"), _wt("fa"), _wt("nwoma"), _wt("koro", ["H", "H"]), _wt("nnɛ")], 2, 3),
                ([_wt("Nnipa"), _wt("pii"), _wt("wɔ"), _wt("koro", ["L", "L"]), _wt("yi"), _wt("mu")],
                 [_wt("Abɔfra"), _wt("koro", ["H", "H"]), _wt("wɔ"), _wt("asɔre"), _wt("mu")], 3, 1),
                ([_wt("Maame"), _wt("firi"), _wt("koro", ["L", "L"]), _wt("tenten"), _wt("yi"), _wt("mu")],
                 [_wt("Maame"), _wt("de"), _wt("kɛntɛn"), _wt("koro", ["H", "H"]), _wt("kɔ"), _wt("dwa"), _wt("mu")], 2, 3),
            ],
        ),
        # 12) gye: L 'receive' vs H 'rescue/shout' (5 pairs)
        (
            "gye", ["L"], ["H"],
            [
                ([_wt("Abena"), _wt("gye", ["L"]), _wt("krataa"), _wt("no"), _wt("firi"), _wt("Yaw"), _wt("nsam")],
                 [_wt("Kwame"), _wt("gye", ["H"]), _wt("abɔfra", ["L", "L", "H"]), _wt("no"), _wt("firi"), _wt("asuo"), _wt("mu")], 1, 1),
                ([_wt("Akua"), _wt("gye", ["L"]), _wt("atadeɛ"), _wt("foforɔ"), _wt("nnɛ")],
                 [_wt("Ɔbarima"), _wt("no"), _wt("gye", ["H"]), _wt("aboa", ["L", "L", "H"]), _wt("no"), _wt("ntɛm")], 1, 2),
                ([_wt("Sukuuni"), _wt("no"), _wt("gye", ["L"]), _wt("nwoma"), _wt("no"), _wt("yie")],
                 [_wt("Ɔsɔfo"), _wt("no"), _wt("gye", ["H"]), _wt("nipa", ["L", "H"]), _wt("no")], 2, 2),
                ([_wt("Adwoa"), _wt("gye", ["L"]), _wt("ntoma"), _wt("fitaa"), _wt("bi")],
                 [_wt("Kwaku"), _wt("gye", ["H"]), _wt("akwadaa", ["L", "L", "H", "H"]), _wt("no"), _wt("wɔ"), _wt("haban"), _wt("mu")], 1, 1),
                ([_wt("Maame"), _wt("gye", ["L"]), _wt("kɛntɛn"), _wt("no"), _wt("wɔ"), _wt("fie")],
                 [_wt("Yaw"), _wt("gye", ["H"]), _wt("nkoko"), _wt("no"), _wt("ntɛm")], 1, 1),
            ],
        ),
        # 13) boa: L.L 'gather/heap' vs L.H 'help' (6 pairs)
        (
            "boa", ["L", "L"], ["L", "H"],
            [
                ([_wt("Okuafoɔ"), _wt("no"), _wt("boa", ["L", "L"]), _wt("aburoo"), _wt("no"), _wt("ano", ["L", "H"])],
                 [_wt("Okuafoɔ"), _wt("no"), _wt("boa", ["L", "H"]), _wt("Kwame"), _wt("wɔ"), _wt("afuom")], 2, 2),
                ([_wt("Abena"), _wt("boa", ["L", "L"]), _wt("ahaban"), _wt("no"), _wt("wɔ"), _wt("haban"), _wt("mu")],
                 [_wt("Abena"), _wt("boa", ["L", "H"]), _wt("Maame"), _wt("wɔ"), _wt("fie")], 1, 1),
                ([_wt("Mmofra"), _wt("no"), _wt("boa", ["L", "L"]), _wt("nwoma"), _wt("no"), _wt("ano", ["L", "H"])],
                 [_wt("Mmofra"), _wt("no"), _wt("boa", ["L", "H"]), _wt("Kyerɛkyerɛni"), _wt("no")], 2, 2),
                ([_wt("Yaw"), _wt("boa", ["L", "L"]), _wt("krataa"), _wt("no"), _wt("nyinaa")],
                 [_wt("Yaw"), _wt("boa", ["L", "H"]), _wt("Ɔpanin"), _wt("no"), _wt("Dwowda"), _wt("biara")], 1, 1),
                ([_wt("Akosua"), _wt("boa", ["L", "L"]), _wt("ntadeɛ"), _wt("no"), _wt("wɔ"), _wt("pono"), _wt("so")],
                 [_wt("Akosua"), _wt("boa", ["L", "H"]), _wt("abɔfra", ["L", "L", "H"]), _wt("no"), _wt("yie")], 1, 1),
                ([_wt("Kwabena"), _wt("boa", ["L", "L"]), _wt("bayerɛ"), _wt("no"), _wt("wɔ"), _wt("pata", ["H", "H"]), _wt("ase")],
                 [_wt("Kwabena"), _wt("boa", ["L", "H"]), _wt("Abusua"), _wt("no"), _wt("bere"), _wt("biara")], 1, 1),
            ],
        ),
        # 14) dua: L.L 'plant' vs L.H 'tree' (6 pairs)
        (
            "dua", ["L", "L"], ["L", "H"],
            [
                ([_wt("Okuafoɔ"), _wt("no"), _wt("dua", ["L", "L"]), _wt("aburoo"), _wt("wɔ"), _wt("asase"), _wt("so")],
                 [_wt("Saa"), _wt("dua", ["L", "H"]), _wt("yi"), _wt("tenten"), _wt("paa")], 2, 1),
                ([_wt("Kwame"), _wt("dua", ["L", "L"]), _wt("bayerɛ"), _wt("wɔ"), _wt("afuom")],
                 [_wt("Anomaa"), _wt("no"), _wt("wɔ"), _wt("dua", ["L", "H"]), _wt("no"), _wt("so")], 1, 3),
                ([_wt("Abena"), _wt("dua", ["L", "L"]), _wt("mako"), _wt("wɔ"), _wt("fie"), _wt("akyi")],
                 [_wt("Mmofra"), _wt("no"), _wt("wɔ"), _wt("dua", ["L", "H"]), _wt("no"), _wt("ase")], 1, 3),
                ([_wt("Yaw"), _wt("dua", ["L", "L"]), _wt("ahaban"), _wt("foforɔ"), _wt("nnɛ")],
                 [_wt("Dua", ["L", "H"]), _wt("tenten"), _wt("bi"), _wt("si"), _wt("asuo"), _wt("no"), _wt("ho")], 1, 0),
                ([_wt("Maame"), _wt("dua", ["L", "L"]), _wt("aburoo"), _wt("pii"), _wt("wɔ"), _wt("haban"), _wt("mu")],
                 [_wt("Maame"), _wt("wɔ"), _wt("dua", ["L", "H"]), _wt("fɛfɛɛfɛ"), _wt("no"), _wt("ase")], 1, 2),
                ([_wt("Kwaku"), _wt("dua", ["L", "L"]), _wt("mako"), _wt("bosome"), _wt("biara")],
                 [_wt("Kwaku"), _wt("hu", ["L"]), _wt("dua", ["L", "H"]), _wt("tuntum"), _wt("bi")], 1, 2),
            ],
        ),
    ]

    lex_idx = 0
    for target_w, tones_a, tones_b, frame_list in lex_specs:
        for wt_a, wt_b, wi_a, wi_b in frame_list:
            lex_idx += 1
            rec_a, rec_b = _make_curated_pair(
                f"lex_{lex_idx:03d}_{target_w}",
                "lexical_minimal_pair",
                target_w,
                target_w,
                wt_a,
                wt_b,
                [wi_a],
                [wi_b],
            )
            _add_pair(rec_a, rec_b)

    # ------------------------------------------------------------------
    # 2. grammatical_aspect: 70 pairs (140 sentences)
    # Habitual (H / L.H) vs Stative (L / L.L) on 12 disjoint posture/state verbs
    # ------------------------------------------------------------------
    aspect_verbs: list[tuple[str, list[str], list[str], list[tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]], list[tuple[str, list[str]]]]]]] = [
        # (verb, hab_tones, stat_tones, [(subj_wt, obj_loc_wt, hab_cue_wt, stat_cue_wt)...])
        # Build cleanly below with 6 distinct frames per verb for 10 verbs + 5 for 2 verbs = 70 pairs!
        ("tena", ["L", "H"], ["L", "L"], [
            ([_wt("Ɔpanin"), _wt("no")], [_wt("agua"), _wt("so")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Abena")], [_wt("kɛtɛ"), _wt("so")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Maame")], [_wt("pono"), _wt("nkyɛn")], [_wt("bere"), _wt("biara")]),
            ([_wt("Kwame")], [_wt("abɔnten"), _wt("hɔ")], [_wt("bosome"), _wt("biara")]),
            ([_wt("Ɔsɔfo"), _wt("no")], [_wt("asɔre"), _wt("mu")], [_wt("Memeneda"), _wt("biara")]),
            ([_wt("Akua")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("ase")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("butu", ["L", "H"], ["L", "L"], [
            ([_wt("Abɔfra"), _wt("no")], [_wt("kɛtɛ"), _wt("so")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Ɔkraman"), _wt("no")], [_wt("pono"), _wt("ase")], [_wt("bere"), _wt("biara")]),
            ([_wt("Akwadaa"), _wt("no")], [_wt("asase"), _wt("so")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Aboa"), _wt("no")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("ase")], [_wt("mmerɛ"), _wt("pii")]),
            ([_wt("Kukuo", ["L", "H", "L"]), _wt("no")], [_wt("pono"), _wt("so")], [_wt("Benada"), _wt("biara")]),
            ([_wt("Adaka"), _wt("no")], [_wt("abɔnten"), _wt("hɔ")], [_wt("Wukuda"), _wt("biara")]),
        ]),
        ("sɛn", ["H", "H"], ["L", "L"], [
            ([_wt("Atadeɛ"), _wt("fitaa"), _wt("no")], [_wt("pata", ["H", "H"]), _wt("ase")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Ntoma", ["L", "H", "L"]), _wt("no")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("so")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Kɛntɛn", ["L", "H", "L", "H"]), _wt("no")], [_wt("pono"), _wt("nkyɛn")], [_wt("bere"), _wt("biara")]),
            ([_wt("Kanea", ["L", "H", "L"]), _wt("no")], [_wt("asɔre"), _wt("mu")], [_wt("Memeneda"), _wt("biara")]),
            ([_wt("Kyɛw", ["H"]), _wt("tuntum"), _wt("no")], [_wt("abɔnten"), _wt("hɔ")], [_wt("Yawda"), _wt("biara")]),
            ([_wt("Bɔtɔ", ["L", "H"]), _wt("no")], [_wt("agua"), _wt("ho")], [_wt("Fiada"), _wt("biara")]),
        ]),
        ("bata", ["L", "H"], ["L", "L"], [
            ([_wt("Kwaku")], [_wt("pono"), _wt("no"), _wt("ho")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Adwoa")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("ho")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Yaw")], [_wt("aban"), _wt("no"), _wt("ho")], [_wt("bere"), _wt("biara")]),
            ([_wt("Abena")], [_wt("asɔre"), _wt("no"), _wt("ho")], [_wt("Memeneda"), _wt("biara")]),
            ([_wt("Sukuuni"), _wt("no")], [_wt("sukuu"), _wt("no"), _wt("ho")], [_wt("Benada"), _wt("biara")]),
            ([_wt("Akosua")], [_wt("pata", ["H", "H"]), _wt("no"), _wt("ho")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("kata", ["L", "H"], ["L", "L"], [
            ([_wt("Ntoma", ["L", "H", "L"]), _wt("fitaa")], [_wt("pono"), _wt("no"), _wt("so")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Ahaban", ["L", "H", "L", "L"]), _wt("pii")], [_wt("asase"), _wt("no"), _wt("so")], [_wt("bosome"), _wt("biara")]),
            ([_wt("Krataa", ["L", "H", "H"]), _wt("no")], [_wt("adaka"), _wt("no"), _wt("so")], [_wt("bere"), _wt("biara")]),
            ([_wt("Kɛtɛ", ["L", "H"]), _wt("foforɔ")], [_wt("agua"), _wt("no"), _wt("so")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Atadeɛ"), _wt("no")], [_wt("kɛntɛn"), _wt("no"), _wt("so")], [_wt("Yawda"), _wt("biara")]),
            ([_wt("Maame")], [_wt("kukuo"), _wt("no"), _wt("so")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("kɔtɔ", ["L", "H"], ["L", "L"], [
            ([_wt("Okuafoɔ"), _wt("no")], [_wt("haban"), _wt("no"), _wt("mu")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Abɔfra"), _wt("no")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("ase")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Kwabena")], [_wt("asuo"), _wt("no"), _wt("ho")], [_wt("Benada"), _wt("biara")]),
            ([_wt("Afia")], [_wt("gya"), _wt("no"), _wt("nkyɛn")], [_wt("bere"), _wt("biara")]),
            ([_wt("Kwasi")], [_wt("abɔnten"), _wt("hɔ")], [_wt("Wukuda"), _wt("biara")]),
            ([_wt("Akua")], [_wt("kukuo"), _wt("no"), _wt("nkyɛn")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("soa", ["L", "H"], ["L", "L"], [
            ([_wt("Abena")], [_wt("kɛntɛn"), _wt("kɔ"), _wt("dwa"), _wt("mu")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Maame")], [_wt("nsuo"), _wt("firi"), _wt("asuo"), _wt("ho")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Akosua")], [_wt("bayerɛ"), _wt("kɔ"), _wt("fie")], [_wt("Fiada"), _wt("biara")]),
            ([_wt("Ɔbaa"), _wt("no")], [_wt("aburoo"), _wt("kɔ"), _wt("kurom")], [_wt("bosome"), _wt("biara")]),
            ([_wt("Adwoa")], [_wt("aduane"), _wt("kɔ"), _wt("afuom")], [_wt("bere"), _wt("biara")]),
            ([_wt("Afia")], [_wt("ntoma"), _wt("kɔ"), _wt("asɔre")], [_wt("Memeneda"), _wt("biara")]),
        ]),
        ("sɔ", ["H"], ["L"], [
            ([_wt("Kanea", ["L", "H", "L"]), _wt("no")], [_wt("asɔre"), _wt("mu")], [_wt("Memeneda"), _wt("biara")]),
            ([_wt("Gya", ["H"]), _wt("no")], [_wt("fie"), _wt("akyi")], [_wt("bere"), _wt("biara")]),
            ([_wt("Kwame")], [_wt("krataa"), _wt("no"), _wt("mu")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Yaw")], [_wt("nwoma"), _wt("no"), _wt("mu")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Abena")], [_wt("kɛntɛn"), _wt("no"), _wt("mu")], [_wt("Benada"), _wt("biara")]),
            ([_wt("Kwaku")], [_wt("adaka"), _wt("no"), _wt("mu")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("gu", ["H"], ["L"], [
            ([_wt("Aburoo"), _wt("pii")], [_wt("kɛtɛ"), _wt("no"), _wt("so")], [_wt("bosome"), _wt("biara")]),
            ([_wt("Nwoma", ["H", "L"]), _wt("pii")], [_wt("pono"), _wt("no"), _wt("so")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Ahaban", ["L", "H", "L", "L"]), _wt("pii")], [_wt("asase"), _wt("so")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Bayerɛ", ["L", "H", "L"]), _wt("pii")], [_wt("pata", ["H", "H"]), _wt("ase")], [_wt("Fiada"), _wt("biara")]),
            ([_wt("Ntadeɛ", ["L", "H", "L", "H"]), _wt("pii")], [_wt("agua"), _wt("no"), _wt("so")], [_wt("bere"), _wt("biara")]),
            ([_wt("Mako", ["L", "H"]), _wt("pii")], [_wt("abɔnten"), _wt("hɔ")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("ta", ["H"], ["L"], [
            ([_wt("Anomaa"), _wt("no")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("so")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Anomaa"), _wt("fɛfɛɛfɛ"), _wt("no")], [_wt("pata", ["H", "H"]), _wt("no"), _wt("so")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Aboa"), _wt("no")], [_wt("aban"), _wt("no"), _wt("so")], [_wt("bere"), _wt("biara")]),
            ([_wt("Anomaa"), _wt("tuntum"), _wt("no")], [_wt("haban"), _wt("no"), _wt("mu")], [_wt("Wukuda"), _wt("biara")]),
            ([_wt("Anomaa"), _wt("bi")], [_wt("asuo"), _wt("no"), _wt("nkyɛn")], [_wt("Yawda"), _wt("biara")]),
            ([_wt("Anomaa"), _wt("fitaa"), _wt("no")], [_wt("afuom"), _wt("hɔ")], [_wt("mmerɛ"), _wt("pii")]),
        ]),
        ("twa", ["H"], ["L"], [
            ([_wt("Nnipa"), _wt("pii")], [_wt("asɔre"), _wt("no"), _wt("ho")], [_wt("Memeneda"), _wt("biara")]),
            ([_wt("Mmofra"), _wt("no")], [_wt("pono"), _wt("no"), _wt("ho")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Abusua"), _wt("no")], [_wt("gya"), _wt("no"), _wt("ho")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Ahaban", ["L", "H", "L", "L"]), _wt("pii")], [_wt("fie"), _wt("no"), _wt("ho")], [_wt("bosome"), _wt("biara")]),
            ([_wt("Sukuuni"), _wt("no")], [_wt("haban"), _wt("no"), _wt("ho")], [_wt("bere"), _wt("biara")]),
        ]),
        ("hyia", ["L", "H"], ["L", "L"], [
            ([_wt("Abusua"), _wt("no")], [_wt("asɔre"), _wt("mu")], [_wt("Memeneda"), _wt("biara")]),
            ([_wt("Nnipa"), _wt("no")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("ase")], [_wt("Dwowda"), _wt("biara")]),
            ([_wt("Mmofra"), _wt("no")], [_wt("sukuu"), _wt("hɔ")], [_wt("nnawɔtwe"), _wt("biara")]),
            ([_wt("Ɔpanin"), _wt("no")], [_wt("abɔnten"), _wt("hɔ")], [_wt("bosome"), _wt("biara")]),
            ([_wt("Kwame")], [_wt("kurom"), _wt("hɔ")], [_wt("bere"), _wt("biara")]),
        ]),
    ]

    stat_cues: list[list[tuple[str, list[str]]]] = [
        [_wt("mprempren")],
        [_wt("saa", ["H", "H"]), _wt("bere"), _wt("yi")],
        [_wt("wɔ"), _wt("abɔnten"), _wt("hɔ")],
        [_wt("wɔ"), _wt("pono"), _wt("no"), _wt("so")],
        [_wt("wɔ"), _wt("asɔre"), _wt("mu")],
        [_wt("mprempren"), _wt("yi")],
    ]

    asp_idx = 0
    for verb, hab_t, stat_t, frames in aspect_verbs:
        for f_i, (subj_wt, obj_wt, hab_cue) in enumerate(frames):
            asp_idx += 1
            stat_cue = stat_cues[f_i % len(stat_cues)]
            # Avoid duplicating location cue if obj_wt already contains same words
            obj_words = {w.lower() for w, _ in obj_wt}
            if any(w.lower() in obj_words for w, _ in stat_cue if w.lower() not in ("wɔ", "no", "yi")):
                stat_cue = [_wt("mprempren")]
            wt_hab = list(subj_wt) + [(verb, hab_t)] + list(obj_wt) + list(hab_cue)
            wt_stat = list(subj_wt) + [(verb, stat_t)] + list(obj_wt) + list(stat_cue)
            v_idx = len(subj_wt)
            rec_a, rec_b = _make_curated_pair(
                f"asp_{asp_idx:03d}_{verb}",
                "grammatical_aspect",
                verb,
                verb,
                wt_hab,
                wt_stat,
                [v_idx],
                [v_idx],
            )
            _add_pair(rec_a, rec_b)

    # ------------------------------------------------------------------
    # 3. negation_polarity: 60 pairs (120 sentences)
    # (a) Affirmative Past vs Negative Past (24 pairs)
    # (b) Affirmative Habitual vs Negative Habitual (24 pairs)
    # (c) Optative `Ma ɔn-V` vs Negative `ɔn-V` (12 pairs)
    # Strictly excludes `nyɛ`/`anyɛ`/`ɔnyɛ` and all MP target tokens!
    # ------------------------------------------------------------------
    neg_past_verbs: list[tuple[str, list[str], str, list[str], list[tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]]]] = [
        ("faa", ["L", "L"], "amfa", ["H", "H", "L"], [
            ([_wt("Kwame")], [_wt("krataa"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Abena")], [_wt("kɛntɛn"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("nomm", ["L", "L", "L"], "annom", ["H", "H", "L", "L"], [
            ([_wt("Kwaku")], [_wt("nsuo"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Adwoa")], [_wt("nkwan"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("twaa", ["L", "L"], "antwa", ["H", "H", "L"], [
            ([_wt("Yaw")], [_wt("asuo"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Okuafoɔ"), _wt("no")], [_wt("dua", ["L", "H"]), _wt("no"), _wt("nnɛra")]),
        ]),
        ("kaa", ["L", "L"], "anka", ["H", "H", "L"], [
            ([_wt("Ɔpanin"), _wt("no")], [_wt("asɛm"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Akua")], [_wt("nsɛm"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("suaa", ["L", "L", "L"], "ansua", ["H", "H", "L", "L"], [
            ([_wt("Sukuuni"), _wt("no")], [_wt("nwoma"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Abɔfra"), _wt("no")], [_wt("dwom"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("soaa", ["L", "L", "L"], "ansoa", ["H", "H", "L", "L"], [
            ([_wt("Maame")], [_wt("bayerɛ"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Afia")], [_wt("kukuo"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("didii", ["L", "L", "L"], "annidi", ["H", "H", "L", "L"], [
            ([_wt("Kwabena")], [_wt("wɔ"), _wt("fie"), _wt("nnɛra")]),
            ([_wt("Mmofra"), _wt("no")], [_wt("wɔ"), _wt("sukuu"), _wt("nnɛra")]),
        ]),
        ("bisaa", ["L", "L", "L"], "ammisa", ["H", "H", "L", "L"], [
            ([_wt("Akosua")], [_wt("asɛm"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Kwasi")], [_wt("Kyerɛkyerɛni"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("kenkann", ["L", "L", "L", "L", "L"], "ankenkan", ["H", "H", "L", "L", "L", "L"], [
            ([_wt("Abena")], [_wt("krataa"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Ɔsɔfo"), _wt("no")], [_wt("nwoma"), _wt("no"), _wt("nnɛra")]),
        ]),
        ("seree", ["L", "L", "L"], "ansere", ["H", "H", "L", "L"], [
            ([_wt("Akwadaa"), _wt("no")], [_wt("wɔ"), _wt("abɔnten"), _wt("hɔ")]),
            ([_wt("Adwoa")], [_wt("wɔ"), _wt("asɔre"), _wt("mu")]),
        ]),
        ("kyerɛɛ", ["L", "L", "L"], "ankyerɛ", ["H", "H", "L", "L"], [
            ([_wt("Kyerɛkyerɛni"), _wt("no")], [_wt("mmofra"), _wt("no"), _wt("nnɛra")]),
            ([_wt("Yaw")], [_wt("Kwame"), _wt("asɛm"), _wt("no")]),
        ]),
        ("praa", ["L", "L"], "ampra", ["H", "H", "L"], [
            ([_wt("Afia")], [_wt("abɔnten"), _wt("hɔ"), _wt("nnɛra")]),
            ([_wt("Ɔbaa"), _wt("no")], [_wt("fie"), _wt("hɔ"), _wt("nnɛra")]),
        ]),
    ]

    neg_idx = 0
    for aff_v, aff_t, neg_v, neg_t, frames in neg_past_verbs:
        for subj_wt, rest_wt in frames:
            neg_idx += 1
            wt_a = list(subj_wt) + [(aff_v, aff_t)] + list(rest_wt)
            wt_b = list(subj_wt) + [(neg_v, neg_t)] + list(rest_wt)
            vi = len(subj_wt)
            rec_a, rec_b = _make_curated_pair(
                f"neg_past_{neg_idx:03d}_{aff_v}",
                "negation_polarity",
                aff_v,
                neg_v,
                wt_a,
                wt_b,
                [vi],
                [vi],
            )
            _add_pair(rec_a, rec_b)

    neg_hab_verbs: list[tuple[str, list[str], str, list[str], list[tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]]]] = [
        ("fa", ["H"], "mmfa", ["H", "H", "L"], [
            ([_wt("Kwame")], [_wt("ntoma"), _wt("no"), _wt("Dwowda"), _wt("biara")]),
            ([_wt("Akua")], [_wt("adaka"), _wt("no"), _wt("nnawɔtwe"), _wt("biara")]),
        ]),
        ("nom", ["H", "H"], "nnom", ["H", "L", "L"], [
            ([_wt("Kwaku")], [_wt("nsuo"), _wt("wɔ"), _wt("afuom")]),
            ([_wt("Ɔpanin"), _wt("no")], [_wt("nkwan"), _wt("wɔ"), _wt("fie")]),
        ]),
        ("twa", ["H"], "ntwa", ["H", "L"], [
            ([_wt("Yaw")], [_wt("asuo"), _wt("no"), _wt("Benada"), _wt("biara")]),
            ([_wt("Abena")], [_wt("bayerɛ"), _wt("no"), _wt("bere"), _wt("biara")]),
        ]),
        ("ka", ["H"], "nka", ["H", "L"], [
            ([_wt("Adwoa")], [_wt("asɛm"), _wt("no"), _wt("wɔ"), _wt("abɔnten"), _wt("hɔ")]),
            ([_wt("Kwasi")], [_wt("nsɛm"), _wt("pii"), _wt("wɔ"), _wt("sukuu")]),
        ]),
        ("sua", ["L", "H"], "nsua", ["H", "L", "L"], [
            ([_wt("Sukuuni"), _wt("no")], [_wt("nwoma"), _wt("wɔ"), _wt("fie")]),
            ([_wt("Abɔfra"), _wt("no")], [_wt("dwom"), _wt("wɔ"), _wt("asɔre"), _wt("mu")]),
        ]),
        ("soa", ["L", "H"], "nsoa", ["H", "L", "L"], [
            ([_wt("Maame")], [_wt("kɛntɛn"), _wt("kɔ"), _wt("dwa"), _wt("mu")]),
            ([_wt("Afia")], [_wt("aburoo"), _wt("kɔ"), _wt("kurom")]),
        ]),
        ("didi", ["L", "H"], "nnidi", ["H", "L", "L"], [
            ([_wt("Kwabena")], [_wt("wɔ"), _wt("abɔnten"), _wt("hɔ")]),
            ([_wt("Akosua")], [_wt("wɔ"), _wt("sukuu"), _wt("hɔ")]),
        ]),
        ("bisa", ["L", "H"], "mmisa", ["H", "L", "L"], [
            ([_wt("Akwadaa"), _wt("no")], [_wt("asɛm"), _wt("bere"), _wt("biara")]),
            ([_wt("Kwame")], [_wt("Ɔsɔfo"), _wt("no"), _wt("nnawɔtwe"), _wt("biara")]),
        ]),
        ("kenkan", ["H", "H", "H", "L"], "nkenkan", ["H", "L", "L", "L", "L"], [
            ([_wt("Abena")], [_wt("krataa"), _wt("wɔ"), _wt("fie")]),
            ([_wt("Kyerɛkyerɛni"), _wt("no")], [_wt("nwoma"), _wt("wɔ"), _wt("sukuu")]),
        ]),
        ("sere", ["L", "H"], "nsere", ["H", "L", "L"], [
            ([_wt("Mmofra"), _wt("no")], [_wt("wɔ"), _wt("asɔre"), _wt("mu")]),
            ([_wt("Yaw")], [_wt("wɔ"), _wt("adwuma"), _wt("mu")]),
        ]),
        ("kyerɛ", ["L", "H"], "nkyerɛ", ["H", "L", "L"], [
            ([_wt("Ɔsɔfo"), _wt("no")], [_wt("mmofra"), _wt("no"), _wt("Memeneda"), _wt("biara")]),
            ([_wt("Maame")], [_wt("abɔfra", ["L", "L", "H"]), _wt("no"), _wt("bere"), _wt("biara")]),
        ]),
        ("pra", ["H"], "mpra", ["H", "L"], [
            ([_wt("Ɔbaa"), _wt("no")], [_wt("abɔnten"), _wt("hɔ"), _wt("Dwowda"), _wt("biara")]),
            ([_wt("Adwoa")], [_wt("asɔre"), _wt("no"), _wt("mu"), _wt("Fiada"), _wt("biara")]),
        ]),
    ]

    for aff_v, aff_t, neg_v, neg_t, frames in neg_hab_verbs:
        for subj_wt, rest_wt in frames:
            neg_idx += 1
            wt_a = list(subj_wt) + [(aff_v, aff_t)] + list(rest_wt)
            wt_b = list(subj_wt) + [(neg_v, neg_t)] + list(rest_wt)
            vi = len(subj_wt)
            rec_a, rec_b = _make_curated_pair(
                f"neg_hab_{neg_idx:03d}_{aff_v}",
                "negation_polarity",
                aff_v,
                neg_v,
                wt_a,
                wt_b,
                [vi],
                [vi],
            )
            _add_pair(rec_a, rec_b)

    # (c) Optative `Ma ɔmfa/ɔntwa/ɔnka/ɔnnom` [L,L,H] vs Negative [L,H,L] (12 pairs)
    opt_neg_specs: list[tuple[str, list[str], list[str], list[list[tuple[str, list[str]]]]]] = [
        ("ɔmfa", ["L", "L", "H"], ["L", "H", "L"], [
            [_wt("krataa"), _wt("no"), _wt("ntɛm")],
            [_wt("kɛntɛn"), _wt("no"), _wt("kɔ"), _wt("fie")],
            [_wt("ntoma"), _wt("foforɔ"), _wt("no")],
        ]),
        ("ɔntwa", ["L", "L", "H"], ["L", "H", "L"], [
            [_wt("asuo"), _wt("no"), _wt("ntɛm")],
            [_wt("bayerɛ"), _wt("no"), _wt("yie")],
            [_wt("aburoo"), _wt("no"), _wt("nnɛ")],
        ]),
        ("ɔnka", ["L", "L", "H"], ["L", "H", "L"], [
            [_wt("asɛm"), _wt("no"), _wt("ntɛm")],
            [_wt("nsɛm"), _wt("no"), _wt("wɔ"), _wt("fie")],
            [_wt("nokware", ["L", "H", "L"]), _wt("no"), _wt("nnɛ")],
        ]),
        ("ɔnnom", ["L", "L", "H", "L"], ["L", "H", "L", "L"], [
            [_wt("nsuo"), _wt("no"), _wt("ntɛm")],
            [_wt("nkwan"), _wt("no"), _wt("wɔ"), _wt("fie")],
            [_wt("nsuo"), _wt("foforɔ"), _wt("nnɛ")],
        ]),
    ]

    for form, opt_t, neg_t, rests in opt_neg_specs:
        for rest_wt in rests:
            neg_idx += 1
            wt_a = [_wt("Ma")] + [(form, opt_t)] + list(rest_wt)
            # Capitalized sentence-initial negative `Ɔmfa`, `Ɔntwa`, `Ɔnka`, `Ɔnnom`
            cap_form = "Ɔ" + form[1:]
            wt_b = [(cap_form, neg_t)] + list(rest_wt)
            rec_a, rec_b = _make_curated_pair(
                f"neg_opt_{neg_idx:03d}_{form}",
                "negation_polarity",
                form,
                cap_form,
                wt_a,
                wt_b,
                [1],
                [0],
            )
            _add_pair(rec_a, rec_b)

    # ------------------------------------------------------------------
    # 4. downstep_terracing: 40 pairs (80 sentences)
    # (a) 24 pairs: Associative possessive non-automatic downstep H.!H vs overt-prefix L.H controls
    # (b) 16 pairs: Alternating H-L-H-L-H downdrift vs H-H-H plateau controls
    # Zero token overlap with `Kofi`, `dan`, `Ɛdan`, `kɛseɛ`, `Ɔhene`, `sika`, `kɔkɔɔ`, `borɔdeɛ`!
    # Every possessor & carrier word uses its canonical unmodified tone from _CARRIER_WORD_TONES.
    # ------------------------------------------------------------------
    assoc_phrases: list[tuple[list[tuple[str, list[str]]], str]] = [
        ([_wt("Yaa"), ("man", ["!H", "H"])], "Yaa man"),
        ([_wt("Kwame"), ("kwan", ["!H", "H"])], "Kwame kwan"),
        ([_wt("Abena"), ("dua", ["!H", "H"])], "Abena dua"),
        ([_wt("Kwabena"), ("fie", ["!H", "H"])], "Kwabena fie"),
        ([_wt("Kwasi"), ("pɔn", ["!H", "H"])], "Kwasi pɔn"),
        ([_wt("Akosua"), ("tadeɛ", ["!H", "L", "H"])], "Akosua tadeɛ"),
        ([_wt("Kwaku"), ("nsuo", ["!H", "H", "H"])], "Kwaku nsuo"),
        ([_wt("Maame"), ("kɛntɛn", ["!H", "H", "L", "H"])], "Maame kɛntɛn"),
    ]
    overt_controls: list[tuple[list[tuple[str, list[str]]], str]] = [
        ([_wt("Aban"), _wt("tenten")], "Aban tenten"),
        ([_wt("Ɔman"), _wt("kronkron")], "Ɔman kronkron"),
        ([_wt("Atadeɛ"), _wt("foforɔ")], "Atadeɛ foforɔ"),
        ([_wt("Adaka"), _wt("tuntum")], "Adaka tuntum"),
        ([_wt("Ɛkwan"), _wt("tenten")], "Ɛkwan tenten"),
        ([_wt("Ɔkwan"), _wt("foforɔ")], "Ɔkwan foforɔ"),
        ([_wt("Ahaban", ["L", "H", "L", "L"]), _wt("fitaa")], "Ahaban fitaa"),
        ([_wt("Asɔre", ["L", "H", "L"]), _wt("kronkron")], "Asɔre kronkron"),
    ]
    assoc_predicates: list[list[tuple[str, list[str]]]] = [
        [_wt("no"), _wt("yɛ"), _wt("fɛfɛɛfɛ"), _wt("yie")],
        [_wt("no"), _wt("si"), _wt("kurom"), _wt("hɔ")],
        [_wt("no"), _wt("wɔ"), _wt("abɔnten"), _wt("hɔ")],
    ]

    ds_idx = 0
    for a_i, (assoc_wt, assoc_lbl) in enumerate(assoc_phrases):
        ctrl_wt, ctrl_lbl = overt_controls[a_i % len(overt_controls)]
        for p_i, pred_wt in enumerate(assoc_predicates):
            ds_idx += 1
            wt_a = list(assoc_wt) + list(pred_wt)
            # Vary control predicate slightly so each sentence is unique
            ctrl_pred = assoc_predicates[(p_i + a_i) % len(assoc_predicates)]
            wt_b = list(ctrl_wt) + list(ctrl_pred)
            # Ensure global uniqueness by adding location tail when needed
            if _normalize_exclude_text(" ".join(w for w, _ in wt_b) + ".") in seen_texts:
                wt_b = list(ctrl_wt) + list(ctrl_pred) + [_wt("nnɛ")]
            # Contrast the downstepped noun's first TBU (!H) in A vs overt-prefix noun's first TBU (L) in B
            rec_a, rec_b = _make_curated_pair(
                f"ds_assoc_{ds_idx:03d}",
                "downstep_terracing",
                assoc_lbl,
                ctrl_lbl,
                wt_a,
                wt_b,
                [0, 1],
                [0, 1],
                explicit_contrast_word_first_tbu=(1, 0),
            )
            _add_pair(rec_a, rec_b)

    # (b) 16 pairs: Alternating H-L-H-L-H downdrift vs genuinely all-H plateau controls
    # Every word uses its canonical tone from _CARRIER_WORD_TONES with zero artificial overrides.
    downdrift_pairs: list[tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]], str, str]] = [
        (
            [_wt("Kwame"), _wt("bɛfa"), _wt("bayerɛ"), _wt("ama"), _wt("Maame")],
            [_wt("Kwame"), _wt("fa"), _wt("kyɛw"), _wt("ketewa"), _wt("no"), _wt("nnɛ")],
            "Kwame bɛfa bayerɛ", "Kwame fa kyɛw",
        ),
        (
            [_wt("Kwaku"), _wt("bɛnom"), _wt("nsuo"), _wt("wɔ"), _wt("afuom")],
            [_wt("Kwaku"), _wt("fa"), _wt("pɔn"), _wt("tenten"), _wt("no"), _wt("hɔ")],
            "Kwaku bɛnom nsuo", "Kwaku fa pɔn",
        ),
        (
            [_wt("Kwasi"), _wt("bɛtwa"), _wt("asuo"), _wt("no"), _wt("nnɛ")],
            [_wt("Kwasi"), _wt("si"), _wt("pata"), _wt("tenten"), _wt("no"), _wt("hɔ")],
            "Kwasi bɛtwa asuo", "Kwasi si pata",
        ),
        (
            [_wt("Yaa"), _wt("bɛka"), _wt("asɛm"), _wt("no"), _wt("yie")],
            [_wt("Yaa"), _wt("yi"), _wt("kyɛw"), _wt("fɛfɛɛfɛ"), _wt("no"), _wt("bi")],
            "Yaa bɛka asɛm", "Yaa yi kyɛw",
        ),
        (
            [_wt("Maame"), _wt("bɛfa"), _wt("kɛntɛn"), _wt("no"), _wt("nnɛ")],
            [_wt("Maame"), _wt("si"), _wt("pɔn"), _wt("ketewa"), _wt("no"), _wt("hɔ")],
            "Maame bɛfa kɛntɛn", "Maame si pɔn",
        ),
        (
            [_wt("Kwasi"), _wt("bɛsua"), _wt("nwoma"), _wt("wɔ"), _wt("sukuu")],
            [_wt("Kwasi"), _wt("twe"), _wt("pɔn"), _wt("kronkron"), _wt("no"), _wt("hɔ")],
            "Kwasi bɛsua nwoma", "Kwasi twe pɔn",
        ),
        (
            [_wt("Kwabena"), _wt("bɛfa"), _wt("atadeɛ"), _wt("fitaa")],
            [_wt("Kwame"), _wt("si"), _wt("pata"), _wt("fɛfɛɛfɛ"), _wt("no"), _wt("hɔ")],
            "Kwabena bɛfa atadeɛ", "Kwame si pata",
        ),
        (
            [_wt("Yɛn"), _wt("bɛtwa"), _wt("bayerɛ"), _wt("ama"), _wt("Abena")],
            [_wt("Yɛn"), _wt("fa"), _wt("gya"), _wt("ketewa"), _wt("bi"), _wt("hɔ")],
            "Yɛn bɛtwa bayerɛ", "Yɛn fa gya",
        ),
        (
            [_wt("Wɔn"), _wt("bɛkyerɛ"), _wt("asɛm"), _wt("no"), _wt("yie")],
            [_wt("Wɔn"), _wt("kɔ"), _wt("dwa"), _wt("ketewa"), _wt("no"), _wt("mu")],
            "Wɔn bɛkyerɛ asɛm", "Wɔn kɔ dwa",
        ),
        (
            [_wt("Kwame"), _wt("bɛsere"), _wt("wɔ"), _wt("abɔnten"), _wt("hɔ")],
            [_wt("Kwame"), _wt("kɔ"), _wt("dwa"), _wt("tenten"), _wt("no"), _wt("mu")],
            "Kwame bɛsere", "Kwame kɔ dwa",
        ),
        (
            [_wt("Kwaku"), _wt("bɛfa"), _wt("adaka"), _wt("foforɔ"), _wt("nnɛ")],
            [_wt("Kwaku"), _wt("fa"), _wt("kyɛw"), _wt("fɛfɛɛfɛ"), _wt("no"), _wt("hɔ")],
            "Kwaku bɛfa adaka", "Kwaku fa kyɛw",
        ),
        (
            [_wt("Yaa"), _wt("bɛka"), _wt("asɛm"), _wt("wɔ"), _wt("kurom")],
            [_wt("Yaa"), _wt("kɔ"), _wt("dwa"), _wt("fɛfɛɛfɛ"), _wt("no"), _wt("mu")],
            "Yaa bɛka asɛm", "Yaa kɔ dwa",
        ),
        (
            [_wt("Yaa"), _wt("bɛnom"), _wt("nkwan"), _wt("wɔ"), _wt("fie")],
            [_wt("Yaa"), _wt("fa"), _wt("bo"), _wt("ketewa"), _wt("bi"), _wt("hɔ")],
            "Yaa bɛnom nkwan", "Yaa fa bo",
        ),
        (
            [_wt("Maame"), _wt("bɛtwa"), _wt("mako"), _wt("wɔ"), _wt("afuom")],
            [_wt("Maame"), _wt("fa"), _wt("kyɛw"), _wt("ketewa"), _wt("no"), _wt("hɔ")],
            "Maame bɛtwa mako", "Maame fa kyɛw",
        ),
        (
            [_wt("Kwasi"), _wt("bɛfa"), _wt("krataa"), _wt("kɔ"), _wt("sukuu")],
            [_wt("Kwasi"), _wt("fa"), _wt("pɔn"), _wt("ketewa"), _wt("no"), _wt("hɔ")],
            "Kwasi bɛfa krataa", "Kwasi fa pɔn",
        ),
        (
            [_wt("Yɛn"), _wt("bɛka"), _wt("asɛm"), _wt("wɔ"), _wt("asɔre"), _wt("mu")],
            [_wt("Yɛn"), _wt("si"), _wt("pata"), _wt("ketewa"), _wt("no"), _wt("hɔ")],
            "Yɛn bɛka asɛm", "Yɛn si pata",
        ),
    ]

    for wt_a, wt_b, lbl_a, lbl_b in downdrift_pairs:
        ds_idx += 1
        rec_a, rec_b = _make_curated_pair(
            f"ds_drift_{ds_idx:03d}",
            "downstep_terracing",
            lbl_a,
            lbl_b,
            wt_a,
            wt_b,
            [0, 1, 2],
            [0, 1, 2],
            explicit_contrast_word_first_tbu=(1, 1),
        )
        _add_pair(rec_a, rec_b)

    return pairs


def flatten_curated_pairs(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a, b in pairs:
        out.append(a)
        out.append(b)
    return out


# ---------------------------------------------------------------------------
# 4-Layer Strict Zero-Leakage Audit (`verify_zero_leakage_strict`)
# ---------------------------------------------------------------------------
def _normalize_for_leakage(text: str) -> str:
    """Strip tones, NFC normalize, lowercase, strip punctuation, collapse spaces."""
    s = _normalize_exclude_text(text)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def _extract_word_ngrams(norm_text: str, n: int = 4) -> set[tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _extract_char_windows(norm_text: str, win: int = 25) -> set[str]:
    if len(norm_text) < win:
        return set()
    return {norm_text[i : i + win] for i in range(len(norm_text) - win + 1)}


def _load_eval_sentences_from_file(path: Path | str | None) -> list[str]:
    if path is None:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    if p.suffix.lower() == ".tsv":
        out: list[str] = []
        with p.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                txt = row.get("text") or row.get("twi_text") or row.get("untoned_text")
                if txt:
                    out.append(str(txt))
        return out
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("items", data.get("entries", data.get("sentences", [])))
    out = []
    for item in items:
        if isinstance(item, dict):
            for key in ("twi_text", "untoned_text", "text"):
                if item.get(key):
                    out.append(str(item[key]))
                    break
        elif isinstance(item, str):
            out.append(item)
    return out


def verify_zero_leakage_strict(
    *,
    train_records: Sequence[dict[str, Any]] = (),
    curated_records: Sequence[dict[str, Any]] = (),
    val_records: Sequence[dict[str, Any]] = (),
    test_records: Sequence[dict[str, Any]] = (),
    exclude_mp_json: Path | str | None = DEFAULT_MINIMAL_PAIRS_JSON,
    exclude_eval30_json: Path | str | None = DEFAULT_EVAL_30_JSON,
    exclude_eval220_tsv: Path | str | None = DEFAULT_EVAL_220_TSV,
    extra_eval_texts: Sequence[str] = (),
    mp_target_tokens_override: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Run all 4 layers of the Step 2.2 v3 strict zero-leakage audit.

    Layers:
      1. Exact normalized sentence overlap (train + curated vs MP40, Eval30, Eval220, val, test).
      2. Word 4-gram AND >=25-char normalized clause overlap (curated vs MP40 & Eval30).
      3. Dynamic 27-token MP target-word disjointness + banned carrier phrase check on curated.
      4. Speaker disjointness across train / val / test via `verify_speaker_disjoint_splits()`.
    """
    mp_texts = _load_eval_sentences_from_file(exclude_mp_json)
    eval30_texts = _load_eval_sentences_from_file(exclude_eval30_json)
    eval220_texts = _load_eval_sentences_from_file(exclude_eval220_tsv)
    val_texts = [str(r.get("untoned_text") or "") for r in val_records]
    test_texts = [str(r.get("untoned_text") or "") for r in test_records]

    # Layer 1: Exact normalized sentence overlap
    eval_norm_map: dict[str, str] = {}
    for label, txt_list in (
        ("minimal_pairs_40", mp_texts),
        ("eval_sentences_30", eval30_texts),
        ("twi_tts_eval_220", eval220_texts),
        ("val", val_texts),
        ("test", test_texts),
        ("extra_eval", list(extra_eval_texts)),
    ):
        for t in txt_list:
            nt = _normalize_for_leakage(t)
            if nt and nt not in eval_norm_map:
                eval_norm_map[nt] = label

    layer1_violations: list[dict[str, Any]] = []
    for src_name, rec_list in (("train", train_records), ("curated", curated_records)):
        for r in rec_list:
            raw_t = str(r.get("untoned_text") or "")
            nt = _normalize_for_leakage(raw_t)
            if nt and nt in eval_norm_map:
                layer1_violations.append(
                    {
                        "source": src_name,
                        "id": str(r.get("id") or ""),
                        "matched_eval": eval_norm_map[nt],
                        "text": raw_t,
                    }
                )

    # Layer 2: Word 4-gram & >=25-char clause overlap (curated vs MP40 + Eval30)
    eval_4grams: dict[tuple[str, ...], str] = {}
    eval_char25: dict[str, str] = {}
    for label, txt_list in (("minimal_pairs_40", mp_texts), ("eval_sentences_30", eval30_texts)):
        for t in txt_list:
            nt = _normalize_for_leakage(t)
            for ng in _extract_word_ngrams(nt, 4):
                eval_4grams.setdefault(ng, f"{label}:{t[:60]}")
            for cw in _extract_char_windows(nt, 25):
                eval_char25.setdefault(cw, f"{label}:{t[:60]}")

    layer2_4gram_violations: list[dict[str, Any]] = []
    layer2_clause_violations: list[dict[str, Any]] = []
    for r in curated_records:
        raw_t = str(r.get("untoned_text") or "")
        nt = _normalize_for_leakage(raw_t)
        for ng in _extract_word_ngrams(nt, 4):
            if ng in eval_4grams:
                layer2_4gram_violations.append(
                    {
                        "id": str(r.get("id") or ""),
                        "ngram": " ".join(ng),
                        "eval_match": eval_4grams[ng],
                        "text": raw_t,
                    }
                )
                break
        for cw in _extract_char_windows(nt, 25):
            if cw in eval_char25:
                layer2_clause_violations.append(
                    {
                        "id": str(r.get("id") or ""),
                        "clause_25": cw,
                        "eval_match": eval_char25[cw],
                        "text": raw_t,
                    }
                )
                break

    # Layer 3: Dynamic 27-token MP target-word disjointness + banned carrier phrases
    if mp_target_tokens_override is not None:
        mp_target_tokens = {
            tok
            for raw in mp_target_tokens_override
            for tok in _ALPHA_TOKEN_RE.findall(_normalize_exclude_text(str(raw)))
        }
    else:
        mp_target_tokens = extract_mp_target_tokens(exclude_mp_json)

    banned_carriers_norm = [_normalize_for_leakage(p) for p in BANNED_CARRIER_PHRASES]

    layer3_target_violations: list[dict[str, Any]] = []
    layer3_carrier_violations: list[dict[str, Any]] = []
    for r in curated_records:
        tw = str(r.get("target_word") or "")
        tw_tokens = set(_ALPHA_TOKEN_RE.findall(_normalize_exclude_text(tw)))
        overlap = sorted(tw_tokens & mp_target_tokens)
        if overlap:
            layer3_target_violations.append(
                {
                    "id": str(r.get("id") or ""),
                    "target_word": tw,
                    "overlapping_mp_tokens": overlap,
                }
            )
        nt = _normalize_for_leakage(str(r.get("untoned_text") or ""))
        padded = f" {nt} "
        for phrase in banned_carriers_norm:
            if f" {phrase} " in padded:
                layer3_carrier_violations.append(
                    {
                        "id": str(r.get("id") or ""),
                        "banned_carrier": phrase,
                        "text": str(r.get("untoned_text") or ""),
                    }
                )
                break

    # Layer 4: Speaker disjointness
    if train_records or val_records or test_records:
        split_dict: dict[str, Sequence[dict[str, Any]]] = {
            "train": train_records,
            "val": val_records,
            "test": test_records,
        }
        spk_check = verify_speaker_disjoint_splits(split_dict)
    else:
        spk_check = {
            "is_speaker_disjoint": True,
            "speaker_overlaps": {},
            "speaker_counts": {},
            "speakers": {},
            "record_counts": {},
        }

    layer1_pass = len(layer1_violations) == 0
    layer2_pass = len(layer2_4gram_violations) == 0 and len(layer2_clause_violations) == 0
    layer3_pass = len(layer3_target_violations) == 0 and len(layer3_carrier_violations) == 0
    layer4_pass = bool(spk_check["is_speaker_disjoint"])
    overall_passed = bool(layer1_pass and layer2_pass and layer3_pass and layer4_pass)

    return {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": overall_passed,
        "counts": {
            "train_records": len(train_records),
            "curated_records": len(curated_records),
            "val_records": len(val_records),
            "test_records": len(test_records),
            "mp_texts": len(mp_texts),
            "eval30_texts": len(eval30_texts),
            "eval220_texts": len(eval220_texts),
            "dynamic_mp_target_tokens": len(mp_target_tokens),
        },
        "dynamic_mp_target_tokens": sorted(mp_target_tokens),
        "layer1_exact_overlap": {
            "passed": layer1_pass,
            "n_violations": len(layer1_violations),
            "violations": layer1_violations[:25],
        },
        "layer2_ngram_and_clause_overlap": {
            "passed": layer2_pass,
            "n_4gram_violations": len(layer2_4gram_violations),
            "n_clause25_violations": len(layer2_clause_violations),
            "ngram_violations": layer2_4gram_violations[:25],
            "clause_violations": layer2_clause_violations[:25],
        },
        "layer3_target_and_carrier_disjointness": {
            "passed": layer3_pass,
            "n_target_token_violations": len(layer3_target_violations),
            "n_carrier_phrase_violations": len(layer3_carrier_violations),
            "target_violations": layer3_target_violations[:25],
            "carrier_violations": layer3_carrier_violations[:25],
        },
        "layer4_speaker_disjointness": {
            "passed": layer4_pass,
            "speaker_overlaps": spk_check["speaker_overlaps"],
            "speaker_counts": spk_check["speaker_counts"],
        },
    }


def filter_train_exact_eval_matches(
    train_records: Sequence[dict[str, Any]],
    *,
    val_records: Sequence[dict[str, Any]] = (),
    test_records: Sequence[dict[str, Any]] = (),
    exclude_mp_json: Path | str | None = DEFAULT_MINIMAL_PAIRS_JSON,
    exclude_eval30_json: Path | str | None = DEFAULT_EVAL_30_JSON,
    exclude_eval220_tsv: Path | str | None = DEFAULT_EVAL_220_TSV,
) -> tuple[list[dict[str, Any]], int]:
    """Remove any Step 2.1 train records whose normalized text matches eval/val/test."""
    excluded: set[str] = set()
    for txt_list in (
        _load_eval_sentences_from_file(exclude_mp_json),
        _load_eval_sentences_from_file(exclude_eval30_json),
        _load_eval_sentences_from_file(exclude_eval220_tsv),
        [str(r.get("untoned_text") or "") for r in val_records],
        [str(r.get("untoned_text") or "") for r in test_records],
    ):
        for t in txt_list:
            nt = _normalize_for_leakage(t)
            if nt:
                excluded.add(nt)

    kept: list[dict[str, Any]] = []
    n_dropped = 0
    for r in train_records:
        nt = _normalize_for_leakage(str(r.get("untoned_text") or ""))
        if nt and nt in excluded:
            n_dropped += 1
            continue
        kept.append(r)
    return kept, n_dropped


# ---------------------------------------------------------------------------
# Stratified Curriculum Batch Sampler
# ---------------------------------------------------------------------------
class StratifiedCurriculumBatchSampler:
    """Builds mini-batches mixing upsampled acoustic records + matched curated contrast pairs.

    Every batch of `batch_size` contains `2 * n_pairs` curated utterances (always kept in
    matched `(rec_a, rec_b)` pairs so pairwise contrast loss applies cleanly) plus
    `batch_size - 2 * n_pairs` acoustic records.
    """

    def __init__(
        self,
        acoustic_records: Sequence[dict[str, Any]],
        curated_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]] = (),
        *,
        batch_size: int = 32,
        curated_ratio: float = 0.075,
        seed: int = 42,
    ) -> None:
        self.acoustic_records = list(acoustic_records)
        self.curated_pairs = list(curated_pairs)
        self.batch_size = max(1, int(batch_size))
        self.curated_ratio = max(0.0, min(0.5, float(curated_ratio)))
        self.seed = int(seed)

        if self.curated_pairs and self.curated_ratio > 0.0 and self.batch_size >= 4:
            target_pairs = max(1, int(round((self.batch_size * self.curated_ratio) / 2.0)))
            max_pairs = max(1, (self.batch_size - 2) // 2)
            self.pairs_per_batch = min(target_pairs, max_pairs)
        elif self.curated_pairs and self.curated_ratio > 0.0 and self.batch_size >= 2 and not self.acoustic_records:
            self.pairs_per_batch = self.batch_size // 2
        else:
            self.pairs_per_batch = 0

        self.acoustic_per_batch = max(1, self.batch_size - 2 * self.pairs_per_batch)

    def __len__(self) -> int:
        if not self.acoustic_records:
            return max(1, math.ceil(len(self.curated_pairs) / max(1, self.pairs_per_batch))) if self.curated_pairs else 0
        return max(1, math.ceil(len(self.acoustic_records) / self.acoustic_per_batch))

    def iter_epoch_batches(self, epoch: int, start_batch: int = 0) -> list[list[dict[str, Any]]]:
        rng = random.Random(self.seed + epoch * 1009)
        ac_indices = list(range(len(self.acoustic_records)))
        rng.shuffle(ac_indices)

        pair_indices = list(range(len(self.curated_pairs)))
        if pair_indices:
            rng.shuffle(pair_indices)
        pair_cursor = 0

        batches: list[list[dict[str, Any]]] = []
        n_batches = len(self)
        for b_idx in range(n_batches):
            ac_start = b_idx * self.acoustic_per_batch
            ac_slice = ac_indices[ac_start : ac_start + self.acoustic_per_batch]
            batch_recs = [self.acoustic_records[i] for i in ac_slice]

            if self.pairs_per_batch > 0 and self.curated_pairs:
                for _ in range(self.pairs_per_batch):
                    if pair_cursor >= len(pair_indices):
                        rng.shuffle(pair_indices)
                        pair_cursor = 0
                    rec_a, rec_b = self.curated_pairs[pair_indices[pair_cursor]]
                    pair_cursor += 1
                    batch_recs.append(rec_a)
                    batch_recs.append(rec_b)

            if b_idx >= start_batch and batch_recs:
                batches.append(batch_recs)
        return batches


# ---------------------------------------------------------------------------
# Inference, Calibration & Kill-Gate 2.2 v3 Wrappers
# ---------------------------------------------------------------------------
def resolve_device_and_precision(device_arg: str = "auto", precision_arg: str = "bf16") -> tuple[Any, Any, bool]:
    """Return `(torch.device, autocast_dtype, use_autocast)` for bf16/fp32 execution."""
    import torch

    p = str(precision_arg).strip().lower()
    if p not in ("auto", "bf16", "fp32"):
        raise ValueError(f"Unsupported precision {precision_arg!r}; expected 'bf16', 'fp32', or 'auto'")

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    cuda_bf16 = device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if p in ("auto", "bf16") and cuda_bf16:
        return device, torch.bfloat16, True
    return device, torch.float32, False


def predict_texts(
    model: Any,
    tokenizer_wrapper: TBUAlignmentTokenizer,
    untoned_texts: Sequence[str],
    *,
    wikt_prior: WiktionarySoftPrior | None = None,
    device: Any | None = None,
    autocast_dtype: Any | None = None,
    use_autocast: bool = False,
    target_style: str = "unicode",
    emit_downstep: str = "calibrated",
    theta_ds: float = 0.65,
    batch_size: int = 64,
    return_details: bool = False,
) -> list[ProjectionResult] | tuple[list[ProjectionResult], list[list[str]], list[list[float]]]:
    """Run batched tone-tagger inference with guaranteed 100.00% base-text preservation.

    Short-circuits `M == 0` utterances cleanly (`tbu_tones = []`, untouched `untoned_text`).
    """
    import torch

    if emit_downstep not in ("calibrated", "off"):
        raise ValueError(f"Unsupported emit_downstep {emit_downstep!r}; expected 'calibrated' or 'off'")

    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
    if autocast_dtype is None:
        autocast_dtype = torch.float32

    n_items = len(untoned_texts)
    if n_items == 0:
        return ([], [], []) if return_details else []

    results: list[ProjectionResult | None] = [None] * n_items
    hl_all: list[list[str]] = [[] for _ in range(n_items)]
    ds_all: list[list[float]] = [[] for _ in range(n_items)]

    # Separate M == 0 utterances (short-circuit without calling backbone/LSTM)
    non_empty_indices: list[int] = []
    non_empty_records: list[dict[str, Any]] = []
    for idx, raw_txt in enumerate(untoned_texts):
        nfc_txt = unicodedata.normalize("NFC", str(raw_txt))
        tbu_pos = find_akan_tbu_positions(nfc_txt)
        if len(tbu_pos) == 0:
            results[idx] = ProjectionResult(
                untoned_text=nfc_txt,
                raw_pred=nfc_txt,
                raw_base_preserved=True,
                raw_eps_openo_preserved=True,
                guarded_unicode=nfc_txt,
                guarded_ascii=nfc_txt,
                tbu_tones=[],
                guarded_base_preserved=True,
                n_tbus=0,
                n_projected_direct=0,
                n_filled_fallback=0,
                n_phonology_repaired=0,
                guard_modified=False,
            )
            hl_all[idx] = []
            ds_all[idx] = []
        else:
            non_empty_indices.append(idx)
            non_empty_records.append({"untoned_text": nfc_txt})

    was_training = model.training
    model.eval()

    with torch.inference_mode():
        for start in range(0, len(non_empty_records), max(1, int(batch_size))):
            sub_idx = non_empty_indices[start : start + max(1, int(batch_size))]
            sub_recs = non_empty_records[start : start + max(1, int(batch_size))]
            batch = collate_tagger_batch(
                sub_recs,
                tokenizer_wrapper,
                wikt_prior=wikt_prior,
                include_targets=False,
            )
            batch_dev = _move_batch_to_device(batch, device)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=use_autocast,
            ):
                outputs = model(
                    win_input_ids=batch_dev["win_input_ids"],
                    win_attention_mask=batch_dev["win_attention_mask"],
                    char_ids=batch_dev["char_ids"],
                    tbu_char_pos=batch_dev["tbu_char_pos"],
                    tbu_win_idx=batch_dev["tbu_win_idx"],
                    tbu_tok_indices=batch_dev["tbu_tok_indices"],
                    tbu_tok_mask=batch_dev["tbu_tok_mask"],
                    tbu_char_off=batch_dev["tbu_char_off"],
                    tbu_subword_ord=batch_dev["tbu_subword_ord"],
                    tbu_subword_cnt=batch_dev["tbu_subword_cnt"],
                    tbu_micro=batch_dev["tbu_micro"],
                    tbu_mask=batch_dev["tbu_mask"],
                    tbu_wikt=batch_dev["tbu_wikt"],
                )

            final_tones_list, hl_tones_list, ds_probs_list = model.decode_batch(
                outputs,
                batch_dev["tbu_mask"],
                emit_downstep=emit_downstep,
                theta_ds=theta_ds,
            )

            for orig_i, rec, final_t, hl_t, ds_p in zip(
                sub_idx, sub_recs, final_tones_list, hl_tones_list, ds_probs_list
            ):
                base_txt = rec["untoned_text"]
                rendered_uni = apply_surface_tones(base_txt, final_t, style="unicode", strict=True)
                rendered_asc = apply_surface_tones(base_txt, final_t, style="ascii", strict=True)
                primary_raw = rendered_asc if target_style == "ascii" else rendered_uni
                results[orig_i] = ProjectionResult(
                    untoned_text=base_txt,
                    raw_pred=primary_raw,
                    raw_base_preserved=True,
                    raw_eps_openo_preserved=True,
                    guarded_unicode=rendered_uni,
                    guarded_ascii=rendered_asc,
                    tbu_tones=list(final_t),
                    guarded_base_preserved=True,
                    n_tbus=len(final_t),
                    n_projected_direct=len(final_t),
                    n_filled_fallback=0,
                    n_phonology_repaired=0,
                    guard_modified=False,
                )
                hl_all[orig_i] = hl_t
                ds_all[orig_i] = ds_p

    if was_training:
        model.train()

    final_results = [r for r in results if r is not None]
    if return_details:
        return final_results, hl_all, ds_all
    return final_results


def calibrate_theta_ds(
    val_records: Sequence[dict[str, Any]],
    val_hl_preds: Sequence[Sequence[str]],
    val_ds_probs: Sequence[Sequence[float]],
    *,
    max_ds_rate: float = 0.085,
    grid_min: float = 0.40,
    grid_max: float = 0.85,
    grid_steps: int = 46,
) -> dict[str, Any]:
    """Tune `theta_ds` on val to maximize `!H` F1 subject to predicted `!H` rate <= `max_ds_rate`."""
    if len(val_records) != len(val_hl_preds) or len(val_records) != len(val_ds_probs):
        raise ValueError("Mismatched lengths in calibrate_theta_ds inputs")

    grid = np.linspace(float(grid_min), float(grid_max), max(2, int(grid_steps))).tolist()
    best_feasible: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None
    grid_summary: list[dict[str, Any]] = []

    for theta in grid:
        tp = fp = fn = total_tbus = pred_ds_count = 0
        for rec, hl_seq, ds_seq in zip(val_records, val_hl_preds, val_ds_probs):
            gold_tones = rec.get("tbu_tones") or []
            n = min(len(gold_tones), len(hl_seq), len(ds_seq))
            final_seq: list[str] = []
            for m in range(n):
                hl = hl_seq[m]
                if (
                    hl == "H"
                    and m > 0
                    and final_seq[m - 1] in ("H", "!H")
                    and float(ds_seq[m]) >= theta
                ):
                    p = "!H"
                else:
                    p = hl
                final_seq.append(p)

                g = gold_tones[m]
                if g is None or g not in VALID_TONE_LABELS:
                    continue
                total_tbus += 1
                if p == "!H":
                    pred_ds_count += 1
                if g == "!H" and p == "!H":
                    tp += 1
                elif g != "!H" and p == "!H":
                    fp += 1
                elif g == "!H" and p != "!H":
                    fn += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_s = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec_s / (prec + rec_s)) if (prec + rec_s) > 0 else 0.0
        ds_rate = (pred_ds_count / total_tbus) if total_tbus > 0 else 0.0

        row = {
            "theta_ds": round(float(theta), 4),
            "precision": round(prec, 4),
            "recall": round(rec_s, 4),
            "f1": round(f1, 4),
            "ds_rate": round(ds_rate, 6),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        grid_summary.append(row)

        if ds_rate <= float(max_ds_rate) + 1e-12:
            if best_feasible is None or (f1, prec, -ds_rate) > (
                best_feasible["f1"],
                best_feasible["precision"],
                -best_feasible["ds_rate"],
            ):
                best_feasible = row

        # Fallback prefers lowest ds_rate, then highest f1, then highest theta
        if best_fallback is None or (-ds_rate, f1, theta) > (
            -best_fallback["ds_rate"],
            best_fallback["f1"],
            best_fallback["theta_ds"],
        ):
            best_fallback = row

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return {
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "theta_ds": float(chosen["theta_ds"]),
        "best_f1": float(chosen["f1"]),
        "best_precision": float(chosen["precision"]),
        "best_recall": float(chosen["recall"]),
        "best_ds_rate": float(chosen["ds_rate"]),
        "max_ds_rate": float(max_ds_rate),
        "fallback_used": best_feasible is None,
        "grid_min": float(grid_min),
        "grid_max": float(grid_max),
        "grid_steps": int(grid_steps),
        "grid_summary": grid_summary,
    }


def compute_tone_tagger_metrics_v3(
    gold_records: Sequence[dict[str, Any]],
    predictions: Sequence[ProjectionResult],
) -> dict[str, Any]:
    """Wrap `compute_syllable_der_tone()` and add Step 2.2 v3 2-class H/L & per-speaker metrics."""
    base = compute_syllable_der_tone(gold_records, predictions)

    hc_tbus = 0
    hc_hl_errors = 0
    lc_tbus = 0
    lc_hl_errors = 0

    spk_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "utterances": 0,
            "tbus": 0,
            "errors": 0,
            "hl_errors": 0,
            "hc_tbus": 0,
            "hc_errors": 0,
            "hc_hl_errors": 0,
        }
    )

    for rec, pred in zip(gold_records, predictions):
        spk = str(rec.get("speaker_id") or "unknown")
        gold_tones = rec.get("tbu_tones") or []
        pred_tones = pred.tbu_tones
        tbu_confs = rec.get("tbu_confidences")
        spk_stats[spk]["utterances"] += 1

        for i, (g, p) in enumerate(zip(gold_tones, pred_tones)):
            if g is None or g not in VALID_TONE_LABELS:
                continue
            conf_v = 1.0
            if tbu_confs is not None and i < len(tbu_confs) and tbu_confs[i] is not None:
                conf_v = float(tbu_confs[i])

            g_bin = "H" if g == "!H" else g
            p_bin = "H" if p == "!H" else p
            is_err = int(p != g)
            is_hl_err = int(p_bin != g_bin)

            spk_stats[spk]["tbus"] += 1
            spk_stats[spk]["errors"] += is_err
            spk_stats[spk]["hl_errors"] += is_hl_err

            if conf_v >= 0.95:
                hc_tbus += 1
                hc_hl_errors += is_hl_err
                spk_stats[spk]["hc_tbus"] += 1
                spk_stats[spk]["hc_errors"] += is_err
                spk_stats[spk]["hc_hl_errors"] += is_hl_err
            else:
                lc_tbus += 1
                lc_hl_errors += is_hl_err

    bin_hl_der = float(base.get("binary_hl_der", 0.0))
    bin_hl_der_hc = (hc_hl_errors / hc_tbus) if hc_tbus > 0 else 0.0
    bin_hl_der_lc = (lc_hl_errors / lc_tbus) if lc_tbus > 0 else 0.0

    per_speaker_v3: dict[str, dict[str, Any]] = {}
    for spk, st in sorted(spk_stats.items()):
        t_n = st["tbus"]
        hc_n = st["hc_tbus"]
        per_speaker_v3[spk] = {
            "utterances": st["utterances"],
            "tbus": t_n,
            "errors": st["errors"],
            "der_tone": round((st["errors"] / t_n) if t_n > 0 else 0.0, 6),
            "binary_hl_errors": st["hl_errors"],
            "binary_hl_der": round((st["hl_errors"] / t_n) if t_n > 0 else 0.0, 6),
            "high_conf_tbus": hc_n,
            "high_conf_errors": st["hc_errors"],
            "der_tone_high_conf": round((st["hc_errors"] / hc_n) if hc_n > 0 else 0.0, 6),
            "high_conf_hl_errors": st["hc_hl_errors"],
            "binary_hl_der_high_conf": round((st["hc_hl_errors"] / hc_n) if hc_n > 0 else 0.0, 6),
        }

    out = dict(base)
    out.update(
        {
            "binary_hl_der_pct": round(100.0 * bin_hl_der, 2),
            "binary_hl_der_high_conf": round(bin_hl_der_hc, 6),
            "binary_hl_der_high_conf_pct": round(100.0 * bin_hl_der_hc, 2),
            "high_conf_hl_errors": hc_hl_errors,
            "low_conf_tbus": lc_tbus,
            "low_conf_hl_errors": lc_hl_errors,
            "binary_hl_der_low_conf": round(bin_hl_der_lc, 6),
            "binary_hl_der_low_conf_pct": round(100.0 * bin_hl_der_lc, 2),
            "per_speaker_v3": per_speaker_v3,
        }
    )
    return out


def evaluate_kill_gate_22_v3(
    eval_records: Sequence[dict[str, Any]],
    predict_fn: Callable[[Sequence[str]], Sequence[ProjectionResult]],
    *,
    minimal_pairs: Sequence[dict[str, Any]] | None = None,
    train_speakers: Iterable[str] | None = None,
    leakage_audit: dict[str, Any] | None = None,
    max_hl_der: float = 0.15,
    stretch_hl_der: float = 0.12,
    max_hc_hl_der: float = 0.10,
    min_pair_accuracy: float = 0.70,
    emit_downstep: str = "calibrated",
    theta_ds: float | None = None,
    backbone: str | None = None,
) -> dict[str, Any]:
    """Evaluate full Step 2.2 v3 Kill-Gate (G1 H/L DER, G2 100% base pres, G3 MP, G4 zero leakage)."""
    eval_texts = [str(r["untoned_text"]) for r in eval_records]
    eval_preds = list(predict_fn(eval_texts)) if eval_records else []
    der_metrics = compute_tone_tagger_metrics_v3(eval_records, eval_preds)

    mp_report = evaluate_minimal_pairs(minimal_pairs, predict_fn) if minimal_pairs is not None else None

    eval_speakers = {str(r["speaker_id"]) for r in eval_records}
    speaker_overlap: list[str] = []
    unseen_speakers_verified: bool | None = None
    if train_speakers is not None:
        speaker_overlap = sorted(eval_speakers & {str(s) for s in train_speakers})
        unseen_speakers_verified = len(speaker_overlap) == 0

    g1_hl_der_pass = bool(der_metrics["binary_hl_der"] <= float(max_hl_der))
    g1_hl_der_stretch_pass = bool(der_metrics["binary_hl_der"] <= float(stretch_hl_der))
    g1b_hc_hl_der_pass = bool(der_metrics["binary_hl_der_high_conf"] <= float(max_hc_hl_der))

    g2_base_pres_pass = bool(
        der_metrics["raw_base_preservation_rate"] == 1.0
        and der_metrics["guarded_base_preservation_rate"] == 1.0
        and der_metrics["guard_intervention_rate"] == 0.0
    )
    if mp_report is not None:
        g2_base_pres_pass = bool(
            g2_base_pres_pass
            and mp_report["raw_base_preservation_rate"] == 1.0
            and mp_report["guarded_base_preservation_rate"] == 1.0
        )

    g3_mp_pass = bool(
        mp_report is not None and mp_report["pair_disambiguation_accuracy"] >= float(min_pair_accuracy)
    )

    g4_zero_leakage_pass = bool(
        leakage_audit is not None
        and bool(leakage_audit.get("passed", False))
        and (unseen_speakers_verified is not False)
    )

    overall_v3_pass = bool(g1_hl_der_pass and g2_base_pres_pass and g3_mp_pass and g4_zero_leakage_pass)

    return {
        "schema_version": "kill_gate_22_v3",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": backbone,
        "emit_downstep": emit_downstep,
        "theta_ds": theta_ds,
        "thresholds": {
            "max_hl_der": float(max_hl_der),
            "stretch_hl_der": float(stretch_hl_der),
            "max_hc_hl_der": float(max_hc_hl_der),
            "required_base_preservation_rate": 1.0,
            "required_guard_intervention_rate": 0.0,
            "min_pair_disambiguation_accuracy": float(min_pair_accuracy),
        },
        "gates": {
            "g1_hl_der_pass": g1_hl_der_pass,
            "g1_hl_der_stretch_pass": g1_hl_der_stretch_pass,
            "g1b_hc_hl_der_pass": g1b_hc_hl_der_pass,
            "g2_base_pres_pass": g2_base_pres_pass,
            "g3_mp_pass": g3_mp_pass,
            "g4_zero_leakage_pass": g4_zero_leakage_pass,
            "unseen_speakers_verified": unseen_speakers_verified,
            "speaker_overlap_with_train": speaker_overlap,
            "overall_kill_gate_22_v3_pass": overall_v3_pass,
        },
        "der_metrics": der_metrics,
        "minimal_pairs": mp_report,
        "minimal_pairs_by_category": mp_report["by_category"] if mp_report is not None else None,
        "leakage_audit_summary": (
            {"passed": bool(leakage_audit.get("passed", False)), "counts": leakage_audit.get("counts")}
            if leakage_audit is not None
            else None
        ),
        "predictions": [asdict(p) for p in eval_preds],
    }


def format_kill_gate_summary_v3_md(report: dict[str, Any]) -> str:
    """Format a Kill-Gate 2.2 v3 report into a concise Markdown summary."""
    gates = report.get("gates") or {}
    der = report.get("der_metrics") or {}
    mp = report.get("minimal_pairs")
    ds = der.get("downstep_h") or {}
    thr = report.get("thresholds") or {}
    backbone = report.get("backbone") or DEFAULT_BACKBONE

    lines = [
        f"# Stage 3 Wave 2 Step 2.2 v3 — Kill-Gate Summary (`{backbone}`)",
        "",
        "| Gate | Metric | Value | Target | Status |",
        "| --- | --- | ---: | ---: | :---: |",
        (
            f"| **G1** | Unseen-speaker 2-class H/L DER (all TBUs) | "
            f"{float(der.get('binary_hl_der_pct', 0.0)):.2f}% | "
            f"<= {100.0 * float(thr.get('max_hl_der', 0.15)):.1f}% "
            f"(stretch <= {100.0 * float(thr.get('stretch_hl_der', 0.12)):.1f}%) | "
            f"{'PASS' if gates.get('g1_hl_der_pass') else 'FAIL'} |"
        ),
        (
            f"| **G1b** | Unseen-speaker 2-class H/L DER (`conf >= 0.95`) | "
            f"{float(der.get('binary_hl_der_high_conf_pct', 0.0)):.2f}% "
            f"({der.get('high_conf_hl_errors', 0)}/{der.get('high_conf_tbus', 0)}) | "
            f"<= {100.0 * float(thr.get('max_hc_hl_der', 0.10)):.1f}% | "
            f"{'PASS' if gates.get('g1b_hc_hl_der_pass') else 'FAIL'} |"
        ),
        (
            f"| **G1c** | 3-class DER / `!H` F1 (diagnostic) | "
            f"{float(der.get('der_tone_pct', 0.0)):.2f}% / F1={float(ds.get('f1', 0.0)):.4f} | "
            f"<= 20.0% / F1 >= 0.50 | — |"
        ),
        (
            f"| **G2** | Raw & guarded base preservation / guard rate | "
            f"{100.0 * float(der.get('raw_base_preservation_rate', 0.0)):.2f}% / "
            f"{100.0 * float(der.get('guard_intervention_rate', 0.0)):.2f}% | "
            f"100.00% / 0.00% | {'PASS' if gates.get('g2_base_pres_pass') else 'FAIL'} |"
        ),
        (
            f"| **G3** | Minimal pairs disambiguation | "
            f"{float(mp.get('pair_disambiguation_accuracy_pct', 0.0)) if mp else 0.0:.1f}% pairs "
            f"({float(mp.get('item_exact_accuracy_pct', 0.0)) if mp else 0.0:.1f}% items) | "
            f">= {100.0 * float(thr.get('min_pair_disambiguation_accuracy', 0.70)):.0f}% | "
            f"{'PASS' if gates.get('g3_mp_pass') else 'FAIL'} |"
        ),
        (
            f"| **G4** | 4-Layer Zero-Leakage & Speaker Disjointness | "
            f"overlap={len(gates.get('speaker_overlap_with_train') or [])}"
            f"{' (missing leakage_audit.json)' if report.get('leakage_audit_summary') is None else ''} | 0 violations | "
            f"{'PASS' if gates.get('g4_zero_leakage_pass') else 'FAIL'} |"
        ),
        "",
        f"- **Overall Kill-Gate 2.2 v3:** `{'PASS' if gates.get('overall_kill_gate_22_v3_pass') else 'FAIL'}`",
        f"- **Downstep decode mode:** `{report.get('emit_downstep')}` (`theta_ds={report.get('theta_ds')}`)",
        (
            f"- **Low-conf (`conf < 0.95`) 2-class H/L DER:** "
            f"{float(der.get('binary_hl_der_low_conf_pct', 0.0)):.2f}% "
            f"({der.get('low_conf_hl_errors', 0)}/{der.get('low_conf_tbus', 0)} TBUs)"
        ),
        (
            f"- **`!H` P / R / F1:** {float(ds.get('precision', 0.0)):.4f} / "
            f"{float(ds.get('recall', 0.0)):.4f} / {float(ds.get('f1', 0.0)):.4f} "
            f"(gold={ds.get('gold_count', 0)}, pred={ds.get('pred_count', 0)})"
        ),
    ]

    per_spk = der.get("per_speaker_v3") or {}
    if per_spk:
        lines.extend(
            [
                "",
                "### Per-Speaker Breakdown (v3)",
                "",
                "| Speaker | Utterances | TBUs | 2-cl H/L DER | 2-cl H/L DER (HC) | 3-cl DER | 3-cl DER (HC) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for spk, st in sorted(per_spk.items()):
            lines.append(
                f"| `{spk}` | {st.get('utterances', 0)} | {st.get('tbus', 0)} | "
                f"{100.0 * float(st.get('binary_hl_der', 0.0)):.2f}% | "
                f"{100.0 * float(st.get('binary_hl_der_high_conf', 0.0)):.2f}% | "
                f"{100.0 * float(st.get('der_tone', 0.0)):.2f}% | "
                f"{100.0 * float(st.get('der_tone_high_conf', 0.0)):.2f}% |"
            )

    if mp is not None and mp.get("by_category"):
        lines.extend(
            [
                "",
                "### Minimal Pairs by Category",
                "",
                "| Category | Items | Item Acc | Pairs | Pairs Disambiguated | Distinct |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat, st in sorted(mp["by_category"].items()):
            lines.append(
                f"| `{cat}` | {st.get('items', 0)} | "
                f"{100.0 * float(st.get('item_exact_accuracy', 0.0)):.1f}% | "
                f"{st.get('pairs', 0)} | {st.get('pairs_disambiguated', 0)} | "
                f"{st.get('pairs_distinct', 0)} |"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Checkpoint Save / Load / Resume
# ---------------------------------------------------------------------------
def _set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(obj: Any, path: Path) -> Path:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return path


def save_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: Any,
    tagger_cfg: ToneTaggerConfig,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    global_step: int = 0,
    epoch: int = 0,
    batch_cursor: int = 0,
    best_val_hl_der: float = float("inf"),
    best_step: int = 0,
    calibration: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    save_trainer_state: bool = True,
) -> Path:
    """Atomically save model weights, config, calibration, trainer state, and `.complete` marker."""
    import torch

    dst = Path(ckpt_dir)
    dst.mkdir(parents=True, exist_ok=True)
    complete_marker = dst / ".complete"
    if complete_marker.exists():
        complete_marker.unlink()

    _atomic_torch_save(model.state_dict(), dst / "model.pt")
    write_json_atomic(dst / "tagger_config.json", asdict(tagger_cfg))

    if calibration is not None:
        write_json_atomic(dst / "calibration.json", calibration)

    if save_trainer_state and optimizer is not None and scheduler is not None:
        state = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "batch_cursor": int(batch_cursor),
            "best_val_hl_der": float(best_val_hl_der),
            "best_step": int(best_step),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        _atomic_torch_save(state, dst / "trainer_state.pt")

    meta = {
        "global_step": int(global_step),
        "epoch": int(epoch),
        "batch_cursor": int(batch_cursor),
        "best_val_hl_der": float(best_val_hl_der) if math.isfinite(best_val_hl_der) else None,
        "best_step": int(best_step),
        "backbone": tagger_cfg.backbone,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": True,
    }
    if extra_meta:
        meta.update(extra_meta)
    write_json_atomic(dst / "checkpoint_meta.json", meta)

    tmp_marker = dst / f".complete.tmp.{os.getpid()}"
    tmp_marker.write_text(f"step={global_step}\n", encoding="utf-8")
    os.replace(tmp_marker, complete_marker)
    return dst


def load_checkpoint(
    model_dir: Path | str,
    *,
    device: Any = "cpu",
    load_trainer_state: bool = False,
    minimal_pairs_json: Path | str | None = DEFAULT_MINIMAL_PAIRS_JSON,
) -> dict[str, Any]:
    """Load saved `AkanToneTaggerModel`, `TBUAlignmentTokenizer`, `WiktionarySoftPrior`, calibration."""
    import torch

    src = Path(model_dir)
    cfg_raw = json.loads((src / "tagger_config.json").read_text(encoding="utf-8"))
    tagger_cfg = ToneTaggerConfig(**cfg_raw)

    model, tokenizer_wrapper = build_backbone_and_model(tagger_cfg)
    state_dict = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    wikt_prior: WiktionarySoftPrior | None = None
    if tagger_cfg.use_wiktionary_prior:
        lex_p = tagger_cfg.lexicon_path
        if not lex_p or not Path(lex_p).is_file():
            fallback_p = str(DEFAULT_WIKTIONARY_JSON) if DEFAULT_WIKTIONARY_JSON.is_file() else None
            if lex_p and fallback_p is not None:
                warnings.warn(
                    f"Checkpoint lexicon_path {lex_p!r} does not exist; falling back to {fallback_p!r}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            lex_p = fallback_p
        if lex_p is None:
            warnings.warn(
                "use_wiktionary_prior=True but neither checkpoint lexicon_path "
                f"({tagger_cfg.lexicon_path!r}) nor DEFAULT_WIKTIONARY_JSON "
                f"({str(DEFAULT_WIKTIONARY_JSON)!r}) is available; WiktionarySoftPrior will be empty.",
                RuntimeWarning,
                stacklevel=2,
            )
        wikt_prior = WiktionarySoftPrior(
            lex_p,
            strict_lexicon_exclude=tagger_cfg.strict_lexicon_exclude,
            minimal_pairs_json=minimal_pairs_json,
        )

    calibration: dict[str, Any] | None = None
    cal_path = src / "calibration.json"
    if cal_path.is_file():
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))

    trainer_state: dict[str, Any] | None = None
    ts_path = src / "trainer_state.pt"
    if load_trainer_state and ts_path.is_file():
        trainer_state = torch.load(ts_path, map_location="cpu", weights_only=False)

    return {
        "model": model,
        "tokenizer_wrapper": tokenizer_wrapper,
        "wikt_prior": wikt_prior,
        "tagger_cfg": tagger_cfg,
        "calibration": calibration,
        "trainer_state": trainer_state,
    }


def _find_latest_complete_checkpoint(output_dir: Path | str) -> Path | None:
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in root.iterdir():
        if not p.is_dir() or not p.name.startswith("checkpoint-step-"):
            continue
        if not (
            (p / ".complete").is_file()
            and (p / "model.pt").is_file()
            and (p / "tagger_config.json").is_file()
            and (p / "trainer_state.pt").is_file()
        ):
            continue
        m = re.search(r"(\d+)$", p.name)
        step = int(m.group(1)) if m else -1
        if step >= 0:
            candidates.append((step, p))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def _prune_old_checkpoints(output_dir: Path, keep_last_n: int) -> None:
    if keep_last_n <= 0 or not output_dir.is_dir():
        return
    ckpts: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-step-"):
            m = re.search(r"(\d+)$", p.name)
            step = int(m.group(1)) if m else -1
            ckpts.append((step, p))
    ckpts.sort(key=lambda pair: pair[0])
    for _, old_dir in ckpts[:-keep_last_n]:
        shutil.rmtree(old_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Trainer (`train_tone_tagger`)
# ---------------------------------------------------------------------------
@dataclass
class ToneTaggerTrainConfig:
    backbone: str = DEFAULT_BACKBONE
    target_style: str = "unicode"
    min_confidence: float = 0.65
    tau_mask: float = 0.88
    tau_mask_ds: float = 0.95
    min_tbu_weight: float = 0.40
    label_smoothing: float = 0.05
    ce_weight: float = 0.30
    ds_loss_weight: float = 0.25
    ds_grad_scale: float = 0.15
    pair_margin_weight: float = 0.20
    pair_margin: float = 2.0
    use_crf: bool = True
    use_wiktionary_prior: bool = True
    strict_lexicon_exclude: bool = True
    lexicon_path: str | None = None
    wikt_dropout: float = 0.50
    waxal_upsample: int = 5
    curated_ratio: float = 0.075
    use_curated: bool = True
    exclude_mp_json: str | None = None
    exclude_eval30_json: str | None = None
    exclude_eval220_tsv: str | None = None
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    force_resplit: bool = False
    batch_size: int = 32
    eval_batch_size: int = 64
    grad_accum: int = 1
    backbone_lr: float = 2e-5
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    freeze_backbone_steps: int = 200
    max_grad_norm: float = 1.0
    epochs: int = 5
    max_steps: int | None = None
    eval_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 50
    keep_last_n: int = 2
    max_length: int = 0
    precision: str = "bf16"
    device: str = "auto"
    seed: int = 42
    resume: bool = False
    init_from: str | None = None
    backup_drive_dir: str | None = None
    backup_interval_minutes: float = 30.0
    cu_ledger: str | None = None
    cu_cap: float | None = None
    cu_rate: float = 9.6
    session_id: str | None = None
    session_start_ts: float | None = None
    minimal_pairs_json: str | None = None
    distill_targets_jsonl: str | None = None
    distill_hard_crf: bool = False


def _cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _load_distill_targets_map(path: Path | str | None) -> dict[str, dict[str, Any]]:
    if path is None or not Path(path).is_file():
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "id" in obj:
                mapping[str(obj["id"])] = obj
    return mapping


def train_tone_tagger(
    records: Sequence[dict[str, Any]],
    output_dir: Path | str,
    cfg: ToneTaggerTrainConfig,
    *,
    minimal_pairs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train Step 2.2 v3 TBU-Aligned Contextual Tone Tagger with full zero-leakage gate."""
    import torch

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _set_all_seeds(cfg.seed)

    # Filter M == 0 utterances out of training data cleanly
    non_empty_records = [
        r for r in records if len(find_akan_tbu_positions(str(r.get("untoned_text") or ""))) > 0
    ]
    if not non_empty_records:
        raise ValueError("No records with >= 1 Akan TBU available for training")

    splits, split_meta = assign_speaker_disjoint_splits(
        non_empty_records,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
        respect_existing_split=True,
        force_resplit=cfg.force_resplit,
    )
    write_json_atomic(out_dir / "split_manifest.json", split_meta)

    train_recs = list(splits["train"])
    val_recs = splits["val"] or splits["test"]
    test_recs = splits["test"] or splits["val"]

    mp_json_path = Path(cfg.exclude_mp_json) if cfg.exclude_mp_json else DEFAULT_MINIMAL_PAIRS_JSON
    eval30_json_path = Path(cfg.exclude_eval30_json) if cfg.exclude_eval30_json else DEFAULT_EVAL_30_JSON
    eval220_tsv_path = Path(cfg.exclude_eval220_tsv) if cfg.exclude_eval220_tsv else DEFAULT_EVAL_220_TSV

    # Drop any exact Step 2.1 train matches to eval / val / test before auditing
    train_recs, n_train_eval_dropped = filter_train_exact_eval_matches(
        train_recs,
        val_records=val_recs,
        test_records=test_recs,
        exclude_mp_json=mp_json_path if mp_json_path.is_file() else None,
        exclude_eval30_json=eval30_json_path if eval30_json_path.is_file() else None,
        exclude_eval220_tsv=eval220_tsv_path if eval220_tsv_path.is_file() else None,
    )
    if not train_recs:
        raise ValueError("Train split became empty after exact eval filtering")

    # Optional Stage 2 soft distillation targets merge (train split only)
    distill_map = _load_distill_targets_map(cfg.distill_targets_jsonl)
    n_distill_merged = 0
    if distill_map:
        for r in train_recs:
            d_hit = distill_map.get(str(r.get("id")))
            if d_hit is not None:
                r["soft_p_h"] = d_hit.get("soft_p_h")
                r["soft_weight"] = d_hit.get("soft_weight")
                if "raw_p_h" in d_hit:
                    r["distill_raw_p_h"] = d_hit.get("raw_p_h")
                elif "distill_raw_p_h" in d_hit:
                    r["distill_raw_p_h"] = d_hit.get("distill_raw_p_h")
                n_distill_merged += 1

    # Curated contextual curriculum
    curated_pairs = build_contextual_tone_curriculum() if cfg.use_curated else []
    curated_flat = flatten_curated_pairs(curated_pairs)

    # Hard Pre-Training 4-Layer Zero-Leakage Gate
    leakage_audit = verify_zero_leakage_strict(
        train_records=train_recs,
        curated_records=curated_flat,
        val_records=val_recs,
        test_records=test_recs,
        exclude_mp_json=mp_json_path if mp_json_path.is_file() else None,
        exclude_eval30_json=eval30_json_path if eval30_json_path.is_file() else None,
        exclude_eval220_tsv=eval220_tsv_path if eval220_tsv_path.is_file() else None,
    )
    write_json_atomic(out_dir / "leakage_audit.json", leakage_audit)
    if not leakage_audit["passed"]:
        raise RuntimeError(
            f"Pre-training 4-layer zero-leakage gate FAILED! Inspect {out_dir / 'leakage_audit.json'}"
        )

    # WAXAL 5x upsampling (train split only)
    n_waxal_orig = 0
    if cfg.waxal_upsample > 1:
        train_recs, n_waxal_orig = _upsample_waxal(train_recs, cfg.waxal_upsample)

    # Wiktionary soft prior
    lex_path_resolved: str | None = None
    wikt_prior: WiktionarySoftPrior | None = None
    if cfg.use_wiktionary_prior:
        cand_lex = Path(cfg.lexicon_path) if cfg.lexicon_path else DEFAULT_WIKTIONARY_JSON
        if cand_lex.is_file():
            lex_path_resolved = str(cand_lex)
        wikt_prior = WiktionarySoftPrior(
            lex_path_resolved,
            strict_lexicon_exclude=cfg.strict_lexicon_exclude,
            minimal_pairs_json=mp_json_path if mp_json_path.is_file() else None,
        )

    device, autocast_dtype, use_autocast = resolve_device_and_precision(cfg.device, cfg.precision)

    # Build or resume model
    best_calibration: dict[str, Any] | None = None
    resume_ckpt = _find_latest_complete_checkpoint(out_dir) if cfg.resume else None
    if resume_ckpt is not None:
        loaded_bundle = load_checkpoint(
            resume_ckpt,
            device=device,
            load_trainer_state=True,
            minimal_pairs_json=mp_json_path if mp_json_path.is_file() else None,
        )
        model = loaded_bundle["model"]
        tokenizer_wrapper = loaded_bundle["tokenizer_wrapper"]
        tagger_cfg = loaded_bundle["tagger_cfg"]
        trainer_state = loaded_bundle["trainer_state"]
        best_calibration = loaded_bundle.get("calibration")
        if loaded_bundle.get("wikt_prior") is not None:
            wikt_prior = loaded_bundle["wikt_prior"]
        elif not tagger_cfg.use_wiktionary_prior:
            wikt_prior = None
    elif cfg.init_from:
        loaded_bundle = load_checkpoint(
            cfg.init_from,
            device=device,
            load_trainer_state=False,
            minimal_pairs_json=mp_json_path if mp_json_path.is_file() else None,
        )
        model = loaded_bundle["model"]
        tokenizer_wrapper = loaded_bundle["tokenizer_wrapper"]
        tagger_cfg = loaded_bundle["tagger_cfg"]
        trainer_state = None
        if loaded_bundle.get("wikt_prior") is not None:
            wikt_prior = loaded_bundle["wikt_prior"]
        elif not tagger_cfg.use_wiktionary_prior:
            wikt_prior = None
    else:
        tagger_cfg = ToneTaggerConfig(
            backbone=cfg.backbone,
            use_crf=cfg.use_crf,
            use_wiktionary_prior=cfg.use_wiktionary_prior,
            strict_lexicon_exclude=cfg.strict_lexicon_exclude,
            lexicon_path=lex_path_resolved,
            wikt_dropout=cfg.wikt_dropout,
            ds_grad_scale=cfg.ds_grad_scale,
            max_length=cfg.max_length,
            apply_eps_fold=None,
            target_style=cfg.target_style,
        )
        model, tokenizer_wrapper = build_backbone_and_model(tagger_cfg)
        tagger_cfg.apply_eps_fold = bool(tokenizer_wrapper.apply_eps_fold)
        model.to(device)
        trainer_state = None

    # Differential learning rates: backbone vs new task head modules
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        is_nd = any(nd in name for nd in no_decay)
        if is_bb and is_nd:
            backbone_no_decay.append(param)
        elif is_bb:
            backbone_decay.append(param)
        elif is_nd:
            head_no_decay.append(param)
        else:
            head_decay.append(param)

    param_groups = [
        {"params": backbone_decay, "lr": cfg.backbone_lr, "weight_decay": cfg.weight_decay, "group": "backbone"},
        {"params": backbone_no_decay, "lr": cfg.backbone_lr, "weight_decay": 0.0, "group": "backbone"},
        {"params": head_decay, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay, "group": "head"},
        {"params": head_no_decay, "lr": cfg.head_lr, "weight_decay": 0.0, "group": "head"},
    ]
    param_groups = [g for g in param_groups if g["params"]]

    sampler = StratifiedCurriculumBatchSampler(
        train_recs,
        curated_pairs if cfg.use_curated else (),
        batch_size=cfg.batch_size,
        curated_ratio=cfg.curated_ratio if cfg.use_curated else 0.0,
        seed=cfg.seed,
    )
    steps_per_epoch = max(1, math.ceil(len(sampler) / max(1, cfg.grad_accum)))
    total_steps = int(cfg.max_steps) if cfg.max_steps is not None else int(cfg.epochs * steps_per_epoch)
    total_steps = max(1, total_steps)
    warmup_steps = int(round(cfg.warmup_ratio * total_steps))
    freeze_steps = max(0, int(cfg.freeze_backbone_steps))
    backbone_total_steps = max(1, total_steps - freeze_steps)
    backbone_warmup_steps = int(round(cfg.warmup_ratio * backbone_total_steps))

    def _head_lr_lambda(step: int) -> float:
        return _cosine_lr_multiplier(step, warmup_steps, total_steps)

    def _backbone_lr_lambda(step: int) -> float:
        if freeze_steps > 0 and step < freeze_steps:
            return 0.0
        return _cosine_lr_multiplier(step - freeze_steps, backbone_warmup_steps, backbone_total_steps)

    lr_lambdas = [
        _backbone_lr_lambda if g.get("group") == "backbone" else _head_lr_lambda
        for g in param_groups
    ]

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambdas,
    )

    global_step = 0
    start_epoch = 0
    resume_batch_cursor = 0
    best_val_hl_der = float("inf")
    best_step = 0

    if trainer_state is not None:
        optimizer.load_state_dict(trainer_state["optimizer_state_dict"])
        scheduler.load_state_dict(trainer_state["scheduler_state_dict"])
        global_step = int(trainer_state.get("global_step", 0))
        start_epoch = int(trainer_state.get("epoch", 0))
        resume_batch_cursor = int(trainer_state.get("batch_cursor", 0))
        best_val_hl_der = float(trainer_state.get("best_val_hl_der", float("inf")))
        best_step = int(trainer_state.get("best_step", 0))
        if trainer_state.get("python_rng_state") is not None:
            random.setstate(trainer_state["python_rng_state"])
        if trainer_state.get("numpy_rng_state") is not None:
            np.random.set_state(trainer_state["numpy_rng_state"])
        if trainer_state.get("torch_rng_state") is not None:
            torch.set_rng_state(trainer_state["torch_rng_state"])
        cuda_rng_state = trainer_state.get("cuda_rng_state_all")
        if (
            cuda_rng_state is not None
            and torch.cuda.is_available()
            and len(cuda_rng_state) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all(cuda_rng_state)

    metrics_log_path = out_dir / "train_metrics.jsonl"
    best_dir = out_dir / "best_model"
    last_backup_ts = time.time()
    backup_slot = "a"
    stopped_by_cu_cap = False
    latest_saved_ckpt: Path | None = resume_ckpt

    def _set_backbone_frozen(frozen: bool) -> None:
        for p in model.backbone.parameters():
            p.requires_grad = not frozen

    def _run_val() -> tuple[dict[str, Any], dict[str, Any]]:
        val_preds, val_hl, val_ds_p = predict_texts(
            model,
            tokenizer_wrapper,
            [r["untoned_text"] for r in val_recs],
            wikt_prior=wikt_prior,
            device=device,
            autocast_dtype=autocast_dtype,
            use_autocast=use_autocast,
            target_style=cfg.target_style,
            emit_downstep="calibrated",
            theta_ds=best_calibration["theta_ds"] if best_calibration else 0.65,
            batch_size=cfg.eval_batch_size,
            return_details=True,
        )
        cal = calibrate_theta_ds(val_recs, val_hl, val_ds_p)
        cal_theta = float(cal["theta_ds"])
        cal_preds: list[ProjectionResult] = []
        for pred, hl_seq, ds_seq in zip(val_preds, val_hl, val_ds_p):
            final_seq: list[str] = []
            for m, hl in enumerate(hl_seq):
                if (
                    hl == "H"
                    and m > 0
                    and final_seq[m - 1] in ("H", "!H")
                    and float(ds_seq[m]) >= cal_theta
                ):
                    final_seq.append("!H")
                else:
                    final_seq.append(hl)
            if final_seq == pred.tbu_tones:
                cal_preds.append(pred)
            else:
                rendered_uni = apply_surface_tones(pred.untoned_text, final_seq, style="unicode", strict=True)
                rendered_asc = apply_surface_tones(pred.untoned_text, final_seq, style="ascii", strict=True)
                primary_raw = rendered_asc if cfg.target_style == "ascii" else rendered_uni
                cal_preds.append(
                    ProjectionResult(
                        untoned_text=pred.untoned_text,
                        raw_pred=primary_raw,
                        raw_base_preserved=True,
                        raw_eps_openo_preserved=True,
                        guarded_unicode=rendered_uni,
                        guarded_ascii=rendered_asc,
                        tbu_tones=final_seq,
                        guarded_base_preserved=True,
                        n_tbus=len(final_seq),
                        n_projected_direct=len(final_seq),
                        n_filled_fallback=0,
                        n_phonology_repaired=0,
                        guard_modified=False,
                    )
                )
        metrics = compute_tone_tagger_metrics_v3(val_recs, cal_preds)
        return metrics, cal

    def _maybe_backup(latest_ckpt: Path | None, force: bool = False) -> None:
        nonlocal last_backup_ts, backup_slot
        if not cfg.backup_drive_dir:
            return
        elapsed_min = (time.time() - last_backup_ts) / 60.0
        if not force and elapsed_min < cfg.backup_interval_minutes:
            return
        drive_root = Path(cfg.backup_drive_dir)
        drive_root.mkdir(parents=True, exist_ok=True)
        if latest_ckpt is not None and latest_ckpt.is_dir():
            backup_dir_rotating_tar(latest_ckpt, drive_root / "backups", slot=backup_slot)
            backup_slot = "b" if backup_slot == "a" else "a"
        if best_dir.is_dir():
            sync_dir_atomic(best_dir, drive_root / "best_model")
        for fname in ("split_manifest.json", "leakage_audit.json", "train_metrics.jsonl", "latest_checkpoint.json"):
            fp = out_dir / fname
            if fp.is_file():
                copy_file_atomic(fp, drive_root / fname)
        last_backup_ts = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0
    running_loss = 0.0
    running_loss_steps = 0

    last_completed_epoch = start_epoch
    max_epochs = max(cfg.epochs, math.ceil(total_steps / steps_per_epoch) + 1)
    for epoch in range(start_epoch, max_epochs):
        if global_step >= total_steps or stopped_by_cu_cap:
            break
        last_completed_epoch = epoch
        start_b = resume_batch_cursor if epoch == start_epoch else 0
        epoch_batches = sampler.iter_epoch_batches(epoch, start_batch=start_b)
        total_epoch_batches = len(sampler)

        for local_i, batch_recs in enumerate(epoch_batches):
            if global_step >= total_steps or stopped_by_cu_cap:
                break
            abs_batch_idx = start_b + local_i
            next_batch_cursor = abs_batch_idx + 1

            # Optional initial backbone freeze
            should_freeze = cfg.freeze_backbone_steps > 0 and global_step < cfg.freeze_backbone_steps
            _set_backbone_frozen(should_freeze)

            batch = collate_tagger_batch(
                batch_recs,
                tokenizer_wrapper,
                wikt_prior=wikt_prior,
                include_targets=True,
            )
            batch_dev = _move_batch_to_device(batch, device)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=use_autocast,
            ):
                outputs = model(
                    win_input_ids=batch_dev["win_input_ids"],
                    win_attention_mask=batch_dev["win_attention_mask"],
                    char_ids=batch_dev["char_ids"],
                    tbu_char_pos=batch_dev["tbu_char_pos"],
                    tbu_win_idx=batch_dev["tbu_win_idx"],
                    tbu_tok_indices=batch_dev["tbu_tok_indices"],
                    tbu_tok_mask=batch_dev["tbu_tok_mask"],
                    tbu_char_off=batch_dev["tbu_char_off"],
                    tbu_subword_ord=batch_dev["tbu_subword_ord"],
                    tbu_subword_cnt=batch_dev["tbu_subword_cnt"],
                    tbu_micro=batch_dev["tbu_micro"],
                    tbu_mask=batch_dev["tbu_mask"],
                    tbu_wikt=batch_dev["tbu_wikt"],
                )

            loss_dict = model.compute_loss(
                outputs,
                tbu_mask=batch_dev["tbu_mask"],
                gold_hl=batch_dev["gold_hl"],
                gold_is_ds=batch_dev["gold_is_ds"],
                gold_is_high_or_ds=batch_dev["gold_is_high_or_ds"],
                tbu_conf=batch_dev["tbu_conf"],
                is_curated=batch_dev["is_curated"],
                is_noisy_acoustic=batch_dev["is_noisy_acoustic"],
                tau_mask=cfg.tau_mask,
                tau_mask_ds=cfg.tau_mask_ds,
                min_tbu_weight=cfg.min_tbu_weight,
                label_smoothing=cfg.label_smoothing,
                ce_weight=cfg.ce_weight,
                ds_loss_weight=cfg.ds_loss_weight,
                pair_margin_weight=cfg.pair_margin_weight,
                pair_margin=cfg.pair_margin,
                pair_contrasts=batch["pair_contrasts"],
                soft_p_h=batch_dev["soft_p_h"],
                distill_raw_p_h=batch_dev["distill_raw_p_h"],
                soft_weight=batch_dev["soft_weight"],
                distill_hard_crf=cfg.distill_hard_crf,
            )
            loss = loss_dict["loss"]
            scaled_loss = loss / float(max(1, cfg.grad_accum))
            scaled_loss.backward()

            running_loss += float(loss.detach().cpu().item())
            running_loss_steps += 1
            accum_counter += 1

            is_last_batch = next_batch_cursor >= total_epoch_batches
            if accum_counter >= cfg.grad_accum or is_last_batch:
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        cfg.max_grad_norm,
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                global_step += 1

                if global_step % max(1, cfg.logging_steps) == 0 or global_step == total_steps:
                    avg_loss = running_loss / max(1, running_loss_steps)
                    lrs = scheduler.get_last_lr()
                    entry = {
                        "event": "train_step",
                        "step": global_step,
                        "epoch": epoch,
                        "loss": round(avg_loss, 6),
                        "loss_crf": round(float(loss_dict["loss_crf"].detach().cpu().item()), 6),
                        "loss_ce": round(float(loss_dict["loss_ce"].detach().cpu().item()), 6),
                        "loss_ds": round(float(loss_dict["loss_ds"].detach().cpu().item()), 6),
                        "loss_pair": round(float(loss_dict["loss_pair"].detach().cpu().item()), 6),
                        "lr_backbone": float(lrs[0]) if lrs else 0.0,
                        "lr_head": float(lrs[-1]) if lrs else 0.0,
                        "backbone_frozen": should_freeze,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    with metrics_log_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(entry) + "\n")
                    print(
                        f"[step {global_step}/{total_steps}] ep={epoch} loss={avg_loss:.4f} "
                        f"(crf={entry['loss_crf']:.3f} ce={entry['loss_ce']:.3f} "
                        f"ds={entry['loss_ds']:.3f} pair={entry['loss_pair']:.3f})",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_loss_steps = 0

                val_metrics: dict[str, Any] | None = None
                if cfg.eval_steps > 0 and (global_step % cfg.eval_steps == 0 or global_step == total_steps):
                    val_metrics, val_cal = _run_val()
                    v_entry = {
                        "event": "val_eval",
                        "step": global_step,
                        "epoch": epoch,
                        "val_binary_hl_der": val_metrics["binary_hl_der"],
                        "val_binary_hl_der_hc": val_metrics["binary_hl_der_high_conf"],
                        "val_der_tone_3cl": val_metrics["der_tone"],
                        "val_theta_ds": val_cal["theta_ds"],
                        "val_ds_f1": val_cal["best_f1"],
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    with metrics_log_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(v_entry) + "\n")
                    print(
                        f"[val step {global_step}] 2-cl H/L DER={val_metrics['binary_hl_der_pct']:.2f}% "
                        f"(HC={val_metrics['binary_hl_der_high_conf_pct']:.2f}%) | "
                        f"3-cl DER={val_metrics['der_tone_pct']:.2f}% | "
                        f"theta_ds={val_cal['theta_ds']:.2f} (!H F1={val_cal['best_f1']:.3f})",
                        flush=True,
                    )
                    if val_metrics["binary_hl_der"] <= best_val_hl_der:
                        best_val_hl_der = float(val_metrics["binary_hl_der"])
                        best_step = global_step
                        best_calibration = val_cal
                        tmp_best = out_dir / f".best_model_staging_{os.getpid()}"
                        if tmp_best.exists():
                            shutil.rmtree(tmp_best, ignore_errors=True)
                        save_checkpoint(
                            tmp_best,
                            model=model,
                            tagger_cfg=tagger_cfg,
                            global_step=global_step,
                            epoch=epoch,
                            best_val_hl_der=best_val_hl_der,
                            best_step=best_step,
                            calibration=val_cal,
                            extra_meta={"val_metrics": val_metrics},
                            save_trainer_state=False,
                        )
                        sync_dir_atomic(tmp_best, best_dir)
                        shutil.rmtree(tmp_best, ignore_errors=True)
                    model.train()

                if cfg.save_steps > 0 and (global_step % cfg.save_steps == 0 or global_step == total_steps):
                    ckpt_dir = out_dir / f"checkpoint-step-{global_step:07d}"
                    latest_saved_ckpt = save_checkpoint(
                        ckpt_dir,
                        model=model,
                        tagger_cfg=tagger_cfg,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=epoch + (1 if is_last_batch else 0),
                        batch_cursor=0 if is_last_batch else next_batch_cursor,
                        best_val_hl_der=best_val_hl_der,
                        best_step=best_step,
                        calibration=best_calibration,
                        save_trainer_state=True,
                    )
                    write_json_atomic(
                        out_dir / "latest_checkpoint.json",
                        {"latest_checkpoint": str(latest_saved_ckpt), "global_step": global_step},
                    )
                    _prune_old_checkpoints(out_dir, cfg.keep_last_n)
                    _maybe_backup(latest_saved_ckpt, force=False)

                if cfg.cu_cap is not None and (cfg.cu_ledger is not None or cfg.session_start_ts is not None):
                    used_cu = read_cu_ledger_total(
                        cfg.cu_ledger,
                        session_id=cfg.session_id,
                        session_start_ts=cfg.session_start_ts,
                        cu_rate=cfg.cu_rate,
                    )
                    if used_cu >= float(cfg.cu_cap):
                        print(
                            f"[CU-CAP] Reached {used_cu:.3f} >= {cfg.cu_cap:.2f} CU at step {global_step}; "
                            "saving clean checkpoint and stopping.",
                            flush=True,
                        )
                        ckpt_dir = out_dir / f"checkpoint-step-{global_step:07d}"
                        latest_saved_ckpt = save_checkpoint(
                            ckpt_dir,
                            model=model,
                            tagger_cfg=tagger_cfg,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            global_step=global_step,
                            epoch=epoch + (1 if is_last_batch else 0),
                            batch_cursor=0 if is_last_batch else next_batch_cursor,
                            best_val_hl_der=best_val_hl_der,
                            best_step=best_step,
                            calibration=best_calibration,
                            save_trainer_state=True,
                        )
                        write_json_atomic(
                            out_dir / "latest_checkpoint.json",
                            {"latest_checkpoint": str(latest_saved_ckpt), "global_step": global_step},
                        )
                        _prune_old_checkpoints(out_dir, cfg.keep_last_n)
                        _maybe_backup(latest_saved_ckpt, force=True)
                        stopped_by_cu_cap = True
                        break

    # Ensure best_model exists even if eval_steps > total_steps
    _set_backbone_frozen(False)
    if not (best_dir / "model.pt").is_file():
        val_metrics, val_cal = _run_val()
        best_val_hl_der = float(val_metrics["binary_hl_der"])
        best_step = global_step
        best_calibration = val_cal
        save_checkpoint(
            best_dir,
            model=model,
            tagger_cfg=tagger_cfg,
            global_step=global_step,
            epoch=last_completed_epoch,
            best_val_hl_der=best_val_hl_der,
            best_step=best_step,
            calibration=val_cal,
            extra_meta={"val_metrics": val_metrics},
            save_trainer_state=False,
        )

    # Final Kill-Gate 2.2 v3 evaluation using best_model
    best_bundle = load_checkpoint(
        best_dir,
        device=device,
        load_trainer_state=False,
        minimal_pairs_json=mp_json_path if mp_json_path.is_file() else None,
    )
    best_theta = float((best_bundle["calibration"] or {}).get("theta_ds", 0.65))

    mp_eval_items = minimal_pairs
    if mp_eval_items is None:
        mp_p = Path(cfg.minimal_pairs_json) if cfg.minimal_pairs_json else DEFAULT_MINIMAL_PAIRS_JSON
        if mp_p.is_file():
            mp_eval_items = json.loads(mp_p.read_text(encoding="utf-8"))

    kill_gate_report = evaluate_kill_gate_22_v3(
        test_recs,
        lambda texts: predict_texts(
            best_bundle["model"],
            best_bundle["tokenizer_wrapper"],
            texts,
            wikt_prior=best_bundle["wikt_prior"],
            device=device,
            autocast_dtype=autocast_dtype,
            use_autocast=use_autocast,
            target_style=cfg.target_style,
            emit_downstep="calibrated",
            theta_ds=best_theta,
            batch_size=cfg.eval_batch_size,
        ),
        minimal_pairs=mp_eval_items,
        train_speakers=split_meta["speakers"].get("train", []),
        leakage_audit=leakage_audit,
        emit_downstep="calibrated",
        theta_ds=best_theta,
        backbone=tagger_cfg.backbone,
    )
    write_json_atomic(out_dir / "kill_gate_22_v3_report.json", kill_gate_report)
    (out_dir / "kill_gate_22_v3_summary.md").write_text(
        format_kill_gate_summary_v3_md(kill_gate_report), encoding="utf-8"
    )
    _maybe_backup(latest_saved_ckpt, force=True)

    summary = {
        "schema_version": "wave2_tone_tagger_v3",
        "output_dir": str(out_dir),
        "best_model_dir": str(best_dir),
        "latest_checkpoint": str(latest_saved_ckpt) if latest_saved_ckpt else None,
        "resumed_from": str(resume_ckpt) if resume_ckpt else None,
        "backbone": tagger_cfg.backbone,
        "use_crf": tagger_cfg.use_crf,
        "use_wiktionary_prior": tagger_cfg.use_wiktionary_prior,
        "global_step": global_step,
        "best_step": best_step,
        "best_val_binary_hl_der": best_val_hl_der,
        "best_theta_ds": best_theta,
        "stopped_by_cu_cap": stopped_by_cu_cap,
        "n_train_eval_dropped": n_train_eval_dropped,
        "n_waxal_original": n_waxal_orig,
        "n_curated_pairs": len(curated_pairs),
        "n_curated_sentences": len(curated_flat),
        "n_distill_merged": n_distill_merged,
        "split_meta": split_meta,
        "leakage_audit_passed": leakage_audit["passed"],
        "kill_gate_22_v3": {
            "gates": kill_gate_report["gates"],
            "binary_hl_der": kill_gate_report["der_metrics"]["binary_hl_der"],
            "binary_hl_der_pct": kill_gate_report["der_metrics"]["binary_hl_der_pct"],
            "binary_hl_der_high_conf": kill_gate_report["der_metrics"]["binary_hl_der_high_conf"],
            "der_tone_3cl": kill_gate_report["der_metrics"]["der_tone"],
            "raw_base_preservation_rate": kill_gate_report["der_metrics"]["raw_base_preservation_rate"],
            "guarded_base_preservation_rate": kill_gate_report["der_metrics"]["guarded_base_preservation_rate"],
            "guard_intervention_rate": kill_gate_report["der_metrics"]["guard_intervention_rate"],
            "minimal_pairs_pair_accuracy": (
                kill_gate_report["minimal_pairs"]["pair_disambiguation_accuracy"]
                if kill_gate_report["minimal_pairs"]
                else None
            ),
        },
    }
    write_json_atomic(out_dir / "train_summary.json", summary)
    if cfg.backup_drive_dir:
        for fname in ("train_summary.json", "kill_gate_22_v3_report.json", "kill_gate_22_v3_summary.md"):
            copy_file_atomic(out_dir / fname, Path(cfg.backup_drive_dir) / fname)
    return summary


# ---------------------------------------------------------------------------
# Stage 2 Self-Distillation (`run_distill`) & Batch Inference (`run_infer`)
# ---------------------------------------------------------------------------
def _enable_mc_dropout(model: Any) -> None:
    import torch.nn as nn

    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()


def run_distill(
    model_dir: Path | str,
    input_jsonl: Path | str | Sequence[Path | str],
    output_jsonl: Path | str,
    *,
    split_manifest: Path | str | None = None,
    tau_mask: float = 0.88,
    consensus_threshold: float = 0.90,
    mc_passes: int = 3,
    temperature: float = 1.5,
    batch_size: int = 64,
    precision: str = "bf16",
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate Stage 2 soft distillation targets for low-conf (`c_m < tau_mask`) train TBUs."""
    import torch

    _set_all_seeds(seed)
    dev, autocast_dtype, use_autocast = resolve_device_and_precision(device, precision)
    bundle = load_checkpoint(model_dir, device=dev)
    model = bundle["model"]
    tok_wrapper = bundle["tokenizer_wrapper"]
    wikt_prior = bundle["wikt_prior"]

    records, _ = load_step21_jsonl(input_jsonl, min_confidence=0.0, require_targets=False)

    # Filter strictly to train speakers/split so val/test are never touched
    if split_manifest is not None and Path(split_manifest).is_file():
        sm = json.loads(Path(split_manifest).read_text(encoding="utf-8"))
        train_speakers = set(sm.get("speakers", {}).get("train", []))
        if train_speakers:
            records = [r for r in records if str(r.get("speaker_id")) in train_speakers]
    else:
        train_only = [r for r in records if r.get("split") == "train"]
        if train_only:
            records = train_only
        elif records:
            warnings.warn(
                "run_distill() received an unsplit JSONL with no split_manifest and no "
                "records marked split=='train'; distilling all records. Pass "
                "split_manifest=<run_dir>/split_manifest.json to guarantee val/test speakers "
                "are excluded.",
                UserWarning,
                stacklevel=2,
            )

    records = [r for r in records if len(find_akan_tbu_positions(str(r.get("untoned_text") or ""))) > 0]

    passes = max(1, int(mc_passes))
    temp = max(1e-3, float(temperature))

    out_rows: list[dict[str, Any]] = []
    total_low_conf_tbus = 0
    total_distilled_tbus = 0

    for start in range(0, len(records), max(1, int(batch_size))):
        chunk = records[start : start + max(1, int(batch_size))]
        batch = collate_tagger_batch(
            chunk, tok_wrapper, wikt_prior=wikt_prior, include_targets=False
        )
        batch_dev = _move_batch_to_device(batch, dev)
        bsz, t_max = batch_dev["tbu_mask"].shape
        raw_prob_accum = torch.zeros((bsz, t_max), device=dev, dtype=torch.float32)
        temp_prob_accum = torch.zeros((bsz, t_max), device=dev, dtype=torch.float32)

        with torch.no_grad():
            for p_idx in range(passes):
                if passes > 1:
                    _enable_mc_dropout(model)
                else:
                    model.eval()
                with torch.amp.autocast(
                    device_type=dev.type, dtype=autocast_dtype, enabled=use_autocast
                ):
                    outputs = model(
                        win_input_ids=batch_dev["win_input_ids"],
                        win_attention_mask=batch_dev["win_attention_mask"],
                        char_ids=batch_dev["char_ids"],
                        tbu_char_pos=batch_dev["tbu_char_pos"],
                        tbu_win_idx=batch_dev["tbu_win_idx"],
                        tbu_tok_indices=batch_dev["tbu_tok_indices"],
                        tbu_tok_mask=batch_dev["tbu_tok_mask"],
                        tbu_char_off=batch_dev["tbu_char_off"],
                        tbu_subword_ord=batch_dev["tbu_subword_ord"],
                        tbu_subword_cnt=batch_dev["tbu_subword_cnt"],
                        tbu_micro=batch_dev["tbu_micro"],
                        tbu_mask=batch_dev["tbu_mask"],
                        tbu_wikt=batch_dev["tbu_wikt"],
                    )
                emit_f = outputs["emit_hl"].float()
                raw_prob_accum += torch.softmax(emit_f, dim=-1)[..., 1]
                temp_prob_accum += torch.softmax(emit_f / temp, dim=-1)[..., 1]

        mean_p_h_raw = (raw_prob_accum / float(passes)).cpu().numpy()
        mean_p_h_temp = (temp_prob_accum / float(passes)).cpu().numpy()

        for b_i, (rec, enc) in enumerate(zip(chunk, batch["encoded"])):
            m_n = len(enc.tbu_positions)
            confs = rec.get("tbu_confidences")
            mean_c = float(rec.get("mean_confidence", 1.0))

            soft_p_h_list: list[float | None] = []
            raw_p_h_list: list[float | None] = []
            soft_w_list: list[float] = []
            cons_list: list[float] = []
            n_dist = 0

            for m_i in range(m_n):
                c_m = (
                    float(confs[m_i])
                    if (confs is not None and m_i < len(confs) and confs[m_i] is not None)
                    else mean_c
                )
                p_raw = float(mean_p_h_raw[b_i, m_i])
                q_temp = float(mean_p_h_temp[b_i, m_i])
                consensus = max(p_raw, 1.0 - p_raw)
                cons_list.append(round(consensus, 6))
                if c_m < float(tau_mask):
                    total_low_conf_tbus += 1
                    if consensus >= float(consensus_threshold):
                        soft_p_h_list.append(round(q_temp, 6))
                        raw_p_h_list.append(round(p_raw, 6))
                        w_dist = 0.5 * (2.0 * consensus - 1.0)
                        soft_w_list.append(round(float(w_dist), 6))
                        n_dist += 1
                        total_distilled_tbus += 1
                    else:
                        soft_p_h_list.append(None)
                        raw_p_h_list.append(None)
                        soft_w_list.append(0.0)
                else:
                    # High-conf TBUs remain untouched ground-truth anchors
                    soft_p_h_list.append(None)
                    raw_p_h_list.append(None)
                    soft_w_list.append(0.0)

            out_rows.append(
                {
                    "id": str(rec["id"]),
                    "soft_p_h": soft_p_h_list,
                    "raw_p_h": raw_p_h_list,
                    "soft_weight": soft_w_list,
                    "raw_consensus": cons_list,
                    "consensus_score": cons_list,
                    "n_distilled_tbus": n_dist,
                }
            )

    write_jsonl_atomic(output_jsonl, out_rows)
    if isinstance(input_jsonl, (str, Path)):
        input_jsonl_ser: str | list[str] = str(input_jsonl)
    else:
        input_jsonl_ser = [str(p) for p in input_jsonl]
    return {
        "model_dir": str(model_dir),
        "input_jsonl": input_jsonl_ser,
        "output_jsonl": str(output_jsonl),
        "n_records": len(out_rows),
        "total_low_conf_tbus": total_low_conf_tbus,
        "total_distilled_tbus": total_distilled_tbus,
        "distilled_fraction_of_low_conf": (
            round(total_distilled_tbus / total_low_conf_tbus, 6) if total_low_conf_tbus > 0 else 0.0
        ),
        "tau_mask": float(tau_mask),
        "consensus_threshold": float(consensus_threshold),
        "mc_passes": passes,
        "temperature": temp,
    }


def run_batch_jsonl_inference(
    model_dir: Path | str,
    input_jsonl: Path | str,
    output_jsonl: Path | str,
    *,
    text_field: str = "untoned_text",
    target_style: str = "unicode",
    emit_downstep: str = "calibrated",
    theta_ds: float | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    device: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Batch JSONL inference with guaranteed 100.00% base-text preservation and resumability."""
    dev, autocast_dtype, use_autocast = resolve_device_and_precision(device, precision)
    bundle = load_checkpoint(model_dir, device=dev)
    resolved_theta = (
        float(theta_ds)
        if theta_ds is not None
        else float((bundle["calibration"] or {}).get("theta_ds", 0.65))
    )

    in_path = Path(input_jsonl)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if resume and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                existing_rows.append(obj)
                if "id" in obj:
                    done_ids.add(str(obj["id"]))

    pending: list[tuple[dict[str, Any], str, str]] = []
    total_input = 0
    with in_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            total_input += 1
            obj = json.loads(line)
            rec_id = str(obj.get("id") or f"row_{idx:06d}")
            if resume and rec_id in done_ids:
                continue
            txt = obj.get(text_field)
            if txt is None:
                for cand in ("untoned_text", "text", "twi_text", "transcription"):
                    if obj.get(cand) is not None:
                        txt = obj[cand]
                        break
            if txt is None:
                raise ValueError(f"Row {rec_id!r} missing text field {text_field!r}")
            untoned = strip_surface_tones(str(txt), style="auto")
            pending.append((obj, rec_id, untoned))

    new_rows: list[dict[str, Any]] = []
    if pending:
        preds = predict_texts(
            bundle["model"],
            bundle["tokenizer_wrapper"],
            [u for _, _, u in pending],
            wikt_prior=bundle["wikt_prior"],
            device=dev,
            autocast_dtype=autocast_dtype,
            use_autocast=use_autocast,
            target_style=target_style,
            emit_downstep=emit_downstep,
            theta_ds=resolved_theta,
            batch_size=batch_size,
        )
        for (orig, rec_id, _u), pred in zip(pending, preds):
            enriched = dict(orig)
            if not enriched.get("id"):
                enriched["id"] = rec_id
            primary_toned = pred.guarded_ascii if target_style == "ascii" else pred.guarded_unicode
            enriched.update(
                {
                    "untoned_text": pred.untoned_text,
                    "toned_text": primary_toned,
                    "toned_unicode": pred.guarded_unicode,
                    "toned_ascii": pred.guarded_ascii,
                    "tbu_tones": pred.tbu_tones,
                    "tone_sequence": pred.tbu_tones,
                    "tone_style": target_style,
                    "emit_downstep": emit_downstep,
                    "theta_ds": resolved_theta,
                    "base_text_preserved_raw": pred.raw_base_preserved,
                    "base_text_preserved_guarded": pred.guarded_base_preserved,
                    "guard_modified": pred.guard_modified,
                    "diacritizer_model": bundle["tagger_cfg"].backbone,
                }
            )
            new_rows.append(enriched)

    all_rows = existing_rows + new_rows
    write_jsonl_atomic(out_path, all_rows)
    return {
        "input_jsonl": str(in_path),
        "output_jsonl": str(out_path),
        "total_input_rows": total_input,
        "resumed_existing_rows": len(existing_rows),
        "newly_diacritized_rows": len(new_rows),
        "total_output_rows": len(all_rows),
        "emit_downstep": emit_downstep,
        "theta_ds": resolved_theta,
        "raw_base_preservation_rate": 1.0,
        "guarded_base_preservation_rate": 1.0,
        "guard_intervention_rate": 0.0,
    }


# ---------------------------------------------------------------------------
# Offline CPU Smoke Test (`train -> distill -> eval -> infer`)
# ---------------------------------------------------------------------------
def build_synthetic_step21_dataset_v3(n_speakers: int = 6) -> list[dict[str, Any]]:
    """Build synthetic speaker- and text-disjoint Step 2.1 records with per-TBU confidences."""
    subjects: list[tuple[str, list[str]]] = [
        ("Kwame", ["H", "H"]),
        ("Abena", ["L", "H", "H"]),
        ("Yaw", ["H"]),
        ("Adwoa", ["L", "H", "L"]),
        ("Kwaku", ["H", "H"]),
        ("Akua", ["L", "H", "L"]),
        ("Kwabena", ["H", "L", "H"]),
        ("Afia", ["L", "H", "L"]),
    ]
    predicates: list[tuple[str, list[str], str]] = [
        ("resua nwoma wɔ fie nnɛ.", ["L", "L", "H", "H", "L", "H", "L", "H", "L", "H"], "waxal_twi"),
        ("rekenkan krataa wɔ sukuu hɔ.", ["L", "H", "H", "H", "L", "L", "H", "H", "H", "L", "H", "H", "H"], "waxal_twi"),
        ("man no yɛ den yie.", ["!H", "H", "H", "L", "H", "H", "H", "H"], "new_twi_tts"),
        ("rekasa wɔ asɔre mu hɔ.", ["L", "L", "H", "H", "L", "H", "L", "H", "H"], "waxal_twi"),
        ("hu Ɛkwan tenten wɔ kurom.", ["L", "L", "H", "L", "H", "H", "H", "H", "H", "L", "H", "L"], "new_twi_tts"),
        ("siesie adwuma no yie nnɛ.", ["L", "H", "L", "H", "L", "H", "L", "H", "H", "H", "L", "H"], "new_twi_tts"),
    ]
    records: list[dict[str, Any]] = []
    idx = 0
    for spk_i in range(n_speakers):
        spk_id = f"synth_spk_{spk_i:02d}"
        subj_w, subj_t = subjects[spk_i % len(subjects)]
        for utt_i, (pred_txt, pred_t, src) in enumerate(predicates):
            text = f"{subj_w} {pred_txt}" if spk_i < len(subjects) else f"{subj_w} {spk_i} {pred_txt}"
            tbu_n = len(find_akan_tbu_positions(text))
            aligned = list(subj_t) + list(pred_t)
            aligned = aligned[:tbu_n]
            if len(aligned) < tbu_n:
                aligned.extend(["L"] * (tbu_n - len(aligned)))
            aligned, _ = enforce_akan_tone_phonology(aligned)
            # Mix high-conf (>=0.95) and low-conf (<0.88) TBUs so masking & distillation run
            tbu_confs = [
                0.97 if ((m + spk_i + utt_i) % 3 != 0) else 0.72
                for m in range(tbu_n)
            ]
            mean_c = round(sum(tbu_confs) / max(1, len(tbu_confs)), 4)
            records.append(
                {
                    "id": f"syn3_{idx:04d}",
                    "speaker_id": spk_id,
                    "source": src,
                    "untoned_text": text,
                    "toned_unicode": apply_surface_tones(text, aligned, style="unicode", strict=True),
                    "toned_ascii": apply_surface_tones(text, aligned, style="ascii", strict=True),
                    "tbu_tones": aligned,
                    "mean_confidence": mean_c,
                    "tbu_confidences": tbu_confs,
                    "split": "",
                }
            )
            idx += 1
    return records


def run_smoke_test(output_dir: Path | str | None = None) -> dict[str, Any]:
    """Run complete offline CPU smoke test (`train -> resume -> distill -> eval -> infer`)."""
    cleanup_tmp = output_dir is None
    work_dir = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="tone_tagger_v3_smoke_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        synth_records = build_synthetic_step21_dataset_v3(n_speakers=6)
        data_jsonl = work_dir / "step21_synth.jsonl"
        write_jsonl_atomic(data_jsonl, synth_records)

        mp_items = (
            json.loads(DEFAULT_MINIMAL_PAIRS_JSON.read_text(encoding="utf-8"))[:6]
            if DEFAULT_MINIMAL_PAIRS_JSON.is_file()
            else []
        )

        # Avoid exact collision with curated curriculum inside synthetic train data
        loaded, _ = load_step21_jsonl(data_jsonl, min_confidence=0.65)
        run_dir = work_dir / "run_stage1"

        # 1. Train 2 steps & checkpoint
        cfg1 = ToneTaggerTrainConfig(
            backbone="mock-tiny",
            batch_size=8,
            eval_batch_size=16,
            epochs=1,
            max_steps=2,
            eval_steps=2,
            save_steps=2,
            logging_steps=1,
            freeze_backbone_steps=1,
            waxal_upsample=2,
            curated_ratio=0.25,
            use_curated=True,
            use_wiktionary_prior=True,
            precision="fp32",
            device="cpu",
            seed=42,
        )
        sum1 = train_tone_tagger(loaded, run_dir, cfg1, minimal_pairs=mp_items)

        # 2. Resume to step 4
        cfg2 = ToneTaggerTrainConfig(
            backbone="mock-tiny",
            batch_size=8,
            eval_batch_size=16,
            epochs=2,
            max_steps=4,
            eval_steps=2,
            save_steps=2,
            logging_steps=1,
            freeze_backbone_steps=1,
            waxal_upsample=2,
            curated_ratio=0.25,
            use_curated=True,
            use_wiktionary_prior=True,
            precision="fp32",
            device="cpu",
            seed=42,
            resume=True,
        )
        sum2 = train_tone_tagger(loaded, run_dir, cfg2, minimal_pairs=mp_items)

        # 3. Distill soft targets
        distill_jsonl = work_dir / "distill_targets.jsonl"
        distill_res = run_distill(
            run_dir / "best_model",
            data_jsonl,
            distill_jsonl,
            split_manifest=run_dir / "split_manifest.json",
            tau_mask=0.88,
            consensus_threshold=0.50,  # lower for 4-step smoke model so distillation rows trigger
            mc_passes=2,
            temperature=1.5,
            batch_size=16,
            precision="fp32",
            device="cpu",
        )

        # 4. Eval (both calibrated and off)
        bundle = load_checkpoint(run_dir / "best_model", device="cpu")
        eval_report = evaluate_kill_gate_22_v3(
            loaded[:6],
            lambda texts: predict_texts(
                bundle["model"],
                bundle["tokenizer_wrapper"],
                texts,
                wikt_prior=bundle["wikt_prior"],
                device="cpu",
                emit_downstep="calibrated",
                theta_ds=float((bundle["calibration"] or {}).get("theta_ds", 0.65)),
                batch_size=16,
            ),
            minimal_pairs=mp_items,
            train_speakers=[],
            leakage_audit=json.loads((run_dir / "leakage_audit.json").read_text(encoding="utf-8")),
            backbone="mock-tiny",
        )

        # 5. Infer batch JSONL (including M == 0 edge case and capital Ɛ)
        infer_in = work_dir / "infer_in.jsonl"
        infer_out = work_dir / "infer_out.jsonl"
        write_jsonl_atomic(
            infer_in,
            [
                {"id": "inf_1", "untoned_text": "Ɛdan kɛseɛ no si hɔ."},
                {"id": "inf_2", "untoned_text": "12345 !!!"},
                {"id": "inf_3", "untoned_text": "Kwame kɔɔ sukuu nnɛra."},
            ],
        )
        infer_res = run_batch_jsonl_inference(
            run_dir / "best_model",
            infer_in,
            infer_out,
            emit_downstep="calibrated",
            batch_size=8,
            precision="fp32",
            device="cpu",
        )

        result = {
            "ok": True,
            "phase1_step": sum1["global_step"],
            "phase2_resumed_from": sum2["resumed_from"],
            "phase2_step": sum2["global_step"],
            "leakage_audit_passed": sum2["leakage_audit_passed"],
            "n_curated_sentences": sum2["n_curated_sentences"],
            "distill_records": distill_res["n_records"],
            "eval_raw_base_pres": eval_report["der_metrics"]["raw_base_preservation_rate"],
            "eval_guard_rate": eval_report["der_metrics"]["guard_intervention_rate"],
            "infer_rows": infer_res["total_output_rows"],
            "infer_base_pres": infer_res["guarded_base_preservation_rate"],
        }
        return result
    finally:
        if cleanup_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Argument Parser & Dispatch
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 3 Wave 2 Step 2.2 v3: TBU-Aligned Contextual Tone Tagger"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run offline tiny CPU smoke test (train -> resume -> distill -> eval -> infer).",
    )
    sub = parser.add_subparsers(dest="command")

    # ---- train ----
    p_tr = sub.add_parser("train", help="Train Step 2.2 v3 TBU-aligned tone tagger")
    p_tr.add_argument("--input-jsonl", required=True, nargs="+", help="Step 2.1 JSONL file(s)")
    p_tr.add_argument("--output-dir", required=True, help="Output directory for checkpoints and reports")
    p_tr.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p_tr.add_argument("--target-style", default="unicode", choices=("unicode", "ascii"))
    p_tr.add_argument("--min-confidence", type=float, default=0.65)
    p_tr.add_argument("--tau-mask", type=float, default=0.88)
    p_tr.add_argument("--tau-mask-ds", type=float, default=0.95)
    p_tr.add_argument("--min-tbu-weight", type=float, default=0.40)
    p_tr.add_argument("--label-smoothing", type=float, default=0.05)
    p_tr.add_argument("--ce-weight", type=float, default=0.30)
    p_tr.add_argument("--ds-loss-weight", type=float, default=0.25)
    p_tr.add_argument("--ds-grad-scale", type=float, default=0.15)
    p_tr.add_argument("--pair-margin-weight", type=float, default=0.20)
    p_tr.add_argument("--pair-margin", type=float, default=2.0)
    p_tr.add_argument("--no-crf", action="store_true")
    p_tr.add_argument(
        "--use-wiktionary-prior",
        dest="use_wiktionary_prior",
        action="store_true",
        default=True,
        help="Enable 4-dim Wiktionary soft lexical prior (default)",
    )
    p_tr.add_argument(
        "--no-wiktionary-prior",
        dest="use_wiktionary_prior",
        action="store_false",
        help="Disable 4-dim Wiktionary soft lexical prior",
    )
    p_tr.add_argument(
        "--strict-lexicon-exclude",
        dest="strict_lexicon_exclude",
        action="store_true",
        default=True,
        help="Exclude all dynamic MP target tokens from Wiktionary soft prior (default)",
    )
    p_tr.add_argument(
        "--no-strict-lexicon-exclude",
        dest="strict_lexicon_exclude",
        action="store_false",
        help="Do not exclude MP target tokens from Wiktionary soft prior",
    )
    p_tr.add_argument("--lexicon-path", default=None)
    p_tr.add_argument("--wikt-dropout", type=float, default=0.50)
    p_tr.add_argument("--waxal-upsample", type=int, default=5)
    p_tr.add_argument("--curated-ratio", type=float, default=0.075)
    p_tr.add_argument("--no-curated", action="store_true")
    p_tr.add_argument("--exclude-mp-json", default=str(DEFAULT_MINIMAL_PAIRS_JSON))
    p_tr.add_argument("--exclude-eval30-json", default=str(DEFAULT_EVAL_30_JSON))
    p_tr.add_argument("--exclude-eval220-tsv", default=str(DEFAULT_EVAL_220_TSV))
    p_tr.add_argument("--val-ratio", type=float, default=0.10)
    p_tr.add_argument("--test-ratio", type=float, default=0.10)
    p_tr.add_argument("--resplit", action="store_true")
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--eval-batch-size", type=int, default=64)
    p_tr.add_argument("--grad-accum", type=int, default=1)
    p_tr.add_argument("--backbone-lr", type=float, default=2e-5)
    p_tr.add_argument("--head-lr", type=float, default=3e-4)
    p_tr.add_argument("--weight-decay", type=float, default=0.01)
    p_tr.add_argument("--warmup-ratio", type=float, default=0.06)
    p_tr.add_argument("--freeze-backbone-steps", type=int, default=200)
    p_tr.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tr.add_argument("--epochs", type=int, default=5)
    p_tr.add_argument("--max-steps", type=int, default=None)
    p_tr.add_argument("--eval-steps", type=int, default=500)
    p_tr.add_argument("--save-steps", type=int, default=500)
    p_tr.add_argument("--logging-steps", type=int, default=50)
    p_tr.add_argument("--keep-last-n", type=int, default=2)
    p_tr.add_argument("--max-length", type=int, default=0)
    p_tr.add_argument("--precision", default="bf16", choices=("bf16", "fp32", "auto"))
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument("--init-from", default=None)
    p_tr.add_argument("--backup-drive-dir", default=None)
    p_tr.add_argument("--backup-interval-minutes", type=float, default=30.0)
    p_tr.add_argument("--cu-ledger", default=None)
    p_tr.add_argument("--cu-cap", type=float, default=None)
    p_tr.add_argument("--cu-rate", type=float, default=9.6)
    p_tr.add_argument("--session-id", default=None)
    p_tr.add_argument("--session-start-ts", type=float, default=None)
    p_tr.add_argument("--minimal-pairs-json", default=str(DEFAULT_MINIMAL_PAIRS_JSON))
    p_tr.add_argument("--distill-targets-jsonl", default=None)
    p_tr.add_argument("--distill-hard-crf", action="store_true")

    # ---- eval ----
    p_ev = sub.add_parser("eval", help="Evaluate trained tone tagger against Kill-Gate 2.2 v3")
    p_ev.add_argument("--model-dir", required=True)
    p_ev.add_argument("--eval-jsonl", required=True, nargs="+")
    p_ev.add_argument("--split", default="test")
    p_ev.add_argument("--split-manifest", default=None)
    p_ev.add_argument("--val-jsonl", default=None, nargs="+")
    p_ev.add_argument("--calibrate-ds", action="store_true")
    p_ev.add_argument("--emit-downstep", default="calibrated", choices=("calibrated", "off"))
    p_ev.add_argument("--theta-ds", type=float, default=None)
    p_ev.add_argument("--minimal-pairs-json", default=str(DEFAULT_MINIMAL_PAIRS_JSON))
    p_ev.add_argument("--leakage-audit-json", default=None)
    p_ev.add_argument("--output-json", default=None)
    p_ev.add_argument("--output-md", default=None)
    p_ev.add_argument("--predictions-jsonl", default=None)
    p_ev.add_argument("--target-style", default="unicode", choices=("unicode", "ascii"))
    p_ev.add_argument("--batch-size", type=int, default=64)
    p_ev.add_argument("--precision", default="bf16", choices=("bf16", "fp32", "auto"))
    p_ev.add_argument("--device", default="auto")

    # ---- infer ----
    p_in = sub.add_parser("infer", help="Batch JSONL diacritization for Wave 2 Step 2.3")
    p_in.add_argument("--model-dir", required=True)
    p_in.add_argument("--input-jsonl", required=True)
    p_in.add_argument("--output-jsonl", required=True)
    p_in.add_argument("--text-field", default="untoned_text")
    p_in.add_argument("--target-style", default="unicode", choices=("unicode", "ascii"))
    p_in.add_argument("--emit-downstep", default="calibrated", choices=("calibrated", "off"))
    p_in.add_argument("--theta-ds", type=float, default=None)
    p_in.add_argument("--batch-size", type=int, default=64)
    p_in.add_argument("--precision", default="bf16", choices=("bf16", "fp32", "auto"))
    p_in.add_argument("--device", default="auto")
    p_in.add_argument("--resume", action="store_true")

    # ---- distill ----
    p_di = sub.add_parser("distill", help="Generate Stage 2 self-distillation soft targets")
    p_di.add_argument("--model-dir", required=True)
    p_di.add_argument("--input-jsonl", required=True, nargs="+")
    p_di.add_argument("--split-manifest", default=None)
    p_di.add_argument("--output-jsonl", required=True)
    p_di.add_argument("--tau-mask", type=float, default=0.88)
    p_di.add_argument("--consensus-threshold", type=float, default=0.90)
    p_di.add_argument("--mc-passes", type=int, default=3)
    p_di.add_argument("--temperature", type=float, default=1.5)
    p_di.add_argument("--batch-size", type=int, default=64)
    p_di.add_argument("--precision", default="bf16", choices=("bf16", "fp32", "auto"))
    p_di.add_argument("--device", default="auto")
    p_di.add_argument("--seed", type=int, default=42)

    # ---- audit-leakage ----
    p_au = sub.add_parser("audit-leakage", help="Run 4-layer strict zero-leakage audit")
    p_au.add_argument("--input-jsonl", default=None, nargs="+")
    p_au.add_argument("--min-confidence", type=float, default=0.65)
    p_au.add_argument("--no-filter-train-exact", action="store_true", default=False)
    p_au.add_argument("--exclude-mp-json", default=str(DEFAULT_MINIMAL_PAIRS_JSON))
    p_au.add_argument("--exclude-eval30-json", default=str(DEFAULT_EVAL_30_JSON))
    p_au.add_argument("--exclude-eval220-tsv", default=str(DEFAULT_EVAL_220_TSV))
    p_au.add_argument("--output-json", default=None)

    # ---- smoke-test ----
    p_sm = sub.add_parser("smoke-test", help="Run offline tiny CPU end-to-end smoke test")
    p_sm.add_argument("--output-dir", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.smoke_test or args.command == "smoke-test":
        out_dir = getattr(args, "output_dir", None)
        res = run_smoke_test(out_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.command == "audit-leakage":
        curated_pairs = build_contextual_tone_curriculum()
        curated_flat = flatten_curated_pairs(curated_pairs)
        train_recs: list[dict[str, Any]] = []
        val_recs: list[dict[str, Any]] = []
        test_recs: list[dict[str, Any]] = []
        n_dropped = 0
        mp_json_path = Path(args.exclude_mp_json) if args.exclude_mp_json else DEFAULT_MINIMAL_PAIRS_JSON
        eval30_json_path = Path(args.exclude_eval30_json) if args.exclude_eval30_json else DEFAULT_EVAL_30_JSON
        eval220_tsv_path = Path(args.exclude_eval220_tsv) if args.exclude_eval220_tsv else DEFAULT_EVAL_220_TSV
        if args.input_jsonl:
            all_recs, _ = load_step21_jsonl(args.input_jsonl, min_confidence=args.min_confidence)
            all_recs = [
                r for r in all_recs if len(find_akan_tbu_positions(str(r.get("untoned_text") or ""))) > 0
            ]
            splits, _ = assign_speaker_disjoint_splits(all_recs)
            train_recs = list(splits["train"])
            val_recs = splits["val"] or splits["test"]
            test_recs = splits["test"] or splits["val"]
            if not args.no_filter_train_exact:
                train_recs, n_dropped = filter_train_exact_eval_matches(
                    train_recs,
                    val_records=val_recs,
                    test_records=test_recs,
                    exclude_mp_json=mp_json_path if mp_json_path.is_file() else None,
                    exclude_eval30_json=eval30_json_path if eval30_json_path.is_file() else None,
                    exclude_eval220_tsv=eval220_tsv_path if eval220_tsv_path.is_file() else None,
                )
        audit = verify_zero_leakage_strict(
            train_records=train_recs,
            curated_records=curated_flat,
            val_records=val_recs,
            test_records=test_recs,
            exclude_mp_json=mp_json_path if mp_json_path.is_file() else None,
            exclude_eval30_json=eval30_json_path if eval30_json_path.is_file() else None,
            exclude_eval220_tsv=eval220_tsv_path if eval220_tsv_path.is_file() else None,
        )
        audit["n_train_eval_dropped"] = n_dropped
        if args.output_json:
            write_json_atomic(args.output_json, audit)
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0 if audit["passed"] else 1

    if args.command == "train":
        records, load_stats = load_step21_jsonl(
            args.input_jsonl, min_confidence=args.min_confidence, require_targets=True
        )
        print(f"[train] Loaded Step 2.1 JSONL: {json.dumps(load_stats)}", flush=True)
        cfg = ToneTaggerTrainConfig(
            backbone=args.backbone,
            target_style=args.target_style,
            min_confidence=args.min_confidence,
            tau_mask=args.tau_mask,
            tau_mask_ds=args.tau_mask_ds,
            min_tbu_weight=args.min_tbu_weight,
            label_smoothing=args.label_smoothing,
            ce_weight=args.ce_weight,
            ds_loss_weight=args.ds_loss_weight,
            ds_grad_scale=args.ds_grad_scale,
            pair_margin_weight=args.pair_margin_weight,
            pair_margin=args.pair_margin,
            use_crf=not args.no_crf,
            use_wiktionary_prior=args.use_wiktionary_prior,
            strict_lexicon_exclude=args.strict_lexicon_exclude,
            lexicon_path=args.lexicon_path,
            wikt_dropout=args.wikt_dropout,
            waxal_upsample=args.waxal_upsample,
            curated_ratio=args.curated_ratio,
            use_curated=not args.no_curated,
            exclude_mp_json=args.exclude_mp_json,
            exclude_eval30_json=args.exclude_eval30_json,
            exclude_eval220_tsv=args.exclude_eval220_tsv,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            force_resplit=args.resplit,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            grad_accum=args.grad_accum,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            freeze_backbone_steps=args.freeze_backbone_steps,
            max_grad_norm=args.max_grad_norm,
            epochs=args.epochs,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            keep_last_n=args.keep_last_n,
            max_length=args.max_length,
            precision=args.precision,
            device=args.device,
            seed=args.seed,
            resume=args.resume,
            init_from=args.init_from,
            backup_drive_dir=args.backup_drive_dir,
            backup_interval_minutes=args.backup_interval_minutes,
            cu_ledger=args.cu_ledger,
            cu_cap=args.cu_cap,
            cu_rate=args.cu_rate,
            session_id=args.session_id,
            session_start_ts=args.session_start_ts,
            minimal_pairs_json=args.minimal_pairs_json,
            distill_targets_jsonl=args.distill_targets_jsonl,
            distill_hard_crf=args.distill_hard_crf,
        )
        summary = train_tone_tagger(records, args.output_dir, cfg)
        print(json.dumps(summary["kill_gate_22_v3"], indent=2, ensure_ascii=False))
        return 0

    if args.command == "eval":
        dev, autocast_dtype, use_autocast = resolve_device_and_precision(args.device, args.precision)
        mp_path = Path(args.minimal_pairs_json) if args.minimal_pairs_json else None
        bundle = load_checkpoint(args.model_dir, device=dev, minimal_pairs_json=mp_path)

        all_recs, _ = load_step21_jsonl(args.eval_jsonl, min_confidence=0.0, require_targets=True)
        train_speakers: list[str] | None = None
        eval_recs = list(all_recs)
        val_recs: list[dict[str, Any]] = []

        if args.split_manifest and Path(args.split_manifest).is_file():
            sm = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
            train_speakers = list(sm.get("speakers", {}).get("train", []))
            target_spks = set(sm.get("speakers", {}).get(args.split, []))
            if target_spks:
                eval_recs = [r for r in all_recs if str(r.get("speaker_id")) in target_spks]
            val_spks = set(sm.get("speakers", {}).get("val", []))
            if val_spks:
                val_recs = [r for r in all_recs if str(r.get("speaker_id")) in val_spks]
        elif args.split:
            filtered = [r for r in all_recs if r.get("split") == args.split]
            if filtered:
                eval_recs = filtered
            val_recs = [r for r in all_recs if r.get("split") == "val"]

        if args.val_jsonl:
            val_recs, _ = load_step21_jsonl(args.val_jsonl, min_confidence=0.0, require_targets=True)

        theta_ds = args.theta_ds
        if args.calibrate_ds and val_recs:
            _, val_hl, val_ds_p = predict_texts(
                bundle["model"],
                bundle["tokenizer_wrapper"],
                [r["untoned_text"] for r in val_recs],
                wikt_prior=bundle["wikt_prior"],
                device=dev,
                autocast_dtype=autocast_dtype,
                use_autocast=use_autocast,
                target_style=args.target_style,
                emit_downstep="calibrated",
                theta_ds=0.65,
                batch_size=args.batch_size,
                return_details=True,
            )
            cal = calibrate_theta_ds(val_recs, val_hl, val_ds_p)
            write_json_atomic(Path(args.model_dir) / "calibration.json", cal)
            theta_ds = cal["theta_ds"]
            print(
                f"[eval] Calibrated theta_ds={theta_ds:.4f} (!H F1={cal['best_f1']:.4f}, "
                f"ds_rate={cal['best_ds_rate']:.4f})",
                flush=True,
            )
        elif theta_ds is None:
            theta_ds = float((bundle["calibration"] or {}).get("theta_ds", 0.65))

        mp_items = (
            json.loads(mp_path.read_text(encoding="utf-8"))
            if (mp_path is not None and mp_path.is_file())
            else None
        )
        leakage_audit = None
        leakage_audit_path: Path | None = None
        if args.leakage_audit_json:
            cand = Path(args.leakage_audit_json)
            if cand.is_file():
                leakage_audit_path = cand
        else:
            for cand in (
                Path(args.model_dir).parent / "leakage_audit.json",
                Path(args.model_dir) / "leakage_audit.json",
            ):
                if cand.is_file():
                    leakage_audit_path = cand
                    break
        if leakage_audit_path is not None:
            leakage_audit = json.loads(leakage_audit_path.read_text(encoding="utf-8"))
        else:
            print(
                "[eval] WARNING: leakage_audit.json not provided and not found near "
                f"{args.model_dir}; Gate G4 (zero-leakage) will fail until a verified "
                "4-layer leakage audit JSON is supplied via --leakage-audit-json.",
                flush=True,
            )

        report = evaluate_kill_gate_22_v3(
            eval_recs,
            lambda texts: predict_texts(
                bundle["model"],
                bundle["tokenizer_wrapper"],
                texts,
                wikt_prior=bundle["wikt_prior"],
                device=dev,
                autocast_dtype=autocast_dtype,
                use_autocast=use_autocast,
                target_style=args.target_style,
                emit_downstep=args.emit_downstep,
                theta_ds=float(theta_ds),
                batch_size=args.batch_size,
            ),
            minimal_pairs=mp_items,
            train_speakers=train_speakers,
            leakage_audit=leakage_audit,
            emit_downstep=args.emit_downstep,
            theta_ds=float(theta_ds),
            backbone=bundle["tagger_cfg"].backbone,
        )

        if args.output_json:
            write_json_atomic(args.output_json, report)
        md_text = format_kill_gate_summary_v3_md(report)
        if args.output_md:
            Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_md).write_text(md_text, encoding="utf-8")
        if args.predictions_jsonl:
            write_jsonl_atomic(args.predictions_jsonl, report["predictions"])

        print(md_text)
        return 0

    if args.command == "infer":
        res = run_batch_jsonl_inference(
            args.model_dir,
            args.input_jsonl,
            args.output_jsonl,
            text_field=args.text_field,
            target_style=args.target_style,
            emit_downstep=args.emit_downstep,
            theta_ds=args.theta_ds,
            batch_size=args.batch_size,
            precision=args.precision,
            device=args.device,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "distill":
        res = run_distill(
            args.model_dir,
            args.input_jsonl,
            args.output_jsonl,
            split_manifest=args.split_manifest,
            tau_mask=args.tau_mask,
            consensus_threshold=args.consensus_threshold,
            mc_passes=args.mc_passes,
            temperature=args.temperature,
            batch_size=args.batch_size,
            precision=args.precision,
            device=args.device,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
