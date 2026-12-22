#!/usr/bin/env python3
"""Clean preprocessing and CTC forced-alignment chunking for google/WaxalNLP twi_tts.

Recovers ~9.72 h of clean studio Asante Twi across all 4 speakers by:
  1. Excluding `twi_898` (exact `waxal_s4` ref match) and `twi_50` (corrupted duplicate).
  2. Applying audio-verified text cleaning rules (preserving the 2 spoken bracket
     exceptions, stripping unspoken `[...]` glosses, redundant parens, URL, list
     numbers, lookalike Unicode chars, and invisible characters).
  3. Running sliding-window MMS-300M CTC forced alignment on every clip (both
     `<=20 s` and `>20 s`) to trim click-contaminated edge silence to `pad_sec`
     outside the first/last aligned word.
  4. Packing sentence/clause units strictly `<= max_chunk_sec` (default 20.0 s),
     snapping internal cuts to the longest silent-run midpoint, gating chunks by
     duration and independent greedy romanized CTC CER, resampling to 24 kHz,
     and normalizing active speech RMS to `-24.0 dBFS` (`-1.0 dBFS` peak ceiling).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

WAXAL_TWI_REPO = "google/WaxalNLP"
WAXAL_TWI_PARQUET_FILES = (
    "data/TTS/twi/twi-train-00000.parquet",
    "data/TTS/twi/twi-validation-00000.parquet",
    "data/TTS/twi/twi-test-00000.parquet",
)
DEFAULT_ALIGNER_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
ALIGNER_SR = 16000

# Verified exclusions from 1,093-row waxal_twi audit:
# - twi_898: exact match to waxal_s4 reference sentence (test, speaker 4, 7.92 s)
# - twi_50: corrupted duplicate transcript of twi_49 (CTC CER 0.593)
EXCLUDED_WAXAL_TWI_IDS = frozenset({"twi_898", "twi_50"})

# Lookalike & punctuation normalization map
_CHAR_FIXES = str.maketrans({
    "\u2184": "ɔ",   # LATIN SMALL LETTER REVERSED C -> ɔ
    "\u2183": "Ɔ",   # ROMAN NUMERAL REVERSED ONE HUNDRED -> Ɔ
    "ε": "ɛ",
    "Ε": "Ɛ",
    "ϵ": "ɛ",
    "є": "ɛ",
    "ℇ": "Ɛ",
    "ԑ": "ɛ",
    "Ԑ": "Ɛ",
    "ͻ": "ɔ",
    "ᴐ": "ɔ",
    "\xa0": " ",
    "\u200b": "",
    "\t": " ",
    "’": "'",
    "‘": "'",
    "`": "'",
    "ʼ": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "\\": "",
})

_URL_RE = re.compile(r"https?://\S+")
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_NUM_OR_EMPTY_PAREN_RE = re.compile(r"\(\s*\d+(?:st|nd|rd|th)?\s*\)|\(\s*\)", re.IGNORECASE)
_REDUNDANT_ACRONYM_PAREN_RE = re.compile(r"\((?:CPP|UEW|UN|ECG|UK|MMT)\)")
_NPP_NDC_BEFORE_E_RE = re.compile(r"\((?:NPP|NDC)\)(?=\s+[Ɛɛ])")
_LEADING_NDC_CLOSE_RE = re.compile(r"^\s*NDC\)\s*")
_SPOKEN_ACRONYM_PAREN_RE = re.compile(r"\(([A-Za-z]+)\)")
_LIST_PREFIX_RE = re.compile(r"(?:^|(?<=\n)|(?<=[.!?]\s))\s*\d+\.\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ ]+([.,?!;:])")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")

_ROMANIZE_MAP = str.maketrans({
    "ɛ": "e",
    "ε": "e",
    "ɔ": "o",
    "ↄ": "o",
    "ͻ": "o",
})
_CTC_SPECIAL_CHARS = frozenset({"|", "*", " ", "\t", "\n"})
_CTC_SPECIAL_TOKS = frozenset({"<pad>", "<unk>", "<s>", "</s>", "<blank>", "<u>", "|", "*"})


def clean_waxal_text(text: str, keep_newlines: bool = True) -> str:
    """Apply audio-verified cleaning rules for `google/WaxalNLP` `twi_tts` transcripts."""
    if not text:
        return ""

    # 1. NFC normalize, unify line endings, fix lookalikes & invisible chars
    t = unicodedata.normalize("NFC", str(text))
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = t.translate(_CHAR_FIXES)

    # 2. Strip URLs
    t = _URL_RE.sub(" ", t)

    # 3. Preserve the 2 audio-verified spoken bracket exceptions BEFORE stripping [...]
    t = t.replace("simma [du]", "simma du")
    t = t.replace("Queen Elizabeth [II] wɔ", "Queen Elizabeth a ɔtɔ so mmienu wɔ")

    # 4. Strip all remaining [...] unspoken prompt glosses
    t = _BRACKET_RE.sub(" ", t)

    # 5. Strip unspoken numeric / empty parens
    t = _NUM_OR_EMPTY_PAREN_RE.sub(" ", t)

    # 6. Strip unspoken redundant acronym parens, then unwrap spoken acronym parens
    t = _REDUNDANT_ACRONYM_PAREN_RE.sub(" ", t)
    t = _NPP_NDC_BEFORE_E_RE.sub(" ", t)
    t = _LEADING_NDC_CLOSE_RE.sub("", t)
    t = _SPOKEN_ACRONYM_PAREN_RE.sub(r"\1", t)

    # Collapse horizontal runs of spaces before list-prefix matching so `(?<=[.!?]\s)` sees single space
    t = re.sub(r"[ ]{2,}", " ", t)
    t = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", t)

    # 7. Strip unspoken numbered list prefixes
    t = _LIST_PREFIX_RE.sub("", t)

    # 8. Normalize spaces/newlines and fix stray space before punctuation
    if keep_newlines:
        cleaned_lines: list[str] = []
        for line in t.split("\n"):
            line = re.sub(r"[ ]+", " ", line).strip()
            line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
            cleaned_lines.append(line)
        t = "\n".join(cleaned_lines)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
    else:
        t = re.sub(r"\s+", " ", t).strip()
        t = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", t)
    return t


def split_units(clean_text: str) -> list[str]:
    """Split cleaned text into paragraphs, then sentence units on `(?<=[.!?])\\s+`."""
    if not clean_text:
        return []
    units: list[str] = []
    for para in re.split(r"\n+", clean_text):
        para = para.strip()
        if not para:
            continue
        for sent in _SENT_SPLIT_RE.split(para):
            sent = sent.strip()
            if sent:
                units.append(sent)
    return units


def split_long_unit_by_clause(unit: str, max_chars: int = 210) -> list[str]:
    """Split a long sentence on `(?<=[,;:])\\s+` and greedily pack clauses up to `max_chars`."""
    unit = re.sub(r"\s+", " ", (unit or "")).strip()
    if not unit:
        return []
    if len(unit) <= max_chars:
        return [unit]
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(unit) if c.strip()]
    if len(clauses) <= 1:
        return [unit]

    packed: list[str] = []
    cur = clauses[0]
    for clause in clauses[1:]:
        if len(cur) + 1 + len(clause) <= max_chars:
            cur = f"{cur} {clause}"
        else:
            packed.append(cur)
            cur = clause
    packed.append(cur)
    return packed


def romanize_twi_word(word: str, vocab: dict[str, int]) -> str:
    """Romanize a Twi word (`ɛ->e`, `ɔ->o`, `ↄ->o`, lowercase) keeping only valid CTC vocab chars."""
    w = unicodedata.normalize("NFC", word or "").lower().translate(_ROMANIZE_MAP)
    # Strip combining diacritics so accented vowels map cleanly to base Latin letters
    w = "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c))
    w = w.translate(_ROMANIZE_MAP)
    return "".join(c for c in w if c in vocab and c not in _CTC_SPECIAL_CHARS)


def ctc_forced_align(
    emission: np.ndarray,
    words: list[str],
    vocab: dict[str, int],
    blank_id: int,
) -> list[dict[str, Any]] | None:
    """Vectorized NumPy Viterbi CTC forced alignment (2N+1 states: blanks even, chars odd).

    Args:
        emission: `(T, V)` array of log-probabilities per frame.
        words: List of word strings to align.
        vocab: Token-to-ID mapping.
        blank_id: CTC blank token ID.

    Returns:
        List of per-word dicts `{word, rom, start_frame, end_frame, score}` (same length as
        `words`, with half-open `[start_frame, end_frame)` frame spans), or `None` if alignment
        is impossible.
    """
    em = np.asarray(emission, dtype=np.float64)
    if em.ndim != 2 or em.shape[0] == 0 or em.shape[1] == 0 or not words:
        return None
    T = int(em.shape[0])

    # Build romanized character token sequence and per-word character spans
    tokens: list[int] = []
    word_entries: list[tuple[int, str, str, int, int]] = []  # (orig_idx, word, rom, c_start, c_end)
    for idx, w in enumerate(words):
        rom = romanize_twi_word(w, vocab)
        c_start = len(tokens)
        for ch in rom:
            tokens.append(int(vocab[ch]))
        c_end = len(tokens)
        word_entries.append((idx, w, rom, c_start, c_end))

    N = len(tokens)
    if N == 0:
        return None

    tok_arr = np.asarray(tokens, dtype=np.int64)
    min_frames = N + (int(np.sum(tok_arr[1:] == tok_arr[:-1])) if N > 1 else 0)
    if T < min_frames:
        return None

    S = 2 * N + 1
    state_tokens = np.full(S, int(blank_id), dtype=np.int64)
    state_tokens[1::2] = tok_arr

    # Blank-skip transition (s-2 -> s) is allowed only for odd s >= 3 when adjacent chars differ
    skip_allowed = np.zeros(S, dtype=bool)
    if N > 1:
        skip_allowed[3::2] = tok_arr[1:] != tok_arr[:-1]

    neg_inf = -1e30
    prev = np.full(S, neg_inf, dtype=np.float64)
    prev[0] = em[0, blank_id]
    prev[1] = em[0, tok_arr[0]]

    # Backpointer offsets: 0 = stay (s), 1 = from s-1, 2 = from s-2
    backptr = np.zeros((T, S), dtype=np.int8)
    step1 = np.empty(S, dtype=np.float64)
    step2 = np.empty(S, dtype=np.float64)

    for t in range(1, T):
        step1[0] = neg_inf
        step1[1:] = prev[:-1]

        step2[:2] = neg_inf
        step2[2:] = np.where(skip_allowed[2:], prev[:-2], neg_inf)

        best = prev.copy()
        bp = np.zeros(S, dtype=np.int8)

        m1 = step1 > best
        best[m1] = step1[m1]
        bp[m1] = 1

        m2 = step2 > best
        best[m2] = step2[m2]
        bp[m2] = 2

        backptr[t] = bp
        prev = best + em[t, state_tokens]

    # Final state must be either last character (S-2) or trailing blank (S-1)
    end_state = S - 1 if prev[S - 1] >= prev[S - 2] else S - 2
    if prev[end_state] <= neg_inf * 0.5:
        return None

    path = np.empty(T, dtype=np.int32)
    s = int(end_state)
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t > 0:
            s -= int(backptr[t, s])

    # Extract per-character first/last frame via vectorized search on non-decreasing odd states
    char_start = np.full(N, -1, dtype=np.int32)
    char_end = np.full(N, -1, dtype=np.int32)
    odd_mask = (path & 1) == 1
    odd_frames = np.nonzero(odd_mask)[0]
    odd_chars = (path[odd_frames] - 1) >> 1
    if len(odd_frames) == 0:
        return None

    # Find boundaries where character index changes along the aligned path
    change_idx = np.nonzero(np.concatenate(([True], odd_chars[1:] != odd_chars[:-1])))[0]
    for pos_i, start_pos in enumerate(change_idx):
        c_idx = int(odd_chars[start_pos])
        end_pos = int(change_idx[pos_i + 1] - 1) if pos_i + 1 < len(change_idx) else len(odd_frames) - 1
        char_start[c_idx] = int(odd_frames[start_pos])
        char_end[c_idx] = int(odd_frames[end_pos]) + 1

    if np.any(char_start < 0):
        return None

    frame_em_scores = em[np.arange(T), state_tokens[path]]

    aligned: list[dict[str, Any] | None] = [None] * len(words)
    for orig_idx, w, rom, c_start, c_end in word_entries:
        if c_end > c_start:
            sf = int(char_start[c_start])
            ef = int(char_end[c_end - 1])
            s_lo = 2 * c_start + 1
            s_hi = 2 * (c_end - 1) + 1
            seg_path = path[sf:ef]
            word_char_mask = ((seg_path & 1) == 1) & (seg_path >= s_lo) & (seg_path <= s_hi)
            scores = frame_em_scores[sf:ef][word_char_mask]
            mean_score = float(np.mean(scores)) if len(scores) else 0.0
            aligned[orig_idx] = {
                "word": w,
                "rom": rom,
                "start_frame": sf,
                "end_frame": ef,
                "score": mean_score,
            }

    # Interpolate any empty-romanization tokens (e.g. standalone symbol/number) from neighbors
    for idx in range(len(words)):
        if aligned[idx] is not None:
            continue
        prev_item = next((aligned[j] for j in range(idx - 1, -1, -1) if aligned[j] is not None), None)
        next_item = next((aligned[j] for j in range(idx + 1, len(words)) if aligned[j] is not None), None)
        if prev_item is not None and next_item is not None:
            sf = int(prev_item["end_frame"])
            ef = max(sf, int(next_item["start_frame"]))
        elif prev_item is not None:
            sf = ef = int(prev_item["end_frame"])
        elif next_item is not None:
            sf = ef = int(next_item["start_frame"])
        else:
            sf = ef = 0
        aligned[idx] = {
            "word": words[idx],
            "rom": "",
            "start_frame": sf,
            "end_frame": ef,
            "score": 0.0,
        }

    return [x for x in aligned if x is not None]


def greedy_decode_segment(
    emission_seg: np.ndarray,
    id2tok: dict[int, str],
    blank_id: int,
) -> str:
    """CTC greedy decode (argmax -> collapse repeats -> strip blank & special tokens)."""
    em = np.asarray(emission_seg)
    if em.ndim != 2 or em.shape[0] == 0:
        return ""
    ids = np.argmax(em, axis=-1)
    out: list[str] = []
    prev_id = -1
    for tok_id_raw in ids:
        tok_id = int(tok_id_raw)
        if tok_id == prev_id:
            continue
        prev_id = tok_id
        if tok_id == blank_id:
            continue
        tok = id2tok.get(tok_id, "")
        if tok == "|":
            out.append(" ")
        elif tok and tok not in _CTC_SPECIAL_TOKS:
            out.append(tok)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def char_edit_distance(a: str, b: str) -> int:
    """Exact Levenshtein character edit distance (O(min(len(a), len(b))) memory)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def romanized_ctc_cer(
    emission_seg: np.ndarray,
    text: str,
    vocab: dict[str, int],
    id2tok: dict[int, str],
    blank_id: int,
) -> float:
    """Space-insensitive romanized character error rate between greedy CTC decode and `text`."""
    ref_rom = "".join(romanize_twi_word(w, vocab) for w in (text or "").split())
    if not ref_rom:
        return 1.0
    hyp_raw = greedy_decode_segment(emission_seg, id2tok, blank_id)
    hyp_rom = "".join(romanize_twi_word(w, vocab) for w in hyp_raw.split())
    return float(char_edit_distance(ref_rom, hyp_rom)) / float(len(ref_rom))


class MMSForcedAligner:
    """Sliding-window CTC forced aligner backed by `MahmoudAshraf/mms-300m-1130-forced-aligner`."""

    def __init__(
        self,
        model_id: str = DEFAULT_ALIGNER_MODEL,
        device: str = "auto",
        lazy: bool = True,
    ):
        self.model_id = model_id
        self.requested_device = device
        self.device: str = device
        self.sr = ALIGNER_SR
        self.model = None
        self.tokenizer = None
        self.vocab: dict[str, int] = {}
        self.id2tok: dict[int, str] = {}
        self.blank_id: int = 0
        self.dtype = None
        if not lazy:
            self.load()

    def load(self) -> "MMSForcedAligner":
        if self.model is not None:
            return self
        import torch
        from transformers import AutoModelForCTC, AutoTokenizer

        if self.requested_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(self.requested_device)

        if self.device.startswith("cuda") and torch.cuda.is_available():
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCTC.from_pretrained(self.model_id).to(
            device=self.device, dtype=self.dtype
        ).eval()

        self.vocab = {str(k): int(v) for k, v in self.tokenizer.get_vocab().items()}
        self.id2tok = {v: k for k, v in self.vocab.items()}
        pad_id = getattr(self.model.config, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "pad_token_id", 0)
        self.blank_id = int(pad_id if pad_id is not None else 0)
        return self

    def _infer_window(self, seg: np.ndarray) -> np.ndarray:
        import torch

        self.load()
        seg = np.asarray(seg, dtype=np.float32).reshape(-1)
        # Standard Wav2Vec2/MMS zero-mean unit-variance normalization
        std = float(np.std(seg))
        if std > 1e-6:
            seg = (seg - float(np.mean(seg))) / math.sqrt(float(np.var(seg)) + 1e-7)
        inp = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
        inp = inp.to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            logits = self.model(inp).logits[0]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
        return log_probs.cpu().numpy().astype(np.float32)

    def get_emissions(
        self,
        wav_16k: np.ndarray,
        window_sec: float = 30.0,
        overlap_sec: float = 2.0,
    ) -> np.ndarray:
        """Compute `(T, V)` log-softmax CTC emissions using 30 s sliding windows with 2 s overlap."""
        self.load()
        wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if len(wav) == 0:
            return np.zeros((0, len(self.vocab)), dtype=np.float32)

        win_samples = max(1, int(round(window_sec * self.sr)))
        ov_samples = max(0, min(win_samples // 2, int(round(overlap_sec * self.sr))))
        stride_samples = max(1, win_samples - ov_samples)

        if len(wav) <= win_samples:
            return self._infer_window(wav)

        pieces: list[np.ndarray] = []
        start = 0
        total = len(wav)
        min_seg_samples = int(0.1 * self.sr)

        while start < total:
            end = min(total, start + win_samples)
            is_first = start == 0
            is_last = end >= total
            seg = wav[start:end]
            seg_len = len(seg)
            if seg_len < min_seg_samples and pieces:
                break

            em = self._infer_window(seg)
            t_c = int(em.shape[0])
            if t_c == 0:
                if is_last:
                    break
                start += stride_samples
                continue

            fps = t_c / (seg_len / float(self.sr))
            half_ov_frames = int(round((ov_samples / (2.0 * self.sr)) * fps))

            trim_l = 0 if is_first else min(half_ov_frames, max(0, t_c - 1))
            trim_r = t_c if is_last else max(trim_l + 1, t_c - half_ov_frames)
            pieces.append(em[trim_l:trim_r])

            if is_last:
                break
            start += stride_samples

        if not pieces:
            return np.zeros((0, len(self.vocab)), dtype=np.float32)
        return np.concatenate(pieces, axis=0)


def compute_rms_db_10ms(wav: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Compute 10 ms frame RMS energy in dBFS. Returns `(f_db, frame_dt)`."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = max(1, int(round(sr * 0.01)))
    frame_dt = hop / float(sr)
    if len(y) == 0:
        return np.array([-120.0], dtype=np.float32), frame_dt
    n_frames = len(y) // hop
    if n_frames == 0:
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
        return np.array([20.0 * math.log10(rms)], dtype=np.float32), frame_dt
    frames = y[: n_frames * hop].reshape(n_frames, hop).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    f_db = (20.0 * np.log10(rms)).astype(np.float32)
    return f_db, frame_dt


def find_silence_midpoint(
    f_db: np.ndarray,
    frame_dt: float,
    t_lo: float,
    t_hi: float,
    speech_thr: float,
) -> tuple[float, float]:
    """Find the midpoint of the longest silent run (`<= speech_thr`) inside `[t_lo, t_hi]`.

    Returns `(cut_time_sec, half_run_margin_ms)`. Falls back to the minimum-energy frame
    inside `[t_lo, t_hi]` with `margin_ms = 0.0` when no frame falls below `speech_thr`.
    """
    if t_hi <= t_lo or len(f_db) == 0 or frame_dt <= 0:
        return float(0.5 * (t_lo + t_hi)), 0.0

    i_lo = max(0, int(math.floor(t_lo / frame_dt)))
    i_hi = min(len(f_db), int(math.ceil(t_hi / frame_dt)))
    if i_hi <= i_lo:
        return float(0.5 * (t_lo + t_hi)), 0.0

    seg = f_db[i_lo:i_hi]
    silent = seg <= float(speech_thr)

    best_len = 0
    best_start = 0
    best_end = 0
    mid_rel = 0.5 * len(seg)

    cur_start = -1
    for idx, is_sil in enumerate(silent):
        if is_sil and cur_start < 0:
            cur_start = idx
        elif not is_sil and cur_start >= 0:
            run_len = idx - cur_start
            cur_mid = 0.5 * (cur_start + idx)
            best_mid = 0.5 * (best_start + best_end)
            if run_len > best_len or (run_len == best_len and abs(cur_mid - mid_rel) < abs(best_mid - mid_rel)):
                best_len = run_len
                best_start, best_end = cur_start, idx
            cur_start = -1
    if cur_start >= 0:
        run_len = len(seg) - cur_start
        cur_mid = 0.5 * (cur_start + len(seg))
        best_mid = 0.5 * (best_start + best_end)
        if run_len > best_len or (run_len == best_len and abs(cur_mid - mid_rel) < abs(best_mid - mid_rel)):
            best_len = run_len
            best_start, best_end = cur_start, len(seg)

    if best_len > 0:
        cut_t = (i_lo + 0.5 * (best_start + best_end)) * frame_dt
        cut_t = min(max(cut_t, t_lo), t_hi)
        margin_ms = 0.5 * best_len * frame_dt * 1000.0
        return float(cut_t), float(margin_ms)

    min_rel = int(np.argmin(seg))
    cut_t = (i_lo + min_rel + 0.5) * frame_dt
    cut_t = min(max(cut_t, t_lo), t_hi)
    return float(cut_t), 0.0


def normalize_loudness(
    wav: np.ndarray,
    target_rms_dbfs: float = -24.0,
    peak_limit_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalize active speech RMS (frames >= -50 dBFS if present) to `target_rms_dbfs`
    with a distortion-free peak ceiling at `peak_limit_dbfs`."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(y) == 0:
        return y.copy()

    frame_len = min(240, len(y))
    n_frames = len(y) // frame_len
    if n_frames > 0:
        frames = y[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms)
        active = frame_db >= -50.0
        if np.any(active):
            active_rms = float(np.sqrt(np.mean(frames[active] ** 2)))
        else:
            active_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    else:
        active_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))

    if active_rms <= 1e-9:
        return y.copy()

    target_rms = 10.0 ** (float(target_rms_dbfs) / 20.0)
    peak_limit = 10.0 ** (float(peak_limit_dbfs) / 20.0)

    y_out = y.astype(np.float64) * (target_rms / active_rms)
    peak = float(np.max(np.abs(y_out)))
    if peak > peak_limit and peak > 0.0:
        y_out = y_out * (peak_limit / peak)
    y_out = np.clip(y_out, -peak_limit, peak_limit)
    return np.ascontiguousarray(y_out, dtype=np.float32)


def _resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if int(orig_sr) == int(target_sr) or len(y) == 0:
        return np.ascontiguousarray(y, dtype=np.float32)
    g = math.gcd(int(orig_sr), int(target_sr))
    out = resample_poly(y, int(target_sr) // g, int(orig_sr) // g)
    return np.ascontiguousarray(out, dtype=np.float32)


def _split_oversized_unit(
    unit_words: list[dict[str, Any]],
    em_frame_dt: float,
    f_db: np.ndarray,
    rms_dt: float,
    speech_thr: float,
    max_chunk_sec: float,
    pad_sec: float,
) -> list[dict[str, Any]]:
    """Recursively split a single unit exceeding `max_chunk_sec` at the internal pause
    nearest the midpoint so each resulting sub-unit fits `<= max_chunk_sec`."""
    if not unit_words:
        return []
    t_start = unit_words[0]["start_frame"] * em_frame_dt
    t_end = unit_words[-1]["end_frame"] * em_frame_dt
    padded_dur = (t_end - t_start) + 2.0 * pad_sec

    if padded_dur <= max_chunk_sec or len(unit_words) < 2:
        return [
            {
                "text": " ".join(w["word"] for w in unit_words),
                "t_start": t_start,
                "t_end": t_end,
                "words": unit_words,
            }
        ]

    dur = max(1e-6, t_end - t_start)
    t_mid = 0.5 * (t_start + t_end)
    lo_band = t_start + 0.15 * dur
    hi_band = t_end - 0.15 * dur

    best_idx = -1
    best_score = -1e18
    for j in range(1, len(unit_words)):
        t_a = unit_words[j - 1]["end_frame"] * em_frame_dt
        t_b = unit_words[j]["start_frame"] * em_frame_dt
        cut_t, margin_ms = find_silence_midpoint(f_db, rms_dt, min(t_a, t_b), max(t_a, t_b), speech_thr)
        in_band_bonus = 200.0 if (lo_band <= cut_t <= hi_band) else 0.0
        dist_penalty = abs(cut_t - t_mid) / dur * 150.0
        score = in_band_bonus + min(margin_ms, 300.0) - dist_penalty
        if score > best_score:
            best_score = score
            best_idx = j

    if best_idx <= 0 or best_idx >= len(unit_words):
        best_idx = len(unit_words) // 2

    left = _split_oversized_unit(
        unit_words[:best_idx], em_frame_dt, f_db, rms_dt, speech_thr, max_chunk_sec, pad_sec
    )
    right = _split_oversized_unit(
        unit_words[best_idx:], em_frame_dt, f_db, rms_dt, speech_thr, max_chunk_sec, pad_sec
    )
    return left + right


def chunk_and_clean_waxal_clip(
    wav: np.ndarray,
    sr: int,
    raw_text: str,
    clip_id: str,
    aligner,
    *,
    target_sr: int = 24000,
    max_chunk_sec: float = 20.0,
    min_chunk_sec: float = 1.0,
    pad_sec: float = 0.12,
    max_ctc_cer: float = 0.45,
    target_rms_dbfs: float = -24.0,
    peak_limit_dbfs: float = -1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Clean text, CTC-align, trim click-contaminated edge silence, chunk strictly <= max_chunk_sec,
    quality-gate by duration and greedy CTC CER, resample to target_sr, and normalize loudness."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1).astype(np.float32)
    sr_i = int(sr)
    raw_dur = float(len(y) / sr_i) if (len(y) > 0 and sr_i > 0) else 0.0

    clip_stats: dict[str, Any] = {
        "clip_id": str(clip_id),
        "raw_dur": round(raw_dur, 4),
        "kept_dur": 0.0,
        "n_units": 0,
        "n_chunks_candidate": 0,
        "n_chunks_kept": 0,
        "n_dropped_dur": 0,
        "n_dropped_cer": 0,
        "align_failed": False,
    }

    if raw_dur <= 0.0:
        clip_stats["align_failed"] = True
        return [], clip_stats

    cleaned = clean_waxal_text(raw_text, keep_newlines=True)
    if not cleaned:
        clip_stats["align_failed"] = True
        return [], clip_stats

    raw_units = split_units(cleaned)
    text_units: list[str] = []
    for u in raw_units:
        text_units.extend(split_long_unit_by_clause(u, max_chars=210))

    words: list[str] = []
    unit_ranges: list[tuple[int, int]] = []
    for u in text_units:
        u_words = u.split()
        if not u_words:
            continue
        start_w = len(words)
        words.extend(u_words)
        unit_ranges.append((start_w, len(words)))

    if not words:
        clip_stats["align_failed"] = True
        return [], clip_stats

    wav_16k = _resample_audio(y, sr_i, ALIGNER_SR)
    em_out = aligner.get_emissions(wav_16k)
    if isinstance(em_out, tuple):
        emission, em_frame_dt = em_out[0], float(em_out[1])
    else:
        emission = em_out
        em_frame_dt = (len(wav_16k) / float(ALIGNER_SR)) / float(emission.shape[0]) if len(emission) > 0 else 0.02

    aligned = ctc_forced_align(emission, words, aligner.vocab, aligner.blank_id)
    if aligned is None:
        clip_stats["align_failed"] = True
        return [], clip_stats

    f_db, rms_dt = compute_rms_db_10ms(y, sr_i)
    p95 = float(np.percentile(f_db, 95))
    p10 = float(np.percentile(f_db, 10))
    speech_thr = max(p95 - 28.0, p10 + 12.0, -52.0)

    eff_max = min(float(max_chunk_sec), 29.8)
    hard_max = min(float(max_chunk_sec) + 0.5, 29.8)

    # Expand any unit that still exceeds eff_max by splitting at internal word pauses
    units: list[dict[str, Any]] = []
    for w_start, w_end in unit_ranges:
        u_words = aligned[w_start:w_end]
        units.extend(
            _split_oversized_unit(
                u_words,
                em_frame_dt=em_frame_dt,
                f_db=f_db,
                rms_dt=rms_dt,
                speech_thr=speech_thr,
                max_chunk_sec=eff_max,
                pad_sec=pad_sec,
            )
        )
    clip_stats["n_units"] = len(units)
    if not units:
        clip_stats["align_failed"] = True
        return [], clip_stats

    # Greedily pack consecutive units so each chunk's padded duration <= eff_max
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = [units[0]]
    for u in units[1:]:
        cand_start = max(0.0, cur[0]["t_start"] - pad_sec)
        cand_end = min(raw_dur, u["t_end"] + pad_sec)
        if (cand_end - cand_start) <= eff_max:
            cur.append(u)
        else:
            groups.append(cur)
            cur = [u]
    groups.append(cur)

    # Compute exact cut boundaries (edge silence trimmed to pad_sec; internal cuts snapped to silence midpoint)
    n_groups = len(groups)
    starts = [0.0] * n_groups
    ends = [0.0] * n_groups
    cut_margins_ms: list[float] = []

    starts[0] = max(0.0, groups[0][0]["t_start"] - pad_sec)
    ends[-1] = min(raw_dur, groups[-1][-1]["t_end"] + pad_sec)

    def _is_silent_at(t_sec: float) -> bool:
        if len(f_db) == 0 or rms_dt <= 0:
            return False
        idx = min(len(f_db) - 1, max(0, int(round(t_sec / rms_dt))))
        return bool(f_db[idx] <= speech_thr)

    for g_idx in range(n_groups - 1):
        t_prev_end = groups[g_idx][-1]["t_end"]
        t_next_start = groups[g_idx + 1][0]["t_start"]
        if t_next_start >= t_prev_end:
            cut_t, margin_ms = find_silence_midpoint(f_db, rms_dt, t_prev_end, t_next_start, speech_thr)
            end_cand = cut_t
            start_cand = cut_t
            if (t_next_start - t_prev_end) > 2.0 * pad_sec:
                # Trim excessive dead air to pad_sec only when the trimmed point is itself silent
                trim_end = min(cut_t, t_prev_end + pad_sec)
                if _is_silent_at(trim_end):
                    end_cand = trim_end
                trim_start = max(cut_t, t_next_start - pad_sec)
                if _is_silent_at(trim_start):
                    start_cand = trim_start
            # Never allow internal pause snapping to push a chunk beyond eff_max
            if end_cand - starts[g_idx] > eff_max:
                end_cand = max(t_prev_end, starts[g_idx] + eff_max)
            ends[g_idx] = end_cand
            starts[g_idx + 1] = start_cand
        else:
            mid_t = 0.5 * (t_prev_end + t_next_start)
            ends[g_idx] = mid_t
            starts[g_idx + 1] = mid_t
            margin_ms = 0.0
        cut_margins_ms.append(float(margin_ms))

    clip_stats["n_chunks_candidate"] = n_groups
    chunks: list[dict[str, Any]] = []
    out_idx = 0

    for g_idx, group in enumerate(groups):
        c_start = max(0.0, min(starts[g_idx], raw_dur))
        c_end = max(c_start, min(ends[g_idx], raw_dur))
        dur = c_end - c_start

        if dur < min_chunk_sec or dur > hard_max:
            clip_stats["n_dropped_dur"] += 1
            continue

        chunk_text = clean_waxal_text(" ".join(u["text"] for u in group), keep_newlines=False)
        if not chunk_text:
            clip_stats["n_dropped_cer"] += 1
            continue

        em_i0 = max(0, int(math.floor(c_start / em_frame_dt)))
        em_i1 = min(int(emission.shape[0]), int(math.ceil(c_end / em_frame_dt)))
        cer = romanized_ctc_cer(
            emission[em_i0:em_i1],
            chunk_text,
            aligner.vocab,
            aligner.id2tok,
            aligner.blank_id,
        )
        if cer > max_ctc_cer:
            clip_stats["n_dropped_cer"] += 1
            continue

        s0 = max(0, int(round(c_start * sr_i)))
        s1 = min(len(y), int(round(c_end * sr_i)))
        seg_wav = _resample_audio(y[s0:s1], sr_i, target_sr)
        seg_wav = normalize_loudness(
            seg_wav,
            target_rms_dbfs=target_rms_dbfs,
            peak_limit_dbfs=peak_limit_dbfs,
        )
        actual_dur = len(seg_wav) / float(target_sr)
        if actual_dur < min_chunk_sec or actual_dur > hard_max:
            clip_stats["n_dropped_dur"] += 1
            continue

        # Report internal silence margin touching this chunk (or edge pad margin for 1-chunk clips)
        touching_margins: list[float] = []
        if g_idx > 0:
            touching_margins.append(cut_margins_ms[g_idx - 1])
        if g_idx < n_groups - 1:
            touching_margins.append(cut_margins_ms[g_idx])
        if touching_margins:
            margin_ms = float(min(touching_margins))
        else:
            lead_m = max(0.0, group[0]["t_start"] - c_start) * 1000.0
            trail_m = max(0.0, c_end - group[-1]["t_end"]) * 1000.0
            margin_ms = float(min(lead_m, trail_m))

        chunks.append(
            {
                "chunk_id": f"{clip_id}_c{out_idx:02d}",
                "text": chunk_text,
                "wav": seg_wav,
                "dur": round(actual_dur, 4),
                "ctc_cer": round(float(cer), 4),
                "margin_ms": round(margin_ms, 1),
                "orig_id": str(clip_id),
            }
        )
        out_idx += 1

    clip_stats["n_chunks_kept"] = len(chunks)
    clip_stats["kept_dur"] = round(sum(c["dur"] for c in chunks), 4)
    return chunks, clip_stats


# ---------------------------------------------------------------------------
# Generic clean dataset exporter (16/24/44.1 kHz WAV/FLAC, VoxCPM JSONL, tar cache)
# ---------------------------------------------------------------------------
DEFAULT_VOXCPM_LANG_TAG = "<|lang:twi-asante|>"
CLEAN_DATASET_SCHEMA_VERSION = 1


def format_lang_tag_prefix(lang_tag: str | None) -> str:
    """Format an optional VoxCPM language tag prefix (e.g. `'<|lang:twi-asante|> '`)."""
    if not lang_tag:
        return ""
    tag = str(lang_tag).strip()
    if not tag:
        return ""
    if tag.startswith("<|") and tag.endswith("|>"):
        return f"{tag} "
    return f"<|lang:{tag}|> "


_LEADING_LANG_TAG_RE = re.compile(r"^(?:<\|[^|>]+\|>\s*)+")


def _normalize_extra_excluded_ids(
    extra_excluded_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Normalize optional extra clip ID exclusions (supports repeatable/comma-separated items)."""
    if not extra_excluded_ids:
        return []
    out: set[str] = set()
    for item in extra_excluded_ids:
        if item is None:
            continue
        for piece in str(item).split(","):
            val = piece.strip()
            if val and val not in EXCLUDED_WAXAL_TWI_IDS:
                out.add(val)
    return sorted(out)


def compute_clean_dataset_fingerprint(
    *,
    target_sr: int = 16000,
    audio_format: str = "wav",
    lang_tag: str | None = DEFAULT_VOXCPM_LANG_TAG,
    val_per_speaker: int = 30,
    split_seed: int = 42,
    max_chunk_sec: float = 20.0,
    min_chunk_sec: float = 1.0,
    pad_sec: float = 0.12,
    max_ctc_cer: float = 0.45,
    target_rms_dbfs: float = -24.0,
    peak_limit_dbfs: float = -1.0,
    drop_fante: bool = False,
    limit: int = 0,
    extra_excluded_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
) -> str:
    """Deterministic SHA-256 fingerprint for validating Drive-cached clean dataset tars."""
    payload: dict[str, Any] = {
        "schema_version": CLEAN_DATASET_SCHEMA_VERSION,
        "source": WAXAL_TWI_REPO,
        "parquet_files": list(WAXAL_TWI_PARQUET_FILES),
        "excluded_ids": sorted(EXCLUDED_WAXAL_TWI_IDS),
        "target_sr": int(target_sr),
        "audio_format": str(audio_format).strip().lower(),
        "lang_tag": str(lang_tag or "").strip(),
        "val_per_speaker": int(val_per_speaker),
        "split_seed": int(split_seed),
        "max_chunk_sec": round(float(max_chunk_sec), 4),
        "min_chunk_sec": round(float(min_chunk_sec), 4),
        "pad_sec": round(float(pad_sec), 4),
        "max_ctc_cer": round(float(max_ctc_cer), 4),
        "target_rms_dbfs": round(float(target_rms_dbfs), 4),
        "peak_limit_dbfs": round(float(peak_limit_dbfs), 4),
        "drop_fante": bool(drop_fante),
        "limit": int(limit),
    }
    extra_ids = _normalize_extra_excluded_ids(extra_excluded_ids)
    if extra_ids:
        payload["extra_excluded_ids"] = extra_ids
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _write_text_atomic(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> Path:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    content = ("\n".join(lines) + "\n") if lines else ""
    return _write_text_atomic(path, content)


def _voxcpm_manifest_row(record: dict[str, Any], abs_audio_path: str) -> dict[str, Any]:
    """Emit strict VoxCPM v1 JSONL row: omits `ref_audio`, always sets `dataset_id: 0`."""
    return {
        "audio": str(abs_audio_path),
        "text": str(record["text"]),
        "duration": round(float(record["duration"]), 4),
        "dataset_id": 0,
    }


def split_chunks_by_speaker_and_orig_id(
    records: list[dict[str, Any]],
    *,
    val_per_speaker: int = 30,
    split_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Speaker-stratified train/val split grouped strictly by `orig_id` (zero parent-clip leakage).

    Every chunk sharing an `orig_id` is assigned to the same split. Always preserves at least
    one `orig_id` group per speaker in train when a speaker has >= 1 group.
    """
    if not records:
        return [], []
    if int(val_per_speaker) <= 0:
        for r in records:
            r["split"] = "train"
        return list(records), []

    # Group chunks by orig_id first (preserving deterministic order)
    by_orig: dict[str, list[dict[str, Any]]] = {}
    orig_speaker: dict[str, str] = {}
    for rec in records:
        oid = str(rec["orig_id"])
        spk = str(rec.get("speaker_id", "unknown"))
        by_orig.setdefault(oid, []).append(rec)
        orig_speaker.setdefault(oid, spk)

    # Group orig_ids by speaker
    spk_to_origs: dict[str, list[str]] = {}
    for oid, spk in orig_speaker.items():
        spk_to_origs.setdefault(spk, []).append(oid)

    rng = random.Random(int(split_seed))
    val_orig_ids: set[str] = set()

    for spk in sorted(spk_to_origs):
        origs = sorted(spk_to_origs[spk])
        if len(origs) <= 1:
            # Never starve train of a speaker's sole parent clip
            continue
        rng.shuffle(origs)
        total_spk_chunks = sum(len(by_orig[oid]) for oid in origs)
        # Keep healthy train share even on small synthetic test fixtures
        if int(val_per_speaker) >= total_spk_chunks * 0.5:
            target_val = max(1, int(round(total_spk_chunks * 0.25)))
        else:
            target_val = int(val_per_speaker)

        val_count = 0
        for idx, oid in enumerate(origs):
            remaining_after = len(origs) - (idx + 1)
            if remaining_after < 1:
                break  # keep at least 1 orig_id in train
            g_size = len(by_orig[oid])
            if val_count == 0:
                val_orig_ids.add(oid)
                val_count += g_size
                if val_count >= target_val:
                    break
            elif val_count + g_size <= target_val:
                val_orig_ids.add(oid)
                val_count += g_size
                if val_count >= target_val:
                    break
            else:
                # Pick this group only if it gets strictly closer to target_val without taking all train
                if (val_count + g_size - target_val) < (target_val - val_count):
                    val_orig_ids.add(oid)
                    val_count += g_size
                break

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for rec in records:
        if str(rec["orig_id"]) in val_orig_ids:
            rec["split"] = "val"
            val_recs.append(rec)
        else:
            rec["split"] = "train"
            train_recs.append(rec)

    train_oids = {str(r["orig_id"]) for r in train_recs}
    val_oids = {str(r["orig_id"]) for r in val_recs}
    if not train_oids.isdisjoint(val_oids):
        raise AssertionError(f"orig_id leakage between train and val: {train_oids & val_oids}")
    return train_recs, val_recs


def _validate_tar_member(member: tarfile.TarInfo, out_dir_resolved: Path) -> Path:
    """Reject path traversal, absolute paths, and non-regular/non-dir tar members."""
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Disallowed tar member type (symlink/link/special): {member.name!r}")
    name = member.name
    if not name or name.startswith("/") or name.startswith("\\"):
        raise ValueError(f"Absolute path in tar archive: {name!r}")
    norm_parts = Path(name.replace("\\", "/")).parts
    if any(part == ".." for part in norm_parts):
        raise ValueError(f"Path traversal in tar archive: {name!r}")
    dest = (out_dir_resolved / Path(*norm_parts)).resolve()
    try:
        dest.relative_to(out_dir_resolved)
    except ValueError as exc:
        raise ValueError(f"Tar member escapes output directory: {name!r}") from exc
    return dest


def save_clean_dataset_tar(dataset_dir: Path | str, tar_path: Path | str) -> Path:
    """Atomically archive a prepared clean dataset (`wavs/`, JSONLs, `prep_stats.json`) to a single `.tar`."""
    dataset_dir = Path(dataset_dir)
    tar_path = Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_name(tar_path.name + ".tmp")

    required_files = ("prep_stats.json", "manifest_full.jsonl", "train.jsonl", "val.jsonl")
    for req in required_files:
        if not (dataset_dir / req).is_file():
            raise FileNotFoundError(f"Cannot archive clean dataset; missing {dataset_dir / req}")

    try:
        with tarfile.open(tmp_tar, "w") as tf:
            for fname in (*required_files, "sources.json"):
                fp = dataset_dir / fname
                if fp.is_file():
                    tf.add(fp, arcname=fname, recursive=False)
            wav_dir = dataset_dir / "wavs"
            if wav_dir.is_dir():
                for w in sorted(wav_dir.iterdir()):
                    if w.is_file() and not w.name.endswith(".tmp") and ".tmp." not in w.name:
                        tf.add(w, arcname=f"wavs/{w.name}", recursive=False)
        os.replace(tmp_tar, tar_path)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        raise
    return tar_path


def _regenerate_local_manifests(out_dir: Path) -> tuple[int, int]:
    """Rewrite `manifest_full.jsonl`, `train.jsonl`, and `val.jsonl` with resolved local absolute paths."""
    out_resolved = out_dir.resolve()
    full_path = out_resolved / "manifest_full.jsonl"
    raw_lines = [ln for ln in full_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    updated_full: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for ln in raw_lines:
        rec = json.loads(ln)
        rel_audio = rec.get("rel_audio")
        if not rel_audio:
            rel_audio = f"wavs/{Path(rec['audio']).name}"
            rec["rel_audio"] = rel_audio
        abs_path = (out_resolved / rel_audio).resolve()
        if not abs_path.is_file():
            raise FileNotFoundError(f"Restored tar missing audio file referenced by manifest: {abs_path}")
        abs_posix = abs_path.as_posix()
        rec["audio"] = abs_posix
        rec["dataset_id"] = 0
        rec.pop("ref_audio", None)
        updated_full.append(rec)

        row = _voxcpm_manifest_row(rec, abs_posix)
        if rec.get("split") == "val":
            val_rows.append(row)
        else:
            train_rows.append(row)

    _write_jsonl_atomic(out_resolved / "manifest_full.jsonl", updated_full)
    _write_jsonl_atomic(out_resolved / "train.jsonl", train_rows)
    _write_jsonl_atomic(out_resolved / "val.jsonl", val_rows)
    return len(train_rows), len(val_rows)


def restore_clean_dataset_tar(
    tar_path: Path | str,
    out_dir: Path | str,
    *,
    expected_fingerprint: str | None = None,
) -> dict[str, Any] | None:
    """Validate fingerprint & path safety of a cached clean dataset tar, extract to `out_dir`,
    and regenerate local absolute-path JSONLs.

    Returns `prep_stats` dict on cache hit, or `None` on missing/corrupt/fingerprint-mismatch tar.
    Raises `ValueError` immediately if any tar member attempts path traversal or uses symlinks.
    """
    tar_path = Path(tar_path)
    out_dir = Path(out_dir)
    if not tar_path.is_file():
        return None

    out_resolved = out_dir.resolve()
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            members = tf.getmembers()
            # 1. Path traversal & member-type check BEFORE reading/extracting anything
            for m in members:
                _validate_tar_member(m, out_resolved)

            by_name = {m.name.lstrip("./"): m for m in members if m.isfile()}
            if "prep_stats.json" not in by_name or "manifest_full.jsonl" not in by_name:
                return None

            f_stats = tf.extractfile(by_name["prep_stats.json"])
            if f_stats is None:
                return None
            stats = json.loads(f_stats.read().decode("utf-8"))
            if not isinstance(stats, dict):
                return None
            if expected_fingerprint is not None and stats.get("cache_fingerprint") != expected_fingerprint:
                return None

            # 2. Extract validated regular files into out_dir
            out_resolved.mkdir(parents=True, exist_ok=True)
            for m in members:
                dest = _validate_tar_member(m, out_resolved)
                if m.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        continue
                    tmp = dest.with_name(dest.name + ".tmp")
                    with open(tmp, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    os.replace(tmp, dest)
    except ValueError:
        raise
    except (tarfile.TarError, OSError, EOFError, UnicodeDecodeError):
        return None

    # 3. Regenerate local absolute-path JSONLs
    try:
        n_train, n_val = _regenerate_local_manifests(out_resolved)
    except (FileNotFoundError, ValueError, KeyError):
        return None

    stats["restored_from_cache"] = True
    stats["cache_tar"] = str(tar_path)
    stats["train_clips"] = int(n_train)
    stats["val_clips"] = int(n_val)
    _write_text_atomic(
        out_resolved / "prep_stats.json",
        json.dumps(stats, ensure_ascii=False, indent=2, default=str),
    )
    return stats


def _iter_waxal_source_rows(
    parquet_files: list[str | Path] | tuple[str | Path, ...] | None,
    rows_override: list[dict[str, Any]] | None,
):
    """Yield `(clip_id, speaker_id, raw_text, audio_obj)` from `rows_override` or WaxalNLP parquets."""
    if rows_override is not None:
        for idx, row in enumerate(rows_override):
            raw_id = row.get("id", row.get("clip_id", f"twi_ov_{idx:05d}"))
            clip_id = str(raw_id) if raw_id is not None else f"twi_ov_{idx:05d}"
            raw_spk = row.get("speaker_id", "unknown")
            spk_id = str(raw_spk) if raw_spk is not None else "unknown"
            raw_text = str(row.get("text") if row.get("text") is not None else (row.get("transcription") or ""))
            yield clip_id, spk_id, raw_text, row.get("audio")
        return

    import pyarrow.parquet as pq

    if parquet_files:
        files_list = list(parquet_files)
    else:
        from huggingface_hub import hf_hub_download

        files_list = [hf_hub_download(WAXAL_TWI_REPO, f, repo_type="dataset") for f in WAXAL_TWI_PARQUET_FILES]

    for shard_idx, fpath in enumerate(files_list):
        pf = pq.ParquetFile(str(fpath))
        schema_cols = set(pf.schema_arrow.names)
        text_col = next((c for c in ("text", "transcription", "sentence") if c in schema_cols), None)
        if text_col is None or "audio" not in schema_cols:
            raise ValueError(f"{fpath}: expected text & audio columns, found {pf.schema_arrow.names}")
        cols = [c for c in ("id", "speaker_id", text_col, "audio") if c in schema_cols]
        row_idx = 0
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg, columns=cols).to_pydict()
            n = len(batch[text_col])
            for k in range(n):
                cur_row = row_idx
                row_idx += 1
                raw_id = batch["id"][k] if "id" in batch else f"twi_s{shard_idx}_{cur_row:05d}"
                clip_id = str(raw_id) if raw_id is not None else f"twi_s{shard_idx}_{cur_row:05d}"
                raw_spk = batch["speaker_id"][k] if "speaker_id" in batch else "unknown"
                spk_id = str(raw_spk) if raw_spk is not None else "unknown"
                raw_text = str(batch[text_col][k] or "")
                yield clip_id, spk_id, raw_text, batch["audio"][k]


def _decode_row_audio(audio_obj: Any, decode_native_fn) -> tuple[np.ndarray, int]:
    """Decode audio from either `(wav_np, sr)` tuple or HF parquet audio dict/bytes/path."""
    if isinstance(audio_obj, tuple) and len(audio_obj) == 2:
        wav, sr = audio_obj
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32), int(sr)
    return decode_native_fn(audio_obj)


def export_clean_waxal_dataset(
    out_dir: Path | str,
    *,
    target_sr: int = 16000,
    audio_format: str = "wav",
    lang_tag: str | None = DEFAULT_VOXCPM_LANG_TAG,
    val_per_speaker: int = 30,
    split_seed: int = 42,
    max_chunk_sec: float = 20.0,
    min_chunk_sec: float = 1.0,
    pad_sec: float = 0.12,
    max_ctc_cer: float = 0.45,
    target_rms_dbfs: float = -24.0,
    peak_limit_dbfs: float = -1.0,
    align_device: str = "auto",
    parquet_files: list[str | Path] | tuple[str | Path, ...] | None = None,
    rows_override: list[dict[str, Any]] | None = None,
    aligner_override: Any = None,
    excl: Any = None,
    waxal_aka_test_file: str | Path | None = None,
    exclude_eval_30: str | Path | None = None,
    exclude_eval_220: str | Path | None = None,
    extra_exclude_files: list[str | Path] | tuple[str | Path, ...] = (),
    load_waxal_test: bool = True,
    no_leakage_check: bool = False,
    drop_fante: bool = False,
    limit: int = 0,
    cache_tar: Path | str | None = None,
    extra_excluded_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Clean, CTC-align, chunk, split (`orig_id`-grouped, speaker-stratified), and export
    `google/WaxalNLP` `twi_tts` to `wavs/`, `manifest_full.jsonl`, `train.jsonl`, `val.jsonl`,
    and `prep_stats.json` (with optional single-tar Drive cache). No `f5_tts` or `torch` imports."""
    import soundfile as sf

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_tts_f5 as T

    fmt = str(audio_format).strip().lower()
    if fmt not in ("wav", "flac"):
        raise ValueError(f"Unsupported audio_format {audio_format!r}; expected 'wav' or 'flac'")
    sr_out = int(target_sr)
    if sr_out <= 0:
        raise ValueError(f"target_sr must be > 0; got {target_sr!r}")

    extra_ids = _normalize_extra_excluded_ids(extra_excluded_ids)
    effective_excluded_ids = EXCLUDED_WAXAL_TWI_IDS | frozenset(extra_ids)

    out_path = Path(out_dir).resolve()
    fingerprint = compute_clean_dataset_fingerprint(
        target_sr=sr_out,
        audio_format=fmt,
        lang_tag=lang_tag,
        val_per_speaker=val_per_speaker,
        split_seed=split_seed,
        max_chunk_sec=max_chunk_sec,
        min_chunk_sec=min_chunk_sec,
        pad_sec=pad_sec,
        max_ctc_cer=max_ctc_cer,
        target_rms_dbfs=target_rms_dbfs,
        peak_limit_dbfs=peak_limit_dbfs,
        drop_fante=drop_fante,
        limit=limit,
        extra_excluded_ids=extra_ids or None,
    )

    if cache_tar is not None:
        restored = restore_clean_dataset_tar(cache_tar, out_path, expected_fingerprint=fingerprint)
        if restored is not None:
            print(
                f"[waxal_clean] Restored clean {sr_out} Hz {fmt} dataset from cache {cache_tar} "
                f"({restored.get('train_clips')} train / {restored.get('val_clips')} val)",
                flush=True,
            )
            return restored

    if excl is None and not no_leakage_check:
        excl = T.build_stage3_exclusions(
            waxal_test_file=waxal_aka_test_file,
            eval_30_path=exclude_eval_30 if exclude_eval_30 is not None else T.DEFAULT_EVAL_30_PATH,
            eval_220_path=exclude_eval_220 if exclude_eval_220 is not None else T.DEFAULT_EVAL_220_PATH,
            extra_files=extra_exclude_files,
            load_waxal_test=load_waxal_test,
        )

    aligner = aligner_override if aligner_override is not None else MMSForcedAligner(device=align_device, lazy=False)
    tag_prefix = format_lang_tag_prefix(lang_tag)

    wav_dir = out_path / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    stats = T._new_source_stats()
    clips_seen = 0
    excluded_ids_hit: list[str] = []
    chunks_written = 0
    chunks_dropped_cer = 0
    chunks_dropped_dur = 0
    align_failed = 0
    raw_secs_total = 0.0
    kept_secs_total = 0.0
    chunk_durs: list[float] = []
    chunk_cers: list[float] = []
    per_speaker_secs: dict[str, float] = {}
    records: list[dict[str, Any]] = []

    for clip_id, spk_id, raw_text, audio_obj in _iter_waxal_source_rows(parquet_files, rows_override):
        if limit and chunks_written >= int(limit):
            break
        stats["rows_seen"] += 1
        clips_seen += 1

        if clip_id in effective_excluded_ids:
            excluded_ids_hit.append(clip_id)
            stats["dropped_source_filter"] += 1
            continue

        cleaned_full = clean_waxal_text(raw_text, keep_newlines=False)
        if excl is not None:
            hit = excl.check(raw_text) or excl.check(cleaned_full)
            if hit is not None:
                stats["dropped_leakage"] += 1
                stats["leakage_by_match_type"][hit["match_type"]] += 1
                for sname in hit["sources"]:
                    stats["leakage_by_source"][sname] += 1
                continue

        if not cleaned_full or not T.is_latin_text(cleaned_full):
            stats["dropped_empty_or_non_latin"] += 1
            continue

        if drop_fante:
            markers = T.fante_markers_in(cleaned_full)
            if markers:
                stats["dropped_fante"] += 1
                for m in set(markers):
                    stats["fante_marker_counts"][m] += 1
                continue

        if audio_obj is None:
            stats["dropped_undecodable"] += 1
            stats["first_decode_error"] = stats["first_decode_error"] or "empty audio column"
            continue

        try:
            wav_native, sr_native = _decode_row_audio(audio_obj, T._decode_audio_native)
        except Exception as exc:  # noqa: BLE001
            stats["dropped_undecodable"] += 1
            stats["first_decode_error"] = stats["first_decode_error"] or repr(exc)[:200]
            continue

        raw_secs_total += float(len(wav_native) / sr_native)
        chunks, cstats = chunk_and_clean_waxal_clip(
            wav_native,
            sr_native,
            raw_text,
            clip_id,
            aligner,
            target_sr=sr_out,
            max_chunk_sec=max_chunk_sec,
            min_chunk_sec=min_chunk_sec,
            pad_sec=pad_sec,
            max_ctc_cer=max_ctc_cer,
            target_rms_dbfs=target_rms_dbfs,
            peak_limit_dbfs=peak_limit_dbfs,
        )
        chunks_dropped_cer += int(cstats.get("n_dropped_cer", 0))
        chunks_dropped_dur += int(cstats.get("n_dropped_dur", 0))
        stats["dropped_duration"] += int(cstats.get("n_dropped_dur", 0))
        if cstats.get("align_failed"):
            align_failed += 1
            continue

        for ch in chunks:
            if limit and chunks_written >= int(limit):
                break
            ch_text = str(ch["text"])
            if not T._check_text_filters(ch_text, excl, drop_fante, stats):
                continue

            fname = f"{ch['chunk_id']}.{fmt}"
            rel_audio = f"wavs/{fname}"
            dst_audio = wav_dir / fname
            tmp_audio = wav_dir / f"{ch['chunk_id']}.tmp.{fmt}"
            if fmt == "wav":
                sf.write(str(tmp_audio), ch["wav"], sr_out, format="WAV", subtype="PCM_16")
            else:
                sf.write(str(tmp_audio), ch["wav"], sr_out, format="FLAC")
            os.replace(tmp_audio, dst_audio)

            dur = float(ch["dur"])
            chunks_written += 1
            stats["kept"] += 1
            kept_secs_total += dur
            chunk_durs.append(dur)
            chunk_cers.append(float(ch["ctc_cer"]))
            per_speaker_secs[spk_id] = per_speaker_secs.get(spk_id, 0.0) + dur

            abs_posix = dst_audio.resolve().as_posix()
            records.append(
                {
                    "chunk_id": str(ch["chunk_id"]),
                    "orig_id": str(ch["orig_id"]),
                    "speaker_id": spk_id,
                    "rel_audio": rel_audio,
                    "audio": abs_posix,
                    "text": f"{tag_prefix}{ch_text}",
                    "clean_text": ch_text,
                    "duration": round(dur, 4),
                    "dur": round(dur, 4),
                    "ctc_cer": round(float(ch["ctc_cer"]), 4),
                    "margin_ms": round(float(ch["margin_ms"]), 1),
                    "dataset_id": 0,
                }
            )

    if not records:
        raise RuntimeError("export_clean_waxal_dataset produced 0 usable chunks")

    train_recs, val_recs = split_chunks_by_speaker_and_orig_id(
        records,
        val_per_speaker=val_per_speaker,
        split_seed=split_seed,
    )

    train_jsonl_rows = [_voxcpm_manifest_row(r, r["audio"]) for r in train_recs]
    val_jsonl_rows = [_voxcpm_manifest_row(r, r["audio"]) for r in val_recs]

    _write_jsonl_atomic(out_path / "manifest_full.jsonl", records)
    _write_jsonl_atomic(out_path / "train.jsonl", train_jsonl_rows)
    _write_jsonl_atomic(out_path / "val.jsonl", val_jsonl_rows)

    per_speaker_clips: dict[str, dict[str, int]] = {}
    for r in records:
        spk = str(r["speaker_id"])
        entry = per_speaker_clips.setdefault(spk, {"total": 0, "train": 0, "val": 0})
        entry["total"] += 1
        entry["val" if r["split"] == "val" else "train"] += 1

    train_oids = {str(r["orig_id"]) for r in train_recs}
    val_oids = {str(r["orig_id"]) for r in val_recs}
    train_hours = round(sum(float(r["duration"]) for r in train_recs) / 3600.0, 4)
    val_hours = round(sum(float(r["duration"]) for r in val_recs) / 3600.0, 4)
    per_spk_hours = {str(spk): round(sec / 3600.0, 4) for spk, sec in sorted(per_speaker_secs.items())}

    chunking_info = {
        "clips_seen": int(clips_seen),
        "excluded_ids": sorted(excluded_ids_hit),
        "chunks_written": int(chunks_written),
        "chunks_dropped_cer": int(chunks_dropped_cer),
        "chunks_dropped_dur": int(chunks_dropped_dur),
        "align_failed": int(align_failed),
        "hours_raw": round(raw_secs_total / 3600.0, 4),
        "hours_kept": round(kept_secs_total / 3600.0, 4),
        "median_chunk_sec": round(float(np.median(chunk_durs)), 3) if chunk_durs else None,
        "max_chunk_sec": round(float(np.max(chunk_durs)), 3) if chunk_durs else None,
        "mean_ctc_cer": round(float(np.mean(chunk_cers)), 4) if chunk_cers else None,
        "per_speaker_hours": per_spk_hours,
    }

    prep_stats: dict[str, Any] = {
        "schema_version": CLEAN_DATASET_SCHEMA_VERSION,
        "cache_fingerprint": fingerprint,
        "restored_from_cache": False,
        "source": WAXAL_TWI_REPO,
        "license": "CC-BY-4.0",
        "target_sr": sr_out,
        "audio_format": fmt,
        "lang_tag": str(lang_tag or ""),
        "val_per_speaker": int(val_per_speaker),
        "split_seed": int(split_seed),
        "total_clips": len(records),
        "total_hours": round(kept_secs_total / 3600.0, 4),
        "train_clips": len(train_recs),
        "train_hours": train_hours,
        "val_clips": len(val_recs),
        "val_hours": val_hours,
        "train_orig_ids_count": len(train_oids),
        "val_orig_ids_count": len(val_oids),
        "orig_id_overlap_count": len(train_oids & val_oids),
        "per_speaker_clips": dict(sorted(per_speaker_clips.items())),
        "per_speaker_hours": per_spk_hours,
        "chunking": chunking_info,
        "filter_stats": T._finalize_source_stats(stats),
        "exclusion_sources": excl.source_counts if excl is not None else {},
    }
    if extra_ids:
        prep_stats["extra_excluded_ids"] = extra_ids
    T.write_json_atomic(out_path / "prep_stats.json", prep_stats)

    if cache_tar is not None:
        save_clean_dataset_tar(out_path, cache_tar)
        prep_stats["cache_tar"] = str(cache_tar)

    return prep_stats


# Backwards-compatible alias for Stage 3 Wave 1 callers
prepare_clean_waxal_twi = export_clean_waxal_dataset


def export_omnivoice_jsonl(
    dataset_dir: Path | str,
    out_dir: Path | str,
    language_id: str = "twi-asante",
) -> dict[str, Any]:
    """Export `train.jsonl` and `dev.jsonl` in OmniVoice's input JSONL schema from
    `manifest_full.jsonl`: `{"id", "audio_path", "text", "language_id"}`.

    Uses pure native Twi orthography (`clean_text`, stripping any VoxCPM tag prefix if
    falling back to `text`), verifies every audio file exists on disk, and asserts zero
    `orig_id` overlap between `train` and `dev`.
    """
    ds_dir = Path(dataset_dir).resolve()
    full_path = ds_dir / "manifest_full.jsonl"
    if not full_path.is_file():
        raise FileNotFoundError(f"manifest_full.jsonl not found in {ds_dir}")

    lang = str(language_id or "").strip()
    if not lang:
        raise ValueError("language_id must be a non-empty string")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, str]] = []
    dev_rows: list[dict[str, str]] = []
    train_orig_ids: set[str] = set()
    dev_orig_ids: set[str] = set()
    seen_ids: set[str] = set()

    raw_lines = [ln for ln in full_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"manifest_full.jsonl is empty: {full_path}")

    for idx, ln in enumerate(raw_lines):
        rec = json.loads(ln)
        chunk_id = str(rec.get("chunk_id") or rec.get("id") or "").strip()
        if not chunk_id:
            raise ValueError(f"Row {idx} in {full_path} missing chunk_id/id")
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id {chunk_id!r} in {full_path}")
        seen_ids.add(chunk_id)

        orig_id = str(rec.get("orig_id") or chunk_id).strip()

        raw_audio = str(rec.get("audio") or rec.get("audio_path") or "").strip()
        audio_path = Path(raw_audio) if raw_audio else None
        if audio_path is None or not audio_path.is_file():
            rel_audio = str(rec.get("rel_audio") or "").strip()
            if rel_audio:
                rel_cand = (ds_dir / rel_audio).resolve()
                if rel_cand.is_file():
                    audio_path = rel_cand
        if audio_path is None or not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file missing for chunk {chunk_id!r}: {raw_audio or rec.get('rel_audio')!r}"
            )

        text_val = str(rec.get("clean_text") or "").strip()
        if not text_val:
            text_val = _LEADING_LANG_TAG_RE.sub("", str(rec.get("text") or "")).strip()
        if not text_val:
            raise ValueError(f"Empty transcript for chunk {chunk_id!r} in {full_path}")

        row = {
            "id": chunk_id,
            "audio_path": audio_path.resolve().as_posix(),
            "text": text_val,
            "language_id": lang,
        }

        split = str(rec.get("split") or "train").strip().lower()
        if split in ("val", "dev"):
            dev_rows.append(row)
            dev_orig_ids.add(orig_id)
        elif split == "train":
            train_rows.append(row)
            train_orig_ids.add(orig_id)
        else:
            raise ValueError(f"Unsupported split {split!r} for chunk {chunk_id!r} in {full_path}")

    overlap = train_orig_ids & dev_orig_ids
    if overlap:
        raise AssertionError(
            f"orig_id overlap between OmniVoice train and dev splits ({len(overlap)}): {sorted(overlap)[:10]}"
        )

    train_out = _write_jsonl_atomic(out_path / "train.jsonl", train_rows)
    dev_out = _write_jsonl_atomic(out_path / "dev.jsonl", dev_rows)
    return {
        "dataset_dir": str(ds_dir),
        "out_dir": str(out_path),
        "language_id": lang,
        "train_jsonl": str(train_out),
        "dev_jsonl": str(dev_out),
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "train_orig_ids_count": len(train_orig_ids),
        "dev_orig_ids_count": len(dev_orig_ids),
        "orig_id_overlap_count": 0,
    }


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output directory for wavs/, JSONLs, prep_stats.json")
    ap.add_argument("--target-sr", type=int, default=16000, help="Output sample rate (16000, 24000, 44100)")
    ap.add_argument("--audio-format", choices=("wav", "flac"), default="wav", help="Output audio format")
    ap.add_argument("--lang-tag", default=DEFAULT_VOXCPM_LANG_TAG, help="Plain-text language tag prefix ('' to disable)")
    ap.add_argument("--val-per-speaker", type=int, default=30, help="Target validation clips per speaker (0 = no val)")
    ap.add_argument("--split-seed", type=int, default=42, help="RNG seed for orig_id-grouped speaker-stratified split")
    ap.add_argument("--max-chunk-sec", type=float, default=20.0)
    ap.add_argument("--min-chunk-sec", type=float, default=1.0)
    ap.add_argument("--max-ctc-cer", type=float, default=0.45)
    ap.add_argument("--target-rms-dbfs", type=float, default=-24.0)
    ap.add_argument("--align-device", default="auto")
    ap.add_argument("--waxal-twi-files", nargs="*", default=None)
    ap.add_argument("--waxal-aka-test-file", default=None)
    ap.add_argument("--exclude-eval-30", default=None)
    ap.add_argument("--exclude-eval-220", default=None)
    ap.add_argument("--exclude-file", action="append", default=[])
    ap.add_argument(
        "--extra-exclude",
        action="append",
        default=[],
        help="Additional waxal_twi clip IDs to exclude (repeatable or comma-separated, e.g. --extra-exclude twi_968)",
    )
    ap.add_argument("--no-exclude-waxal-test", action="store_true")
    ap.add_argument("--no-leakage-check", action="store_true")
    ap.add_argument("--drop-fante", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-tar", default=None, help="Optional Drive .tar cache to restore from / save to")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    extra_excluded = _normalize_extra_excluded_ids(args.extra_exclude) or None
    stats = export_clean_waxal_dataset(
        out_dir=args.out,
        target_sr=args.target_sr,
        audio_format=args.audio_format,
        lang_tag=args.lang_tag,
        val_per_speaker=args.val_per_speaker,
        split_seed=args.split_seed,
        max_chunk_sec=args.max_chunk_sec,
        min_chunk_sec=args.min_chunk_sec,
        max_ctc_cer=args.max_ctc_cer,
        target_rms_dbfs=args.target_rms_dbfs,
        align_device=args.align_device,
        parquet_files=args.waxal_twi_files,
        waxal_aka_test_file=args.waxal_aka_test_file,
        exclude_eval_30=args.exclude_eval_30,
        exclude_eval_220=args.exclude_eval_220,
        extra_exclude_files=args.exclude_file,
        load_waxal_test=not args.no_exclude_waxal_test,
        no_leakage_check=args.no_leakage_check,
        drop_fante=args.drop_fante,
        limit=args.limit,
        cache_tar=args.cache_tar,
        extra_excluded_ids=extra_excluded,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
