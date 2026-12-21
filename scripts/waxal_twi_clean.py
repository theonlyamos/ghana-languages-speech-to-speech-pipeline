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

import math
import re
import unicodedata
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
