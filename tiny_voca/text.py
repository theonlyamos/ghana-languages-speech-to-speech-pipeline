"""Twi front end: text -> letter tokens (with an all-zero stress feature).

Adapted for this project from tiny-voca's English front end (Apache-2.0, see
LICENSE in this folder). The rest of the package imports the same names, so
the model, annotation and training code are unchanged.

Twi spelling is close to how it is spoken, so there is no phonemizer and no
dictionary: one token per letter of the Twi alphabet

    a b d e ɛ f g h i k l m n o ɔ p r s t u w y

Digraphs (ky, gy, hw, tw, dw, nw, ny, kw ...) stay as two letters; the
transformer encoder learns what each letter sounds like next to its
neighbours. One letter per token is also exactly what the forced aligner
(MMS-1B with its Akan adapter, a character CTC model) labels, so one aligned
label is one token.

Tone and vowel quality (ATR) are not written in Twi; the model has to infer
them from context. The stress feature is kept (always 0) so a later tone
tagger can feed H/L tones through it without changing the model.

Letters outside the Twi alphabet (loan words, names) are spelled with the
nearest Twi letters, digits are written out as Twi number words, diacritics
(tone marks) are dropped.
"""

from dataclasses import dataclass
import hashlib
import json
import os
import re
import unicodedata

FRONTEND_VERSION = 1
FRONTENDS = ("twi",)
FRONTEND_VARIABLE = "TINY_VOCA_FRONTEND"
_frontend = "twi"

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
CONSONANTS = ("b", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "w", "y")
VOWELS = ("a", "e", "ɛ", "i", "o", "ɔ", "u")
PHONES = CONSONANTS + VOWELS
# Append-only: changing the order or removing a symbol invalidates checkpoints.
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOICELESS = frozenset(("p", "t", "k", "f", "s", "h"))
VOWEL_SET = frozenset(VOWELS)

# Letters that are not in the Twi alphabet, spelled with Twi letters.
FOREIGN = {"c": "k", "j": "gy", "q": "k", "v": "f", "x": "ks", "z": "s"}
LOOKALIKES = str.maketrans({
    "ε": "ɛ", "Ε": "Ɛ", "ϵ": "ɛ", "є": "ɛ",
    "ͻ": "ɔ", "ↄ": "ɔ", "Ↄ": "Ɔ", "ᴐ": "ɔ",
})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
                         "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
                         "–": "—", "―": "—", "[": "(", "{": "(", "]": ")", "}": ")"})
_PUNCTUATION_CHARS = frozenset(PUNCTUATION)

# --- Numbers ---------------------------------------------------------------------------
# Best-effort Twi number words (Asante). Training data with digits is dropped, so
# these only matter at inference; check them with a native speaker.
_UNITS = {1: "baako", 2: "mmienu", 3: "mmiɛnsa", 4: "ɛnan", 5: "enum", 6: "nsia", 7: "nson", 8: "nwɔtwe", 9: "nkron"}
_TEENS = {10: "edu", 11: "dubaako", 12: "dumienu", 13: "dumiɛnsa", 14: "dunan", 15: "dunum", 16: "dunsia",
          17: "dunson", 18: "dunwɔtwe", 19: "dunkron"}
_TENS = {2: "aduonu", 3: "aduasa", 4: "aduanan", 5: "aduonum", 6: "aduosia", 7: "aduoson", 8: "aduowɔtwe", 9: "aduokron"}
_HUNDREDS = {1: "ɔha", 2: "ahanu", 3: "ahasa", 4: "ahanan", 5: "ahanum", 6: "ahansia", 7: "ahanson", 8: "ahanwɔtwe", 9: "ahankron"}


def number_words(n):
    """Twi words for a whole number 0 <= n < 10**12."""
    if n == 0:
        return "hwee"
    parts = []
    for size, single, many in ((10 ** 9, "ɔpepepem", "ɔpepepem"), (10 ** 6, "ɔpepem", "ɔpepem"), (1000, "apem", "mpem")):
        if n >= size:
            count, n = divmod(n, size)
            parts.append(single if count == 1 else f"{many} {number_words(count)}")
    if n >= 100:
        count, n = divmod(n, 100)
        parts.append(_HUNDREDS[count])
    if n >= 20:
        count, n = divmod(n, 10)
        parts.append(_TENS[count] + (f" {_UNITS[n]}" if n else ""))
        n = 0
    elif n >= 10:
        parts.append(_TEENS[n])
        n = 0
    if n:
        parts.append(_UNITS[n])
    return " ne ".join(parts)


def _spell_number(match):
    text = match.group(0).replace(",", "")
    if "." in text:
        whole, fraction = text.split(".", 1)
        return f" {number_words(int(whole or 0))} pɔint {' '.join(number_words(int(d)) for d in fraction)} "
    return f" {number_words(int(text))} " if len(text) <= 12 else " " + " ".join(number_words(int(d)) for d in text) + " "


_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


class NothingToPronounce(ValueError):
    """The text has no word, number or letter to say: only marks, emoji and the like."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple
    unknown: tuple  # characters that had no Twi letter

    def __len__(self):
        return len(self.ids)


def frontend():
    return _frontend


def set_frontend(name):
    if name not in FRONTENDS:
        raise ValueError(f"front end must be one of {FRONTENDS}, not {name!r}")


def frontend_identity():
    return {"frontend_version": FRONTEND_VERSION, "language": "twi", "symbols": list(SYMBOLS),
            "foreign": FOREIGN, "numbers": "twi-v1"}


def frontend_runtime():
    return {"phonemizer": "twi-letters"}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_text(text):
    text = unicodedata.normalize("NFC", text).translate(LOOKALIKES).translate(_QUOTES)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s", "—", text)
    text = _NUMBER.sub(_spell_number, text)
    return re.sub(r"\s+", " ", text).strip()


def chunks(text):
    """Yield ``(is_punctuation, piece)``. An apostrophe inside a word (m'ani)
    and a full stop between letters stay in the word."""
    start = 0
    for i, char in enumerate(text):
        if char not in _PUNCTUATION_CHARS:
            continue
        previous = text[i - 1] if i else ""
        following = text[i + 1] if i + 1 < len(text) else ""
        if char == "'" and previous.isalpha() and following.isalpha():
            continue
        if char == "." and previous.isalpha() and following.isalpha():
            continue
        if text[start:i].strip():
            yield False, text[start:i].strip()
        yield True, char
        start = i + 1
    if text[start:].strip():
        yield False, text[start:].strip()


def letters(word):
    """The Twi letters of one word, plus any characters that had none."""
    out, unknown = [], []
    for char in unicodedata.normalize("NFD", word.lower().translate(LOOKALIKES)):
        if unicodedata.combining(char):
            continue                        # tone marks and other accents
        char = unicodedata.normalize("NFC", char)
        if char in PHONE_SET:
            out.append(char)
        elif char in FOREIGN:
            out.extend(FOREIGN[char])
        elif char.isalpha():
            unknown.append(char)
            out.append(UNK)
        # apostrophes, hyphens, digits already spelled out, signs: nothing to say
    return out, unknown


def words_of(piece):
    return [w for w in re.split(r"[\s\-/]+", piece) if w]


def tokenize(pieces):
    """Token sequence from ``(is_punctuation, text)`` pieces."""
    symbols, unknown = [BOS], []
    for punctuation, value in pieces:
        if punctuation:
            if symbols[-1] != value:   # collapse repeats such as "!!"
                symbols.append(value)
            continue
        for word in words_of(value):
            spelled, missing = letters(word)
            unknown.extend(missing)
            if not spelled:
                continue
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
            symbols.extend(spelled)
    symbols.append(EOS)
    if not any(s in PHONE_SET for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(0 for _ in symbols), tuple(unknown))


def phonemize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    return tokenize(list(chunks(normalize_text(text))))


def is_phone(token_ids):
    return [int(i) in PHONE_IDS for i in token_ids]
