"""Twi front end of the tiny voice (tiny_voca/text.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tiny_voca.config import Config  # noqa: E402
from tiny_voca.text import SYMBOLS, NothingToPronounce, number_words, phonemize  # noqa: E402


def test_letters_and_word_boundaries():
    p = phonemize("Maakye, wo ho te sɛn?")
    assert " ".join(p.symbols) == "<bos> m a a k y e , w o <sp> h o <sp> t e <sp> s ɛ n ? <eos>"
    assert set(p.stress) == {0} and not p.unknown


def test_capitals_lookalikes_and_tone_marks():
    assert phonemize("Ɔkwan").symbols == phonemize("ͻkwán").symbols


def test_foreign_letters_and_numbers():
    assert "".join(s for s in phonemize("Jesus").symbols if len(s) == 1) == "gyesus"
    assert number_words(125) == "ɔha ne aduonu enum"
    assert number_words(1000) == "apem"
    assert phonemize("125").symbols[:4] == ("<bos>", "ɔ", "h", "a")


def test_nothing_to_pronounce():
    try:
        phonemize("?!")
    except NothingToPronounce:
        return
    raise AssertionError("expected NothingToPronounce")


def test_config_matches_inventory():
    assert Config().vocab_size == len(SYMBOLS)
