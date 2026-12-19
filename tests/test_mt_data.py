"""Checks for the MT data prep and NLLB fine-tune helpers. Run: python -m pytest tests/test_mt_data.py"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mt_data as M  # noqa: E402

EVAL = {"crowd674": [dict(id="c1", en="Close the door.", tw="To ɛpono no mu.")],
        "flores_aka": [dict(id="f1", en="On Monday, scientists from the Stanford University School of Medicine announced",
                            tw="Dwoada no, nyansahufoɔ a wɔfiri Stanford Sukuupɔn no mu bɔɔ amaneɛ")]}


def test_bare_matches_benchmark_normalisation():
    assert M.bare("  Close the DOOR! ") == M.bare("close the door") == "closethedoor"
    assert M.bare("Ɛyɛ") == "ɛyɛ"  # open vowels are word characters, kept


def test_clean_repairs_lookalikes_and_drops_bad_pairs():
    long_en, long_tw = "One sentence here. " + "e" * 400 + ".", "Asɛm baako ni. " + "t" * 390 + "."
    kept, drops = M.clean([("Hello there", "Mema wo akye ε"), ("", "x"), ("same", "Same!"),
                           ("a" * 30, "b" * 200), ("x" * 500, "y"), (long_en, long_tw)], max_chars=400)
    # the long pair splits into two sentence pairs; its second half is itself too long and dropped
    assert kept == [("Hello there", "Mema wo akye ɛ"), ("One sentence here.", "Asɛm baako ni.")]
    assert drops == {"empty": 1, "too_long": 2, "untranslated": 1, "length_ratio": 1,
                     "twi_lookalikes_fixed": 1, "long_pairs_split": 1}


def test_overlap_exact_and_contained():
    idx = M.EvalIndex(EVAL)
    assert idx.hit("close the door")[0] == "exact"                       # English side, any case/punctuation
    assert idx.hit("To ɛpono no mu")[0] == "exact"                       # Twi side
    long_hit = idx.hit("Yesterday on Monday, scientists from the Stanford University School said hi")
    assert long_hit == ("contained", "flores_aka:f1:en")                 # shares an 8-word run
    assert idx.hit("Please close the door now") is None                  # short sentence only blocked exactly
    assert idx.hit("To εpono no mu")[0] == "exact"                       # Greek-ε copy still caught
    kept, removed = M.remove_overlap([("Close the door!", "x"), ("hi", "To ɛpono no mu."), ("ok", "yoo")], idx)
    assert kept == [("ok", "yoo")] and len(removed) == 2


def test_epoch_batches_deterministic_and_bidirectional():
    import train_mt_nllb as T
    pairs = [(f"en {i}", f"tw {i}") for i in range(10)]
    a = T.epoch_batches(pairs, "aka_Latn", 4, seed=1, epoch=0)
    assert a == T.epoch_batches(pairs, "aka_Latn", 4, seed=1, epoch=0)
    assert a != T.epoch_batches(pairs, "aka_Latn", 4, seed=1, epoch=1)
    flat = [e for b in a for e in b]
    assert len(flat) == 20
    assert {(e[2], e[3]) for e in flat} == {("eng_Latn", "aka_Latn"), ("aka_Latn", "eng_Latn")}


def test_encode_batch_matches_nllb_tokenizer():
    transformers = pytest.importorskip("transformers")
    import train_mt_nllb as T
    try:
        tok = transformers.AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer not available: {e}")
    ex = [("Where is the market?", "Ɛhe na dwam no wɔ?", "eng_Latn", "aka_Latn"),
          ("Ɛhe na dwam no wɔ?", "Where is the market?", "aka_Latn", "eng_Latn")]
    enc = T.encode_batch(tok, ex, max_len=128)
    for i, (s, t, sl, tl) in enumerate(ex):
        tok.src_lang, tok.tgt_lang = sl, tl
        ref = tok(s, text_target=t)
        n, m = len(ref["input_ids"]), len(ref["labels"])
        assert enc["input_ids"][i, :n].tolist() == ref["input_ids"]
        assert enc["labels"][i, :m].tolist() == ref["labels"]
