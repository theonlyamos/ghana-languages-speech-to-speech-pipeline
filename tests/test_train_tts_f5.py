"""Checks for the F5-TTS vocab handling. Run: python -m pytest tests/  (or python tests/test_train_tts_f5.py)"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_tts_f5 as T  # noqa: E402


def test_vocab_growth():
    # NFC merges "e" + combining acute into one symbol; only unseen symbols are added.
    assert T.normalize("  Mè  yí ") == "Mè yí"
    vocab = [" ", "a", "ɛ"]
    assert T.missing_symbols(["aɛƐ", "a ŋ"], vocab) == ["ŋ", "Ɛ"]
    # Greek/reversed look-alikes become the real Twi letters; non-Latin script is rejected.
    assert T.normalize("wo ho tε sͻn ‘yoo’") == "wo ho tɛ sɔn 'yoo'"
    assert T.is_latin_text("Ɛyɛ, wo ho te sɛn? 123") and not T.is_latin_text("ɛyɛ इ")


def test_expand_embeddings_keeps_old_rows():
    import torch
    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "a.safetensors"), Path(d, "b.safetensors")
        old = torch.randn(5, 4)
        save_file({T.EMBED_KEY: old, "other": torch.ones(2)}, str(src))
        T.expand_embeddings(str(src), dst, 3)
        new = load_file(str(dst))
        assert new[T.EMBED_KEY].shape == (8, 4)
        assert torch.equal(new[T.EMBED_KEY][:5], old)
        assert torch.equal(new["other"], torch.ones(2))


def test_bibletts_restore():
    # Real cases from OpenSLR 129 asante-twi vs eBible twiasante.
    v = "Ɔfrɛɛ Israel nyinaa, asahene ne asraadɔm ntuanofoɔ, atemmufoɔ, amanyɛ ne mmusua ntuanofoɔ nyinaa."
    bt = "fr Israel nyinaa asahene ne asraad m ntuanofo atemmufo amany ne mmusua ntuanofo nyinaa"
    assert T.bibletts_strip(v) == bt
    verses = {("2CH", 1, 2): v, ("EZR", 1, 5): "Na Onyankopɔn kaa Lewifoɔ akoma sɛ, wɔnsane mmɛsiesie Awurade asɔredan no.",
              ("JOH", 3, 16): "Na sɛdeɛ Onyankopɔn dɔɔ ewiase nie"}
    assert T.restore_bible_text("2CH_001_Verse_002", bt, verses) == ("exact", v)
    # USFM \nd ... \nd* left around "Awurade" in BibleTTS: same words plus marker tokens.
    ezr = "Na Onyankop n kaa Lewifo akoma s w nsane mm siesie nd Awurade nd as redan no"
    assert T.restore_bible_text("EZR_001_Verse_005", ezr, verses)[0] == "markup"
    # A footnote or any other changed word is a mismatch; USFM book codes map to the VPL ones.
    assert T.restore_bible_text("EZR_001_Verse_005", ezr.replace("kaa", "ka"), verses) == ("mismatch", None)
    assert T.restore_bible_text("EZR_001_Verse_005", ezr + " f fr 1 5 ft", verses) == ("mismatch", None)
    assert T.restore_bible_text("JHN_003_Verse_016", "Na s de Onyankop n d ewiase nie", verses)[0] == "exact"
    assert T.restore_bible_text("GEN_001_Verse_001", "x", verses) == ("no_verse", None)
    assert T.restore_bible_text("readme", "x", verses) == ("bad_name", None)
    # BibleTTS kept "?" and "-" in some clips; both sides get the same strip, so still exact.
    verses[("EZR", 5, 9)] = "Yɛbisaa ntuanofoɔ no sɛ, “Hwan na ɔmaa mo kwan sɛ monsiesie asɔredan yi?”"
    assert T.restore_bible_text("EZR_005_Verse_009", "Y bisaa ntuanofo no s Hwan na maa mo kwan s monsiesie as redan yi?",
                                verses)[0] == "exact"
    verses[("EZR", 2, 59)] = "wɔfiri Tel-Mela, Tel-Harsa ne Imer"
    assert T.restore_bible_text("EZR_002_Verse_059", "w firi Tel-Mela Tel-Harsa ne Imer", verses)[0] == "exact"
    # BibleTTS extraction loss: first letter dropped ("na" -> "a", "mframa" -> "frama") and the
    # one-letter remnant of "wɔ" gone. Shaped on PSA 1:4; any other change is still a mismatch.
    verses[("PSA", 1, 4)] = "Nanso nnebɔneyɛfoɔ nte saa, wɔte sɛ ntɛtɛ a mframa bɔ guo."
    psa = "Nanso nneb ney fo nte saa te s nt t a frama b guo"
    assert T.restore_bible_text("PSA_001_Verse_004", psa, verses) == ("initial", verses[("PSA", 1, 4)])
    assert T.restore_bible_text("PSA_001_Verse_004", psa.replace("frama", "rama"), verses) == ("mismatch", None)
    assert T.restore_bible_text("PSA_001_Verse_004", psa + " Dawid Dwom", verses) == ("mismatch", None)
    assert T.normalize("nʼani") == "n'ani"


def test_fold_map():
    vocab = [" ", "a", "o", "ɛ"]
    assert T.fold_map(["ã", "õ", "ŋ"], vocab) == {"ã": "a", "õ": "o"}


def test_init_from_checkpoint():
    import torch

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "model_backup_b.pt"), Path(d, "pretrained_init.pt")
        ema = {T.EMBED_KEY: torch.randn(4, 2), "initted": torch.tensor(True), "step": torch.tensor(7)}
        torch.save({"ema_model_state_dict": ema, "model_state_dict": {}, "update": 9}, src)
        T.init_from_checkpoint(src, dst, 3)
        out = torch.load(dst, weights_only=True)
        assert set(out) == {"ema_model_state_dict"} and torch.equal(out["ema_model_state_dict"][T.EMBED_KEY], ema[T.EMBED_KEY])
        try:
            T.init_from_checkpoint(src, dst, 5)
            raise AssertionError("vocab size mismatch not caught")
        except SystemExit:
            pass


def test_backup_replaces_slot_atomically():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "model_last.pt"), Path(d, "model_backup_a.pt")
        src.write_bytes(b"new"), dst.write_bytes(b"old")
        Path(d, "model_backup_a.pt.tmp").write_bytes(b"partial copy left by a dead VM")
        real_copy = T.shutil.copyfile

        def dies_mid_copy(a, b):
            Path(b).write_bytes(b"ne")
            raise OSError("VM died")

        T.shutil.copyfile = dies_mid_copy
        try:
            T.replace_atomically(src, dst)
        except OSError:
            pass
        finally:
            T.shutil.copyfile = real_copy
        assert dst.read_bytes() == b"old"  # the slot is untouched by a failed copy
        T.replace_atomically(src, dst)
        assert dst.read_bytes() == b"new" and not Path(d, "model_backup_a.pt.tmp").exists()


if __name__ == "__main__":
    test_vocab_growth()
    test_bibletts_restore()
    test_fold_map()
    test_expand_embeddings_keeps_old_rows()
    test_init_from_checkpoint()
    test_backup_replaces_slot_atomically()
    print("ok")
