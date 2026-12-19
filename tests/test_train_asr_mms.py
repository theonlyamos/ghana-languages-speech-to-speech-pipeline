"""Checks for scripts/train_asr_mms.py helpers. Run: python -m pytest tests/test_train_asr_mms.py
(the torch-free tests also run with: python tests/test_train_asr_mms.py)"""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_asr_mms as T  # noqa: E402

AKA = ['<pad>', '<s>', '</s>', '<unk>', '|', 'a', 'n', 'o', 'e', 'm', 'ɛ', 'i', 's', 'ɔ', 'y', 'w', 'u', 'k',
       'r', 'b', 'd', 'h', 't', 'f', 'p', 'g', 'l', "'", 'ʼ', '-', '1', '7', 'á', '3', '2']


def test_vocab_extension_keeps_stock_ids():
    v = T.build_vocab(AKA, extend=True)
    assert v[: len(AKA)] == AKA and v[len(AKA):] == ["c", "j", "q", "v", "x", "z"]
    assert T.build_vocab(AKA, extend=False) == AKA


def test_targets_match_scoring_normalizer():
    v = T.build_vocab(AKA, extend=True)
    # look-alikes (U+2184, U+2107), tone marks, punctuation and curly quotes are cleaned
    assert T.to_target("Ↄbaa no, ℇyɛ adwuma! Ɔ’kɔ.", v) == "ɔbaa|no|ɛyɛ|adwuma|ɔ'kɔ"
    assert T.to_target("Mé bucket", v) == "me|bucket"
    assert T.to_target("Mé bucket", AKA) is None          # 'c' only exists in the extended vocab
    assert T.to_target("Mewɔ cedi 5", v) is None           # digits are dropped from training
    assert T.to_target(" ... ", v) is None
    assert T.encode("ab|", ["<pad>", "a", "b", "|"]) == [1, 2, 3]


def test_ctc_decode_collapses_and_drops_blank():
    v = ["<pad>", "<s>", "</s>", "<unk>", "|", "a", "b"]
    assert T.ctc_decode([5, 5, 0, 5, 4, 4, 6, 0, 0, 6, 4], v) == "aa bb"


def test_test_blocklist_catches_text_and_sentence_overlap():
    test = ["Abofra no kɔɔ sukuu ntɛm paa. Ɔno nso ani gye ho.", "Short one."]
    full, sents = T.test_blocklist(test)
    assert T.leaks_test("abofra no kɔɔ sukuu ntɛm paa ɔno nso ani gye ho", full, sents)   # whole text
    assert T.leaks_test("Ɛnnɛ deɛ. Abofra no kɔɔ sukuu ntɛm paa!", full, sents)           # one sentence
    assert T.leaks_test("Short one", full, sents)                                         # exact short text
    assert not T.leaks_test("Abofra no kɔɔ fie.", full, sents)


def test_make_batches_respects_padded_budget_and_is_seeded():
    durs = [1.0 + (i % 17) for i in range(200)]
    b1 = T.make_batches(durs, 40.0, seed=3)
    assert sorted(i for b in b1 for i in b) == list(range(200))
    assert all(max(durs[i] for i in b) * len(b) <= 40.0 or len(b) == 1 for b in b1)
    assert b1 == T.make_batches(durs, 40.0, seed=3) and b1 != T.make_batches(durs, 40.0, seed=4)


def test_phase0_subset_uses_parquet_positions():
    class C:
        pass
    c = C()
    c.n_total = 6  # row at position 2 was undecodable and is missing
    c.rows = [{"id": f"r{p}", "pos": p, "text": "x", "dur": 3.0} for p in (0, 1, 3, 4, 5)]
    ids = T.phase0_subset_ids(c, n=5, seed=0)
    assert len(ids) == 5 and "r2" not in ids


def test_gpu_profiles_and_projection():
    assert T.gpu_profile("NVIDIA A100-SXM4-40GB", 39.6) == "A100"
    assert T.gpu_profile("NVIDIA A100-SXM4-80GB", 79.2) == "A100-80"
    assert T.gpu_profile("NVIDIA L4", 22.5) == "L4" and T.gpu_profile("", 0) == "cpu"
    p = T.cu_projection(3.6, 1000, 9.6, 0.5)
    assert abs(p["train_hours"] - 1.0) < 1e-9 and abs(p["cu_train_plus_eval"] - 14.4) < 1e-9


def test_checkpointer_alternates_drive_slots():
    import torch  # noqa: F401
    with tempfile.TemporaryDirectory() as d:
        out, drive = Path(d, "out"), Path(d, "drive")
        ck = T.Checkpointer(out, drive, every_min=0)
        assert ck.save({"update": 1}) and ck.save({"update": 2})
        assert (drive / "ckpt/state_a.pt").exists() and (drive / "ckpt/state_b.pt").exists()
        assert T.Checkpointer(out, drive, every_min=0).slot == 0     # a (update 1) is the older slot
        ck2 = T.Checkpointer(out, drive, every_min=30)
        ck2.save({"update": 3})                      # local only: 30 min not yet passed
        assert not ck2.due()
        assert ck2.newest()[1]["update"] == 3
        (out / "ckpt/last.pt").write_bytes(b"corrupt")
        assert ck2.newest()[1]["update"] == 2        # falls back to the newest Drive slot


def test_logsync_copies_logs():
    with tempfile.TemporaryDirectory() as d:
        out, drive = Path(d, "out"), Path(d, "drive")
        out.mkdir()
        (out / "train.log").write_text("hello")
        (out / "big.int16").write_bytes(b"\0" * 10)
        s = T.LogSync(out, drive, every=3600)
        s.sync()
        assert (drive / "logs/train.log").read_text() == "hello"
        assert not (drive / "logs/big.int16").exists() and (drive / "logs/logsync_last.txt").exists()
        time.sleep(0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and name != "test_checkpointer_alternates_drive_slots":
            fn()
    print("ok")
