"""CPU checks for scripts/synth_pairs.py. Run: python -m pytest tests/test_synth_pairs.py

Needs numpy, scipy, soundfile, pyarrow and sacrebleu. No torch, GPU or downloads: the
end-to-end tests use a local parquet source and fake MT/TTS/CTC models.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import synth_pairs as S  # noqa: E402


# ----------------------------------------------------------------------------- text
def test_chunk_text_respects_limit_and_keeps_words():
    t = ("Ɔkwan no so yɛ den. " * 3) + "Ne nyinaa, " + "nsɛm " * 60
    chunks = S.chunk_text(t, 60)
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks).split() == t.split()


def test_clean_source_text_librispeech_and_twi():
    assert S.clean_source_text("HE SAID THAT I WAS RIGHT", "en") == "He said that I was right"
    assert S.clean_source_text("ℇno  yɛ", "tw") == "Ɛno yɛ"


def test_normalize_matches_compare_asr():
    pytest.importorskip("pandas")
    import compare_asr as A
    for t in ["ℇkor koto hɔ!", "Ɔkɔɔ, Kumase.", "HELLO there's"]:
        assert S.normalize(t) == A.normalize(t)


def test_cer_and_chrf():
    assert S.cer("Ɛno yɛ", "ɛno yɛ.") == 0.0
    assert S.cer("abcd", "abxd") == pytest.approx(0.25)
    assert S.chrf("the cat sat", "the cat sat") == pytest.approx(100.0)
    assert S.chrf("zzz", "the cat sat") < 20


# ----------------------------------------------------------------------------- alignment
def _logp(path, V=5, T=None, hi=0.9):
    """Log-probs whose argmax follows `path` (a token id per frame)."""
    T = T or len(path)
    lp = np.full((T, V), np.log((1 - hi) / (V - 1)))
    for t, k in enumerate(path):
        lp[t, k] = np.log(hi)
    return lp


def test_ctc_forced_align_spans():
    blank = 0
    # frames: _ a a _ b _ _ a _
    path = [0, 1, 1, 0, 2, 0, 0, 1, 0]
    spans = S.ctc_forced_align(_logp(path), [1, 2, 1], blank)
    assert [(a, b) for a, b, _ in spans] == [(1, 3), (4, 5), (7, 8)]
    assert all(p > 0.8 for _, _, p in spans)


def test_ctc_forced_align_repeated_token_needs_blank():
    assert S.ctc_forced_align(_logp([1, 1]), [1, 1], 0) is None  # needs 3 frames (a _ a)
    spans = S.ctc_forced_align(_logp([1, 0, 1]), [1, 1], 0)
    assert [(a, b) for a, b, _ in spans] == [(0, 1), (2, 3)]


def test_text_to_ctc_romanises_for_english_vocab():
    vocab = {c: i for i, c in enumerate(["<pad>", "|"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ'"))}
    words, ids, owner = S.text_to_ctc("Ɛyɛ dɛ, 100%", vocab, upper=True)
    assert words == ["Ɛyɛ", "dɛ,", "100%"]
    assert "".join(k for i in ids for k, v in vocab.items() if v == i) == "EYEDE"
    assert owner == [0, 0, 0, 1, 1]  # the number has no alignable letters


def test_text_to_ctc_keeps_twi_letters_in_mms_vocab():
    vocab = {c: i for i, c in enumerate(["<pad>", "|"] + list("abdefghiklmnoprstuwyɛɔ'"))}
    _, ids, _ = S.text_to_ctc("Ɔkɔɔ", vocab, upper=False)
    assert [k for i in ids for k, v in vocab.items() if v == i] == list("ɔkɔɔ")


def test_words_from_alignment_fills_unaligned_words():
    words, owner = ["a", "100", "b"], [0, 2]
    spans = [(2, 5, 0.9), (8, 10, 0.7)]
    out, cov = S.words_from_alignment(words, owner, spans, 0.02)
    assert out[0] == {"w": "a", "s": 0.04, "e": 0.1, "p": 0.9}
    assert out[1] == {"w": "100", "s": 0.1, "e": 0.1, "p": None}
    assert out[2]["s"] == 0.16 and cov == pytest.approx(2 / 3)


# ----------------------------------------------------------------------------- filter / voices / cost
CUT = {"max_cer": 0.1, "min_bt_chrf": 35, "min_dur_ratio": 0.3, "max_dur_ratio": 3.0, "min_align_coverage": 0.8,
       "require_align": True}
GOOD_ALIGN = {"words": [{"w": "x"}], "coverage": 1.0}


def _rec(**f):
    base = {"cer": 0.05, "bt_chrf": 50.0, "dur_ratio": 1.0}
    return {"status": "ok", "filter": base | f, "align": {"source": GOOD_ALIGN, "target": GOOD_ALIGN}}


def test_decide_keep():
    assert S.decide_keep(_rec(), CUT) == (True, [])
    assert S.decide_keep(_rec(cer=0.3, bt_chrf=10), CUT)[1] == ["cer", "bt_chrf"]
    assert S.decide_keep(_rec(bt_chrf=None), CUT | {"min_bt_chrf": None})[0]
    r = _rec()
    r["align"]["target"] = {"words": [], "coverage": 0}
    assert S.decide_keep(r, CUT)[1] == ["align_target"]
    assert S.decide_keep({"status": "skipped_duration"}, CUT) == (False, ["skipped_duration"])


def test_pick_voices_is_stable_and_gender_aware():
    vs = S.DEFAULT_KOKORO_VOICES
    a = S.pick_voices("item1", None, vs, "kokoro", 1, False)
    assert a == S.pick_voices("item1", None, vs, "kokoro", 1, False)
    assert len(set(S.pick_voices("item1", None, vs, "kokoro", 3, False))) == 3
    assert all(v[1] == "f" for v in S.pick_voices("x", "Female", vs, "kokoro", 2, True))


def test_project_cu_rates():
    p = S.project_cu(3.6)  # 10k pairs = 10 GPU hours
    assert p == {"A100_cu_per_10k": 131.0, "L4_cu_per_10k": 27.3, "gpu_hours_per_10k": 10.0}
    assert S.cu_rate_for("NVIDIA L4") == 2.73 and S.cu_rate_for("NVIDIA A100-SXM4-40GB") == 13.1
    assert S.cu_rate_for("cpu") == 0.0


def test_eval_exclusion_file_has_220_texts():
    lines = S.EVAL_EXCLUDE.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id\ttext" and len(lines) == 221


def test_excluded_matches_sentences_and_eval_texts():
    ex = {"texts": {S.normalize("Ɔkɔɔ fie.")},
          "eval_texts": {S.normalize("Mmarima nsia ne mmaayewa mmienu ahyia wɔ hyiadan baako mu")}}
    assert S.excluded("Me din de Kofi. Ɔkɔɔ fie.", "tw", ex)
    assert S.excluded("Nsɛm bi: mmarima nsia ne mmaayewa mmienu ahyia wɔ hyiadan baako mu, na", "tw", ex)
    assert not S.excluded("Me din de Kofi.", "tw", ex)


# ----------------------------------------------------------------------------- end to end with fakes
def _wav_bytes(secs, sr=16000, f=220.0):
    import soundfile as sf
    t = np.arange(int(secs * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(2 * np.pi * f * t).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def fake_source(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = tmp_path / "src"
    d.mkdir()
    texts = ["Me din de Kofi.", "Ɔkɔɔ fie.", "Yɛfrɛ no Ama.", "Ɛnnɛ yɛ Memeneda.", "Nsuo reto.", "Aduane no yɛ dɛ.",
             "Test sentence kept out."]
    tbl = pa.table({"id": [f"u{i}" for i in range(len(texts))], "speaker_id": ["s1"] * len(texts),
                    "gender": ["Female", "Male"] * 3 + ["Male"], "transcription": texts,
                    "audio": [{"bytes": _wav_bytes(1.0 + 0.1 * i), "path": None} for i in range(len(texts))]})
    pq.write_table(tbl, d / "aka-train-0.parquet", row_group_size=2)
    pq.write_table(pa.table({"transcription": ["Test sentence kept out."]}), d / "aka-heldout-0.parquet")
    monkeypatch.setitem(S.SOURCES, "fake_tw", {**S.SOURCES["waxal_aka"], "local_dir": str(d),
                                               "pattern": "aka-train-*.parquet",
                                               "exclude_patterns": ["aka-heldout-*.parquet"], "repo": "fake/waxal"})
    return d


class FakeMT:
    def translate(self, texts, src, tgt):
        return [f"english for {t}" if tgt == "eng_Latn" else t.replace("english for ", "") for t in texts]


class FakeTTS:
    sr, engine = 24000, "fake"

    def synth(self, texts, voices):
        return [np.full(int(0.08 * len(t) * self.sr), 0.1, np.float32) for t in texts]

    def model_name(self):
        return "fake-tts"


class FakeCTC:
    """Transcribes nothing (CER 1.0; the e2e runs use --max-cer 1.0) and spreads words evenly."""

    def __init__(self, lang):
        self.lang = lang

    def logprobs(self, wav16):
        return np.zeros((max(1, len(wav16) // 320), 4))

    def transcribe_lp(self, lp):
        return ""

    def align_lp(self, lp, text, dur):
        ws = text.split()
        return {"model": self.name(), "coverage": 1.0,
                "words": [{"w": w, "s": i * dur / len(ws), "e": (i + 1) * dur / len(ws), "p": 0.9} for i, w in enumerate(ws)]}

    def name(self):
        return f"fake-ctc-{self.lang}"


@pytest.fixture
def fake_models(monkeypatch):
    ctc = {"tw": FakeCTC("tw"), "en": FakeCTC("en")}
    monkeypatch.setattr(S.Models, "mt", lambda self: FakeMT())
    monkeypatch.setattr(S.Models, "bt", lambda self: FakeMT())
    monkeypatch.setattr(S.Models, "tts", lambda self: FakeTTS())
    monkeypatch.setattr(S.Models, "ctc", lambda self, lang: ctc[lang])
    monkeypatch.setattr(S, "gpu_name", lambda: "cpu")
    return ctc


def _run(out, *extra, drive=None):
    argv = ["run", "--direction", "tw2en", "--source", "fake_tw", "--out", str(out), "--shard-size", "2",
            "--device", "cpu", "--max-cer", "1.0", "--min-bt-chrf", "35"] + (["--drive-dir", str(drive)] if drive else [])
    return S.main(argv + list(extra))


def test_run_shards_manifest_and_resume_after_crash(tmp_path, fake_source, fake_models, monkeypatch):
    out, drive = tmp_path / "out", tmp_path / "drive"
    real = S.process_items
    calls = {"n": 0}

    def crash_on_second(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("session reclaimed")
        return real(*a, **k)
    monkeypatch.setattr(S, "process_items", crash_on_second)
    with pytest.raises(RuntimeError):
        _run(out, drive=drive)
    plan = json.loads((out / "plan.json").read_text())
    assert plan["n_items"] == 6 and plan["counts"]["excluded"] == 1 and plan["n_shards"] == 3
    man = json.loads((out / "manifest.json").read_text())
    assert list(man["shards"]) == ["tw2en-00000"]  # the crashed shard is not recorded
    assert (drive / "shards" / "tw2en-00000.tar").exists() and (drive / "manifest.json").exists()

    # new VM: local folder gone, resume from Drive
    import shutil
    shutil.rmtree(out)
    monkeypatch.setattr(S, "process_items", real)
    assert _run(out, drive=drive) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert sorted(man["shards"]) == ["tw2en-00000", "tw2en-00001", "tw2en-00002"]
    assert man["totals"]["pairs"] == 6 and len(man["sessions"]) == 2
    assert man["sessions"][1]["shards_done"] == 2  # shard 0 was not redone

    import tarfile
    recs = [json.loads(x) for x in (drive / "records" / "tw2en-00001.jsonl").read_text().splitlines()]
    with tarfile.open(drive / "shards" / "tw2en-00001.tar") as tf:
        names = set(tf.getnames())
    for r in recs:
        assert r["status"] == "ok" and r["target"]["text"].startswith("english for ")
        assert f"tw2en-00001/{r['source']['audio']}" in names and f"tw2en-00001/{r['target']['audio']}" in names
        assert r["align"]["source"]["words"] and r["align"]["target"]["words"]
        assert r["filter"]["bt_chrf"] == pytest.approx(100.0)
        assert r["target"]["tts"]["voice"] in S.DEFAULT_KOKORO_VOICES
    assert any(p.name.startswith("run-") for p in (drive / "logs").iterdir())

    # export with a stricter cutoff re-decides keep without recomputation
    S.main(["export", "--out", str(out), "--min-dur-ratio", "50"])
    summ = json.loads((out / "export_summary.json").read_text())
    assert summ["kept"] == 0 and summ["reject_reasons"]["dur_ratio"] == 6


def test_probe_reports_cu_projection(tmp_path, fake_source, fake_models):
    out = tmp_path / "out"
    assert _run(out, "--probe", "3") == 0
    rep = json.loads((out / "probe-3" / "probe.json").read_text())
    assert rep["items"] == 3 and rep["pairs_ok"] == 3
    assert set(rep["projection_per_10k_pairs"]) == {"A100_cu_per_10k", "L4_cu_per_10k", "gpu_hours_per_10k"}
    assert not (out / "manifest.json").exists()


def test_shard_is_done_checks_files(tmp_path):
    (tmp_path / "shards").mkdir()
    (tmp_path / "records").mkdir()
    (tmp_path / "shards" / "a.tar").write_bytes(b"x" * 10)
    (tmp_path / "records" / "a.jsonl").write_text("{}\n")
    e = {"status": "done", "tar": "shards/a.tar", "records": "records/a.jsonl", "bytes": 10}
    assert S.shard_is_done(e, tmp_path, None)
    assert not S.shard_is_done(e | {"bytes": 11}, tmp_path, None)
    assert not S.shard_is_done(e | {"status": "running"}, tmp_path, None)


def test_ctc_forced_align_long_sequence():
    # > 127 CTC states: the backtrack index must not be squeezed into the int8 backpointer dtype
    rng = np.random.default_rng(0)
    toks = list(rng.integers(1, 5, 150))
    path = []
    for k in toks:
        path += [0, int(k), int(k)]
    spans = S.ctc_forced_align(_logp(path), toks, 0)
    assert len(spans) == 150 and spans[-1][1] <= len(path)
    assert all(a < b for a, b, _ in spans)


def test_f5_backend_batches_per_voice_splits_on_oom_and_reassembles(monkeypatch):
    """F5TTS.synth without f5_tts: a fake F5Batch records each batched call."""
    import phase0_checks as P

    calls = []

    class FakeF5Batch:
        def __init__(self, ckpt, vocab, device):
            pass

        def est_frames(self, ref_wav, ref_text, texts, speed=1.0):
            return [len(t) for t in texts]

        def synth(self, ref_wav, ref_rms, ref_text, texts, nfe=32, speed=1.0, seed=0):
            if len(texts) > 2:
                raise RuntimeError("CUDA out of memory")
            calls.append((ref_text, list(texts)))
            return [np.full(len(t), 0.5, np.float32) for t in texts], {}

    monkeypatch.setattr(P, "F5Batch", FakeF5Batch)
    monkeypatch.setattr(P, "load_ref_audio", lambda path: (np.zeros(10, np.float32), 0.1))
    monkeypatch.setattr(S, "free_memory", lambda: None)
    voices = {"v1": {"ref_wav": "a.wav", "ref_text": "ref one"}, "v2": {"ref_wav": "b.wav", "ref_text": "ref two"}}
    tts = S.F5TTS("cpu", "ckpt.pt", "vocab.txt", voices, batch_size=4, max_chars=20, gap_sec=0.0, twi=True)
    texts = ["ℇno yɛ. Wo ho te sɛn?", "Me da wo ase paa.", "Akwaaba.", "Yɛbɛhyia bio ɔkyena."]
    waves = tts.synth(texts, ["v1", "v2", "v1", "v2"])
    assert all(len(b) <= 2 for _, b in calls)  # the batch of 4 was split after the fake OOM
    for ref_text, batch in calls:  # every batch uses one voice's reference
        owners = {i for i, t in enumerate(texts) for c in S.chunk_text(S.fix_twi(t), 20) if c in batch}
        assert {["v1", "v2", "v1", "v2"][i] for i in owners} == {"v1" if ref_text == "ref one" else "v2"}
    for t, w in zip(texts, waves):  # each item's chunks are joined back in order
        assert len(w) == sum(len(c) for c in S.chunk_text(S.fix_twi(t), 20))


def test_translation_problem_blocks_runaway_output_before_tts():
    assert S.translation_problem("Ɛno yɛ", "That is good.", 3.0) is None
    assert S.translation_problem("Me da wo ase", "Ɔyɛ ɔdɔ, ɛyɛ.", 3.0) is None  # ɛ/ɔ count as Latin
    assert S.translation_problem("x", "", 3.0) == "empty_translation"
    assert S.translation_problem("Ɛno yɛ", "назвою назвою riset ەتاەتا", 3.0) == "bad_translation_script"
    assert S.translation_problem("Ɛno yɛ", "word " * 40, 3.0) == "bad_translation_length"
    assert S.translation_problem("Ɛno yɛ", "word " * 40, 0) is None


def test_full_run_options_backup_only_no_source_audio_named_exports(tmp_path, fake_source, fake_models):
    """Full stage 5 settings: shards reach Drive only in the timed backups, only English audio is stored,
    every record carries len_ratio, and loose/strict manifests come from one run via export --name."""
    import tarfile
    out, drive = tmp_path / "out", tmp_path / "drive"
    sync_pushes = []
    real_push = S.DriveSync.push
    S.DriveSync.push = lambda self, paths: (sync_pushes.extend(Path(p).name for p in paths), real_push(self, paths))[1]
    try:
        assert _run(out, "--no-shard-push", "--no-source-audio", "--drop-rejected-audio", drive=drive) == 0
    finally:
        S.DriveSync.push = real_push
    assert not any(n.endswith(".tar") for n in sync_pushes)  # no per-shard copy
    assert (drive / "shards" / "tw2en-00002.tar").exists() and (drive / "manifest.json").exists()  # final backup
    recs = [json.loads(x) for x in (out / "records" / "tw2en-00000.jsonl").read_text().splitlines()]
    with tarfile.open(out / "shards" / "tw2en-00000.tar") as tf:
        names = tf.getnames()
    assert names and all(n.endswith(".tgt.flac") for n in names)
    for r in recs:
        assert r["source"]["audio"] is None and r["source"]["file"] is not None
        assert r["filter"]["len_ratio"] > 0 and r["filter"]["bt_chrf"] is not None
    man = json.loads((out / "manifest.json").read_text())
    assert man["totals"]["pairs"] == 6 and man["shards"]["tw2en-00000"]["src_hours"] > 0
    S.main(["export", "--out", str(out), "--name", "kept_loose"])
    S.main(["export", "--out", str(out), "--name", "kept_strict", "--min-dur-ratio", "50"])
    assert len((out / "pairs_kept_loose.jsonl").read_text().splitlines()) == 6
    assert (out / "pairs_kept_strict.jsonl").read_text() == ""
    assert json.loads((out / "export_summary_kept_strict.json").read_text())["name"] == "kept_strict"
