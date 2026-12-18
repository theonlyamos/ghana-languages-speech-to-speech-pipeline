"""GPU-free checks for the Phase 0 scripts. Run: python -m pytest tests/test_phase0.py

Needs numpy, pandas, scipy, soundfile, librosa, pyarrow and jiwer; the score_lm / CosyVoice
fake-model tests also need (CPU) torch and are skipped without it. No GPU or downloads.
"""
import ast
import io
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import compare_asr as A  # noqa: E402
import phase0_checks as P  # noqa: E402
import phase0_cosyvoice3 as C  # noqa: E402


# ----------------------------------------------------------------------------- compare_asr
def test_asr_normalize_maps_u2107():
    assert A.normalize("ℇkor koto hɔ") == "ɛkor koto hɔ"
    assert A.normalize("ℇkor") == A.normalize("Ɛkor") == A.normalize("ɛkor")


def test_asr_summarize_empty_is_clear_error():
    import pandas as pd

    with pytest.raises(SystemExit, match="no transcriptions"):
        A.summarize(pd.DataFrame(), None)


def test_asr_save_csv_atomic(tmp_path):
    import pandas as pd

    with pytest.raises(ValueError):
        A.save_csv_atomic(pd.DataFrame(), tmp_path / "x.csv")
    A.save_csv_atomic(pd.DataFrame([{"a": 1}]), tmp_path / "sub" / "x.csv")
    assert (tmp_path / "sub" / "x.csv").exists()
    assert not list(tmp_path.rglob("*.tmp"))


class _FakeASR:
    name = "fake-asr"
    built = 0

    def __init__(self, *a, **k):
        type(self).built += 1

    def supports(self, lang):
        return True

    def transcribe(self, wav, lang):
        return "ɛkor koto"


def _fake_clips(lang, n, seed=0, stats=None):
    if stats is not None:
        stats.update(rows_seen=3, empty_ref=0, undecodable=0, bad_duration=0, first_decode_error="")
    return [{"lang": lang, "source": "fake", "ref": "ℇkor koto", "wav": np.zeros(16000, np.float32), "dur": 1.0}
            for _ in range(3)]


def test_asr_main_writes_units_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("jiwer")
    monkeypatch.setattr(A, "load_test_clips", _fake_clips)
    monkeypatch.setattr(A, "Griot", _FakeASR)
    out = tmp_path / "asr" / "asr_comparison"
    argv = ["--langs", "aka", "--models", "griot", "--out", str(out), "--device", "cpu"]
    s = A.main(argv)
    assert A.unit_path(out, "griot", "aka").exists()
    assert (tmp_path / "asr" / "asr_comparison.csv").exists()
    assert (tmp_path / "asr" / "asr_comparison_summary.csv").exists()
    assert float(s.WER.iloc[0]) == 0.0  # ℇ in the reference now matches ɛ in the hypothesis
    built = _FakeASR.built

    def boom(*a, **k):
        raise AssertionError("should not reload data on resume")

    monkeypatch.setattr(A, "load_test_clips", boom)
    A.main(argv + ["--resume"])
    assert _FakeASR.built == built  # model not loaded when nothing is left to do


def test_asr_main_all_undecodable(tmp_path, monkeypatch):
    pytest.importorskip("jiwer")

    def none(lang, n, seed=0, stats=None):
        stats.update(rows_seen=5, empty_ref=0, undecodable=5, bad_duration=0, first_decode_error="LibsndfileError")
        return []

    monkeypatch.setattr(A, "load_test_clips", none)
    with pytest.raises(SystemExit, match="no results to score"):
        A.main(["--langs", "aka", "--models", "griot", "--out", str(tmp_path / "a"), "--device", "cpu"])


# ----------------------------------------------------------------------------- phase0_checks: io
def test_resolve_out_never_mixes(tmp_path):
    assert P.resolve_out(tmp_path, True) == tmp_path / "quick"
    assert P.resolve_out(tmp_path, False) == tmp_path / "full"
    assert P.resolve_out(tmp_path, True, exact_out=True) == tmp_path


def test_atomic_writes_and_resume_status(tmp_path):
    with pytest.raises(ValueError):
        P.write_json_atomic(tmp_path / "e.json", {})
    with pytest.raises(ValueError):
        P.write_csv_atomic(tmp_path / "e.csv", [])
    for status, done in [("ok", True), ("oom", True), ("error", False), ("skipped_gated", False)]:
        p = P.write_json_atomic(tmp_path / f"{status}.json", {"status": status, "x": np.float32(1.5)})
        assert P.unit_done(p) is done
    assert P.read_json(tmp_path / "ok.json")["x"] == 1.5
    (tmp_path / "broken.json").write_text("{half")
    assert not P.unit_done(tmp_path / "broken.json") and not P.unit_done(tmp_path / "missing.json")
    P.write_csv_atomic(tmp_path / "t.csv", [{"a": 1}, {"a": 2, "b": "ɛ"}])
    assert (tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()[0] == "a,b"
    assert not list(tmp_path.glob("*.tmp"))


def test_est_cu_and_slug():
    assert P.est_cu(3600, 1.94) == 1.94
    assert P.slug("nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps") == "nvidia__nemo-nano-codec-22khz-0.6kbps-12.5fps"


# ----------------------------------------------------------------------------- lm math
def test_bits_per_byte():
    assert P.bits_per_byte(100 * math.log(2), 100) == pytest.approx(1.0)
    st = P.text_stats(["ɛyɛ", "wo ho te sɛn"])
    assert st["total_bytes"] == len("ɛyɛ".encode()) + len("wo ho te sɛn".encode())
    assert st["total_words"] == 5
    s = P.lm_summary(st["total_bytes"] * math.log(2) * 2, 10, st)
    assert s["bits_per_byte"] == pytest.approx(2.0)
    assert s["token_ppl"] == pytest.approx(math.exp(s["total_nll_nats"] / 10))
    f = P.fertility(10, st)
    assert f["tokens_per_word"] == 2.0 and f["tokens_per_byte"] == pytest.approx(10 / st["total_bytes"])


def test_lm_prefix_and_gated():
    class Tok:
        def __init__(self, bos, eos):
            self.bos_token_id, self.eos_token_id = bos, eos

    assert P.lm_prefix(Tok(1, 2)) == ([1], "bos")
    assert P.lm_prefix(Tok(None, 151643)) == ([151643], "eos")  # Qwen base: no BOS
    assert P.lm_prefix(Tok(None, None)) == ([], "none")

    class GatedRepoError(Exception):
        pass

    assert P.is_gated_error(GatedRepoError("x"))
    assert P.is_gated_error(OSError("401 Client Error: Unauthorized"))
    assert not P.is_gated_error(ValueError("shape mismatch"))


# ----------------------------------------------------------------------------- codec metrics
SR = P.METRIC_SR


def _glide(f_start, f_end, secs=1.5, sr=SR):
    t = np.arange(int(secs * sr)) / sr
    f = np.linspace(f_start, f_end, len(t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    return (0.5 * np.sin(ph) + 0.2 * np.sin(2 * ph)).astype(np.float32)


def test_si_snr_and_align():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR).astype(np.float32)
    assert P.si_snr(x, x) > 60
    assert P.si_snr(x, 0.3 * x) > 60  # scale-invariant
    assert P.si_snr(x, x + 0.1 * rng.standard_normal(SR)) == pytest.approx(20, abs=1.0)
    delayed = np.concatenate([np.zeros(40, np.float32), x])[:SR]
    r, e, lag = P.align(x, delayed, max_lag=100)
    assert lag == 40 and P.si_snr(r, e) > 60


def test_f0_metrics_tone_contours():
    rising = _glide(120, 220)
    same = P.f0_metrics(rising, rising)
    assert same["f0_corr"] > 0.99 and same["f0_rmse_hz"] < 1.0 and same["f0_voiced_both"] > 50
    falling = P.f0_metrics(rising, _glide(220, 120))
    assert falling["f0_corr"] < -0.9 and falling["f0_rmse_cents"] > 200
    m = P.codec_metrics(rising, SR, P.resample(rising, SR, 24000), 24000)
    assert m["si_snr_db"] > 20 and m["f0_corr"] > 0.99 and m["log_mel_l1"] < 0.5


# ----------------------------------------------------------------------------- data
def _parquet(tmp_path, n=6):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf

    rows = []
    for i in range(n):
        buf = io.BytesIO()
        sf.write(buf, _glide(150, 200, secs=3.0, sr=22050), 22050, format="WAV")
        rows.append({"id": f"c{i}", "transcription": f"Ↄdze atre no redzidzi wɔ firi kɔɔpoo no mu {i}. ℇkor koto hɔ.",
                     "audio": {"bytes": buf.getvalue(), "path": f"c{i}.wav"}})
    p = tmp_path / "aka.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p)
    return str(p)


def test_load_texts_and_clips(tmp_path):
    p = _parquet(tmp_path)
    texts = P.load_twi_texts(4, 0, path=p)
    assert len(texts) == 4 and texts == P.load_twi_texts(4, 0, path=p)  # fixed seed
    assert all("ℇ" not in t and "Ↄ" not in t for t in texts)
    sents = P.twi_sentences(3, 0, path=p)
    assert len(sents) == 3 and all(s.endswith(".") for s in sents)
    clips = P.load_codec_clips(2, 0, path=p)
    assert len(clips) == 2 and clips[0]["sr"] == 22050 and clips[0]["dur"] == pytest.approx(3.0)


def _clip_parquet(tmp_path, secs_list, bad=0):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf

    rows = []
    for i, secs in enumerate(secs_list):
        buf = io.BytesIO()
        sf.write(buf, np.zeros(int(secs * 16000), dtype=np.float32), 16000, format="WAV")
        rows.append({"id": f"c{i}", "transcription": "x", "audio": {"bytes": buf.getvalue(), "path": f"c{i}.wav"}})
    for j in range(bad):
        rows.append({"id": f"b{j}", "transcription": "x", "audio": {"bytes": b"not audio", "path": f"b{j}.mp3"}})
    p = tmp_path / "clips.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p)
    return str(p)


def test_codec_clips_accept_waxal_length_by_default(tmp_path):
    clips = P.load_codec_clips(1, 0, path=_clip_parquet(tmp_path, [20.0]))  # WAXAL aka test: 15.15-29.96 s
    assert len(clips) == 1 and clips[0]["dur"] == pytest.approx(20.0)
    args = P.build_parser().parse_args(["codecs"])
    assert args.codec_min_s == 2.0 and args.codec_max_s == 30.0


def test_codec_clips_out_of_range_reports_counts(tmp_path):
    p = _clip_parquet(tmp_path, [20.0, 25.0])
    with pytest.raises(SystemExit) as e:
        P.load_codec_clips(2, 0, max_s=15.0, path=p)
    msg = str(e.value)
    assert "2 rows seen" in msg and "0 undecodable" in msg and "2 out of range" in msg
    assert "20.00-25.00s" in msg and "libsndfile" not in msg


def test_codec_clips_undecodable_mentions_libsndfile(tmp_path):
    with pytest.raises(SystemExit) as e:
        P.load_codec_clips(2, 0, path=_clip_parquet(tmp_path, [], bad=3))
    msg = str(e.value)
    assert "3 rows seen" in msg and "3 undecodable" in msg and "0 out of range" in msg
    assert "libsndfile" in msg and "decoded durations" not in msg


# ----------------------------------------------------------------------------- f5 prep
def test_f5_batch_prep_matches_f5_formula():
    ref = "Some call me nature, others call me mother nature."
    assert P.f5_ref_text(ref) == ref + " "
    assert P.f5_ref_text("Hello") == "Hello. "
    with pytest.raises(ValueError):
        P.f5_ref_text("  ")
    b = P.prepare_f5_batch(ref, ["Ɛyɛ dɛ paa.", "Mepa wo kyɛw, boa me."], ref_frames=300)
    rt = ref + " "
    assert b["texts"] == [rt + "Ɛyɛ dɛ paa.", rt + "Mepa wo kyɛw, boa me."]
    for t, d in zip(["Ɛyɛ dɛ paa.", "Mepa wo kyɛw, boa me."], b["durations"]):
        assert d == 300 + int(300 / len(rt.encode()) * len(t.encode()))  # infer_batch_process
    assert b["est_secs"][0] == pytest.approx(b["gen_frames"][0] * 256 / 24000)
    # ɛ/ɔ are 2 UTF-8 bytes: the byte-based estimate is longer than the char-based one.
    assert P.f5_duration_frames(300, rt, "ɛɔɛɔɛɔɛɔɛɔ") > P.f5_char_duration_frames(300, rt, "ɛɔɛɔɛɔɛɔɛɔ")
    # under 10 bytes F5 slows the speed to 0.3x
    assert P.f5_duration_frames(300, rt, "Aane") == 300 + int(300 / len(rt) * 4 / 0.3)


def test_load_ref_audio_soundfile(tmp_path):
    import soundfile as sf

    sf.write(tmp_path / "r.wav", 0.01 * _glide(150, 200, secs=14.0), SR)
    wav, rms = P.load_ref_audio(str(tmp_path / "r.wav"))
    assert len(wav) == int(12.0 * 24000)  # clipped to 12 s, resampled to 24 kHz
    assert rms < 0.1 and np.sqrt(np.mean(wav ** 2)) == pytest.approx(0.1, rel=1e-3)


def _ckpt(path: Path, complete=True):
    """A torch-style zip checkpoint: data.pkl plus a tensor storage record (complete), or neither."""
    with zipfile.ZipFile(path, "w") as z:
        if complete:
            z.writestr("archive/data.pkl", b"x")
            z.writestr("archive/data/0", b"\0" * 8)
        else:
            z.writestr("archive/other", b"x")


def test_find_f5_twi(tmp_path):
    import os
    import time

    drive, local = tmp_path / "drive", tmp_path / "local"
    assert P.find_f5_twi(drive, local) is None
    drive.mkdir()
    (drive / "vocab.txt").write_text(" \na\nɛ\n", encoding="utf-8")
    assert P.find_f5_twi(drive, local) is None  # no checkpoint -> caller falls back to pretrained
    (drive / "ref.wav").write_bytes(b"RIFF")
    (drive / "ref.txt").write_text("Ɛyɛ.\n", encoding="utf-8")
    _ckpt(drive / "model_backup_a.pt")
    _ckpt(drive / "model_backup_b.pt", complete=False)  # newer but half-written
    now = time.time()
    os.utime(drive / "model_backup_a.pt", (now - 100, now - 100))
    info = P.find_f5_twi(drive, local)
    assert info["ckpt"] == str(drive / "model_backup_a.pt") and info["ckpts"] == [str(drive / "model_backup_a.pt")]
    assert info["vocab"] == str(local / "vocab.txt") and (local / "vocab.txt").exists()
    assert info["ref_text"] == "Ɛyɛ."


def test_f5_sweep_summary():
    rows = [{"items": 4, "secs": 2.0, "audio_secs": 20.0, "min_dur": 4.0, "max_dur": 6.0},
            {"items": 4, "secs": 2.0, "audio_secs": 20.0, "min_dur": 3.0, "max_dur": 5.0}]
    s = P.f5_sweep_summary(rows, 1.94)
    assert s["rtf"] == pytest.approx(0.1) and s["audio_hours_per_gpu_hour"] == pytest.approx(10.0)
    assert s["cu_per_100h_audio"] == pytest.approx(19.4) and s["n_items"] == 8
    assert s["min_dur"] == 3.0 and s["max_dur"] == 6.0


# ----------------------------------------------------------------------------- summary
def test_summary_merges_everything(tmp_path):
    out = tmp_path / "quick"
    (out / "asr").mkdir(parents=True)
    (out / "asr" / "asr_comparison_summary.csv").write_text(
        "model,lang,clips,WER,CER,sec_per_clip,rtf,errors\ngriot-nano-1,aka,20,40.5,12.1,0.1,0.02,0\n")
    P.write_json_atomic(out / "codecs" / "kyutai__mimi" / "result.json",
                        {"status": "ok", "model": "kyutai/mimi", "mean_si_snr_db": 3.2, "mean_f0_corr": 0.9,
                         "run_secs": 10.0, "rows": [{"big": 1}]})
    P.write_json_atomic(out / "lm" / "Qwen__Qwen3-0.6B-Base.json",
                        {"status": "ok", "model": "Qwen/Qwen3-0.6B-Base", "bits_per_byte": 1.8, "run_secs": 20.0})
    P.write_json_atomic(out / "lm" / "meta-llama__Llama-3.2-1B.json",
                        {"status": "skipped_gated", "model": "meta-llama/Llama-3.2-1B"})
    P.write_json_atomic(out / "f5" / "throughput" / "twi__b2__nfe32.json",
                        {"status": "ok", "ckpt_name": "twi", "batch_size": 2, "rtf": 0.2, "run_secs": 30.0})
    P.write_json_atomic(out / "f5" / "throughput" / "twi__b1__nfe32.json",
                        {"status": "ok", "ckpt_name": "twi", "batch_size": 1, "rtf": 0.3, "run_secs": 30.0})
    P.write_json_atomic(out / "f5" / "en_to_twi" / "twi.json", {"status": "ok", "ckpt_name": "twi", "run_secs": 10.0})
    P.write_json_atomic(out / "cosyvoice3" / "results.json",
                        {"status": "error", "stage": "load", "error": "ImportError('x')", "traceback": "long"})
    P.main(["summary", "--out", str(tmp_path), "--quick"])
    md = (out / "phase0_summary.md").read_text(encoding="utf-8")
    res = json.loads((out / "phase0_summary.json").read_text(encoding="utf-8"))
    assert "griot-nano-1" in md and "kyutai/mimi" in md and "skipped_gated" in md and "ImportError" in md
    assert [r["batch_size"] for r in res["f5_throughput"]] == [1, 2]
    assert "rows" not in res["codecs"][0] and "traceback" not in res["cosyvoice3"]
    assert res["gpu_run_secs_total"] == pytest.approx(100.0)
    assert res["est_cu_total"] == pytest.approx(P.est_cu(100.0, 2.73))


def test_cli_parses_all_checks():
    for check in ("codecs", "lm", "f5", "summary", "all"):
        a = P.build_parser().parse_args([check, "--quick"])
        assert a.check == check and a.cu_per_hour == 2.73
    a = P.build_parser().parse_args(["lm"])
    assert a.lms == P.LMS_OPEN + P.LMS_GATED and a.f5_twi_dir == P.F5_TWI_DIR


# ----------------------------------------------------------------------------- cosyvoice3
def test_cosyvoice_prompt_format():
    assert C.prompt_text("Hello there.") == "You are a helpful assistant.<|endofprompt|>Hello there."
    already = "You are a helpful assistant.<|endofprompt|>Hi."
    assert C.prompt_text(already) == already


def test_cosyvoice_failure_writes_structured_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "phase0_cosyvoice3.py"),
                        "--cosyvoice-repo", str(tmp_path / "nope"), "--model-dir", str(tmp_path / "nomodel"),
                        "--out", str(tmp_path), "--quick", "--en-ref", str(tmp_path / "missing.wav"),
                        "--en-ref-text", "Hi."], capture_output=True, text=True)
    assert r.returncode == 1, r.stderr
    res = json.loads((tmp_path / "quick" / "cosyvoice3" / "results.json").read_text())
    assert res["status"] == "error" and res["stage"] == "validate"  # missing --en-ref is caught before loading
    assert res["error"] and res["traceback"] and res["versions"]["python"]
    assert not list(tmp_path.rglob("*.tmp"))


def test_cosyvoice_skips_finished(tmp_path):
    C.write_json_atomic(tmp_path / "full" / "cosyvoice3" / "results.json", {"status": "ok"})
    assert C.main(["--out", str(tmp_path)]) == 0


# ----------------------------------------------------------------------------- notebook
def test_notebook_is_valid():
    nb = json.loads((ROOT / "phase0_full_duplex_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "L4"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 8
    for c in code:
        src = "".join(c["source"])
        ast.parse("\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))))
    text = "".join("".join(c["source"]) for c in nb["cells"])
    for needle in ("PHASE0_RUN_CODECS", "PHASE0_RUN_COSYVOICE", "cv3_build_constraints.txt", "setuptools<81",
                   "QUICK = ", "DRIVE_ROOT", "F5_TWI_DIR", "HF_TOKEN", "phase0_checks.py lm",
                   "phase0_checks.py codecs", "phase0_checks.py f5", "phase0_cosyvoice3.py", "-p 3.10",
                   "phase0_checks.py summary", "compare_asr.py"):
        assert needle in text, needle
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))


# ============================================================================ regression tests (pre-commit audit)
def _strict_json(path):
    def bad(c):
        raise ValueError(f"non-standard JSON constant {c}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad)


# ----------------------------------------------------------------------------- score_lm (fake causal LMs)
class _Tok:
    """Characters -> ids 2..V-1; 0 = pad, 1 = BOS/EOS."""

    def __init__(self, V=13, bos=1, eos=1, pad=0):
        self.V, self.bos_token_id, self.eos_token_id, self.pad_token_id = V, bos, eos, pad

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + ord(c) % (self.V - 2) for c in text]}


def _trigram_lm(V=13, seed=0, oom_above=None):
    """Causal LM whose logits at t depend on tokens t and t-1: windowed scoring equals
    full-sequence scoring only if every scored target keeps its previous token as context."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.a = torch.nn.Parameter(torch.randn(V, V, generator=g))
            self.b = torch.nn.Parameter(torch.randn(V, V, generator=g))
            self.batches = []

        def forward(self, input_ids, attention_mask=None):
            self.batches.append(input_ids.shape[0])
            if oom_above is not None and input_ids.shape[0] > oom_above:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            prev = torch.cat([torch.zeros_like(input_ids[:, :1]), input_ids[:, :-1]], dim=1)
            return SimpleNamespace(logits=self.a[input_ids] + self.b[prev])

    return M()


def _full_nll(model, seq):
    """Reference: one pass over the whole sequence, every target 1..n-1."""
    import torch
    import torch.nn.functional as F

    x = torch.tensor([seq])
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, :-1]
    return float(F.cross_entropy(logits, x[0, 1:], reduction="sum"))


LONG = "Ɔdze atre no redzidzi wɔ firi kɔɔpoo no mu, na ɛkor koto hɔ " * 3


def test_lm_windows_cover_every_target_once():
    for n in range(0, 40):
        for L in (2, 3, 4, 7, 16):
            wins = P.lm_windows(n, L)
            got = [t for a, b, first in wins for t in range(first, b)]
            assert got == list(range(1, n)), (n, L)
            assert all(b - a <= L and a < first <= b for a, b, first in wins)
    with pytest.raises(ValueError):
        P.lm_windows(10, 1)


def test_score_lm_full_text_matches_full_sequence_nll():
    model, tok = _trigram_lm(), _Tok()
    texts = [LONG, "wo ho te sɛn", "a"]
    ref = sum(_full_nll(model, [1] + tok(t)["input_ids"]) for t in texts)
    n_tok = sum(len(tok(t)["input_ids"]) for t in texts)
    assert len(tok(LONG)["input_ids"]) > 10 * 8  # many windows at max_len 8
    r = P.score_lm(model, tok, texts, [1], bs=4, max_len=8, device="cpu")
    assert r["scored_tokens"] == n_tok and r["unscored_first_tokens"] == 0  # 100% of tokens scored
    assert r["n_windows"] > len(texts)
    assert r["total_nll"] == pytest.approx(ref, rel=1e-5)
    st = P.text_stats(texts)
    s = P.lm_summary(r["total_nll"], r["scored_tokens"], st)
    assert s["bits_per_byte"] == pytest.approx(ref / (st["total_bytes"] * math.log(2)), rel=1e-5)


def test_score_lm_right_padding_is_masked():
    model = _trigram_lm()
    tok = _Tok(pad=5)  # pad id is a real token: only the mask keeps it out of the score
    texts = [LONG[:50], "ɛyɛ", "wo ho te sɛn paa", ""]
    one = P.score_lm(model, tok, texts, [1], bs=1, max_len=12, device="cpu")
    many = P.score_lm(model, tok, texts, [1], bs=16, max_len=12, device="cpu")
    assert max(model.batches) > 1
    assert many["total_nll"] == pytest.approx(one["total_nll"], rel=1e-6)
    assert many["scored_tokens"] == one["scored_tokens"] == sum(len(tok(t)["input_ids"]) for t in texts)


def test_score_lm_without_prefix_counts_unscored_first_tokens():
    model, tok = _trigram_lm(), _Tok(bos=None, eos=None)
    assert P.lm_prefix(tok) == ([], "none")
    texts = [LONG[:40], "ab", "", "x"]
    r = P.score_lm(model, tok, texts, [], bs=8, max_len=6, device="cpu")
    n_tok = sum(len(tok(t)["input_ids"]) for t in texts)
    assert r["unscored_first_tokens"] == 3  # the three non-empty texts
    assert r["scored_tokens"] == n_tok - 3
    ref = sum(_full_nll(model, tok(t)["input_ids"]) for t in texts if len(t) > 1)
    assert r["total_nll"] == pytest.approx(ref, rel=1e-5)


def test_score_lm_empty_input_does_not_divide_by_zero(tmp_path):
    model, tok = _trigram_lm(), _Tok()
    for texts in ([], ["", ""]):
        r = P.score_lm(model, tok, texts, [1], bs=4, max_len=8, device="cpu")
        assert r["scored_tokens"] == 0 and r["total_nll"] == 0.0
        st = P.text_stats(texts)
        s = P.lm_summary(r["total_nll"], r["scored_tokens"], st)
        assert s["bits_per_byte"] is None and s["token_ppl"] is None and s["word_ppl"] is None
        f = P.fertility(0, st)
        assert f["tokens_per_word"] is None
        P.write_json_atomic(tmp_path / "lm.json", {"status": "ok", **s, **f})
        assert _strict_json(tmp_path / "lm.json")["bits_per_byte"] is None


def test_score_lm_oom_halves_batch():
    model, tok = _trigram_lm(oom_above=2), _Tok()
    texts = [LONG, "wo ho te sɛn", "ɛyɛ dɛ", "aane"]
    ref = P.score_lm(_trigram_lm(), tok, texts, [1], bs=1, max_len=8, device="cpu")
    r = P.score_lm(model, tok, texts, [1], bs=8, max_len=8, device="cpu")
    assert r["batch_size"] == 2 and r["total_nll"] == pytest.approx(ref["total_nll"], rel=1e-6)
    assert r["scored_tokens"] == ref["scored_tokens"]


def test_score_lm_oom_on_device_transfer_halves_batch(monkeypatch):
    torch = pytest.importorskip("torch")
    model, tok = _trigram_lm(), _Tok()
    texts = [LONG, "wo ho te sɛn", "ɛyɛ dɛ"]
    ref = P.score_lm(model, tok, texts, [1], bs=1, max_len=8, device="cpu")
    real_to = torch.Tensor.to
    calls = {"oom": 0}

    def to(self, *a, **k):
        if self.dim() == 2 and self.shape[0] > 1:  # moving a batch of more than one row
            calls["oom"] += 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (moving batch to device)")
        return real_to(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "to", to)
    r = P.score_lm(model, tok, texts, [1], bs=4, max_len=8, device="cpu")
    monkeypatch.undo()
    assert calls["oom"] >= 2 and r["batch_size"] == 1
    assert r["total_nll"] == pytest.approx(ref["total_nll"], rel=1e-6) and r["scored_tokens"] == ref["scored_tokens"]


def test_lm_summary_heading_names_instruct_model(tmp_path):
    out = tmp_path / "quick"
    P.write_json_atomic(out / "lm" / "x.json", {"status": "ok", "model": "meta-llama/Llama-3.2-1B-Instruct",
                                                 "bits_per_byte": float("nan"), "unscored_first_tokens": 0})
    P.main(["summary", "--out", str(tmp_path), "--quick"])
    md = (out / "phase0_summary.md").read_text(encoding="utf-8")
    assert "## Base LLMs" not in md and "Llama-3.2-1B-Instruct" in md and "0.6–1.7B LLMs" in md
    assert "ASR" in md.split("Measured GPU run time")[1]  # CU total says ASR is excluded
    assert _strict_json(out / "phase0_summary.json")["lm"][0]["bits_per_byte"] is None


# ----------------------------------------------------------------------------- strict JSON / codec metrics
def test_write_json_atomic_sanitizes_nan_and_inf(tmp_path):
    p = P.write_json_atomic(tmp_path / "r.json", {
        "status": "ok", "a": float("nan"), "b": np.float64("inf"), "c": [np.float32("nan"), 1.5],
        "d": {"e": -math.inf, "f": np.int64(3), "g": np.array([np.nan, 2.0])}, "h": np.bool_(True)})
    d = _strict_json(p)
    assert d["a"] is None and d["b"] is None and d["c"] == [None, 1.5]
    assert d["d"] == {"e": None, "f": 3, "g": [None, 2.0]} and d["h"] is True


def test_codec_metrics_record_truncation():
    x = _glide(120, 220, secs=1.5)
    full = P.codec_metrics(x, SR, x, SR)
    assert full["len_delta_secs"] == pytest.approx(0.0) and full["overlap_ratio"] == pytest.approx(1.0)
    half = P.codec_metrics(x, SR, x[: len(x) // 2], SR)
    assert half["len_delta_secs"] == pytest.approx(-0.75, abs=1e-3)
    assert half["overlap_ratio"] == pytest.approx(0.5, abs=1e-3)
    assert half["si_snr_db"] > 20  # overlap-only metrics alone would hide the truncation
    assert "len_delta_secs" in P.CODEC_KEYS and "overlap_ratio" in P.CODEC_KEYS


# ----------------------------------------------------------------------------- compare_asr resume safety
def _asr_argv(out, *extra):
    return ["--langs", "aka", "--models", "griot", "--out", str(out), "--device", "cpu", "--n", "3", *extra]


class _CountingClips:
    def __init__(self, ref="ℇkor koto", langs_empty=()):
        self.calls, self.ref, self.empty = [], ref, set(langs_empty)

    def __call__(self, lang, n, seed=0, stats=None):
        self.calls.append((lang, n))
        if stats is not None:
            stats.update(rows_seen=3, empty_ref=0, undecodable=0, bad_duration=0, first_decode_error="")
        if lang in self.empty:
            return []
        return [{"lang": lang, "source": "fake", "ref": self.ref, "wav": np.zeros(16000, np.float32), "dur": 1.0}
                for _ in range(min(n, 3))]


def test_asr_fresh_run_ignores_stale_unit_csvs(tmp_path, monkeypatch):
    pytest.importorskip("jiwer")
    import pandas as pd

    out = tmp_path / "asr" / "asr_comparison"
    stale = pd.DataFrame([{"model": "stale-model", "lang": "ewe", "source": "old", "dur": 1.0, "secs": 0.1,
                           "ref": "x", "hyp": "y", "error": ""}])
    A.save_csv_atomic(stale, A.unit_path(out, "griot", "ewe"))
    monkeypatch.setattr(A, "load_test_clips", _CountingClips(langs_empty={"ewe"}))  # ewe: no clips this run
    monkeypatch.setattr(A, "Griot", _FakeASR)
    s = A.main(["--langs", "aka", "ewe", "--models", "griot", "--out", str(out), "--device", "cpu", "--n", "3"])
    assert set(s.lang) == {"aka"} and "stale-model" not in set(s.model)
    assert "stale-model" not in (tmp_path / "asr" / "asr_comparison.csv").read_text(encoding="utf-8")


class _FailingASR(_FakeASR):
    name = "failing-asr"

    def transcribe(self, wav, lang):
        raise RuntimeError("CUDA error: device-side assert")


def test_asr_all_error_unit_is_retried_on_resume(tmp_path, monkeypatch):
    pytest.importorskip("jiwer")
    out = tmp_path / "asr" / "asr_comparison"
    clips = _CountingClips()
    monkeypatch.setattr(A, "load_test_clips", clips)
    monkeypatch.setattr(A, "Griot", _FailingASR)
    A.main(_asr_argv(out))
    meta = json.loads(A.unit_meta_path(out, "griot", "aka").read_text(encoding="utf-8"))
    assert meta["total_clips"] == 3 and meta["error_clips"] == 3
    assert A.unit_reusable(out, "griot", "aka", meta)[0] is False

    _FakeASR.built = 0
    monkeypatch.setattr(A, "Griot", _FakeASR)
    s = A.main(_asr_argv(out, "--resume"))
    assert _FakeASR.built == 1 and len(clips.calls) == 2  # data reloaded and model rebuilt
    assert int(s.errors.iloc[0]) == 0 and set(s.model) == {"fake-asr"}
    meta = json.loads(A.unit_meta_path(out, "griot", "aka").read_text(encoding="utf-8"))
    assert meta["error_clips"] == 0

    _FakeASR.built = 0
    A.main(_asr_argv(out, "--resume"))
    assert _FakeASR.built == 0 and len(clips.calls) == 2  # now a valid unit: skipped


def test_asr_resume_invalidated_by_changed_n_or_missing_meta(tmp_path, monkeypatch):
    pytest.importorskip("jiwer")
    out = tmp_path / "asr" / "asr_comparison"
    clips = _CountingClips()
    monkeypatch.setattr(A, "load_test_clips", clips)
    monkeypatch.setattr(A, "Griot", _FakeASR)
    A.main(_asr_argv(out))
    A.main(_asr_argv(out, "--resume"))
    assert len(clips.calls) == 1
    A.main(["--langs", "aka", "--models", "griot", "--out", str(out), "--device", "cpu", "--n", "5", "--resume"])
    assert clips.calls[-1] == ("aka", 5)  # --n changed: unit re-run
    A.unit_meta_path(out, "griot", "aka").unlink()  # CSV without a sidecar (e.g. older run)
    A.main(["--langs", "aka", "--models", "griot", "--out", str(out), "--device", "cpu", "--n", "5", "--resume"])
    assert len(clips.calls) == 3
    cfg = A.unit_config("griot", "griot", "aka", A.argparse.Namespace(n=5, device="cpu", griot_dir=None, mms_lora=None))
    assert A.unit_reusable(out, "griot", "aka", cfg)[0]
    assert not A.unit_reusable(out, "griot", "aka", {**cfg, "device": "cuda"})[0]
    assert not A.unit_reusable(out, "griot", "aka", {**cfg, "griot_dir": "/other"})[0]


class _DigitASR(_FakeASR):
    def transcribe(self, wav, lang):
        return "00123"


def test_asr_digit_only_text_keeps_leading_zeros(tmp_path, monkeypatch):
    pytest.importorskip("jiwer")
    import pandas as pd

    out = tmp_path / "asr" / "asr_comparison"
    monkeypatch.setattr(A, "load_test_clips", _CountingClips(ref="00123"))
    monkeypatch.setattr(A, "Griot", _DigitASR)
    A.main(_asr_argv(out))
    A.main(_asr_argv(out, "--resume"))  # merged from the unit CSV on disk
    unit = A.read_unit_csv(A.unit_path(out, "griot", "aka"))
    assert list(unit.ref) == ["00123"] * 3 and list(unit.hyp) == ["00123"] * 3
    combined = pd.read_csv(tmp_path / "asr" / "asr_comparison.csv", dtype=str, keep_default_na=False)
    assert set(combined.ref) == {"00123"} and set(combined.hyp) == {"00123"}


def test_asr_sync_uses_the_given_cuda_device(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: seen.append(device))
    A._sync("cuda:1")
    A._sync("cpu")
    assert seen == [torch.device("cuda:1")]


def test_asr_uses_monotonic_timer():
    src = (ROOT / "scripts" / "compare_asr.py").read_text(encoding="utf-8")
    assert "time.time()" not in src and "time.perf_counter()" in src


# ----------------------------------------------------------------------------- F5 recovery / OOM records
def _wav(path, secs=2.0, sr=24000, amp=0.3):
    import soundfile as sf

    t = np.arange(int(secs * sr)) / sr
    sf.write(path, (amp * np.sin(2 * np.pi * 180 * t)).astype(np.float32), sr)
    return str(path)


class _FakeF5:
    """Stands in for F5Batch: records which checkpoint it loads; synth can be made to fail."""
    loads, fail_ckpts, synth_hook = [], set(), None

    def __init__(self, ckpt, vocab, device, use_ema=True):
        type(self).loads.append(ckpt)
        if ckpt in type(self).fail_ckpts:
            raise RuntimeError("PytorchStreamReader failed reading zip archive: failed finding central directory")
        self.use_ema = use_ema
        self.dtype = "float32"

    def est_frames(self, ref_wav, ref_text, texts, speed=1.0):
        return P.prepare_f5_batch(ref_text, texts, len(ref_wav) // P.F5_HOP, speed)["durations"]

    def synth(self, ref_wav, ref_rms, ref_text, texts, nfe=32, seed=0, **kw):
        if type(self).synth_hook:
            type(self).synth_hook(ref_text, texts)
        b = P.prepare_f5_batch(ref_text, texts, len(ref_wav) // P.F5_HOP)
        sr = P.F5_SR
        t = np.arange(sr) / sr
        return [np.concatenate([0.3 * np.sin(2 * np.pi * 200 * t), np.zeros(sr // 4)]).astype(np.float32)
                for _ in texts], b


@pytest.fixture
def f5_env(tmp_path, monkeypatch):
    _FakeF5.loads, _FakeF5.fail_ckpts, _FakeF5.synth_hook = [], set(), None
    monkeypatch.setattr(P, "F5Batch", _FakeF5)
    en = _wav(tmp_path / "en.wav")
    monkeypatch.setattr(P, "f5_bundled_en_ref", lambda: en)
    drive, local = tmp_path / "drive", tmp_path / "local"
    drive.mkdir()
    (drive / "vocab.txt").write_text(" \na\nɛ\n", encoding="utf-8")
    _wav(drive / "ref.wav")
    (drive / "ref.txt").write_text("Ɛyɛ dɛ paa.\n", encoding="utf-8")
    now = __import__("time").time()
    for i, n in enumerate(("model_backup_a.pt", "model_backup_b.pt")):
        _ckpt(drive / n)
        __import__("os").utime(drive / n, (now - 100 + 50 * i, now - 100 + 50 * i))  # b is newer
    sents = tmp_path / "sents.txt"
    sents.write_text("\n".join(f"Ɔdze atre no redzidzi wɔ firi kɔɔpoo no mu {i}." for i in range(6)), encoding="utf-8")

    def run(*extra):
        P.main(["f5", "--out", str(tmp_path / "res"), "--quick", "--device", "cpu", "--f5-twi-dir", str(drive),
                "--f5-local-dir", str(local), "--f5-text-file", str(sents), "--f5-clone-n", "2", *extra])
        return tmp_path / "res" / "quick" / "f5"

    return {"drive": drive, "local": local, "run": run, "en": en}


def test_f5_falls_back_to_older_slot_when_newest_fails_to_load(f5_env):
    drive = f5_env["drive"]
    _FakeF5.fail_ckpts = {str(drive / "model_backup_b.pt")}
    f5 = f5_env["run"]("--f5-batch-sizes", "1")
    assert _FakeF5.loads == [str(drive / "model_backup_b.pt"), str(drive / "model_backup_a.pt")]
    rec = _strict_json(f5 / "throughput" / "twi__b1__nfe32__bucketed.json")
    assert rec["status"] == "ok" and rec["fallback"] is False
    assert rec["ckpt_loaded"] == str(drive / "model_backup_a.pt")
    assert [f["ckpt"] for f in rec["ckpt_failures"]] == [str(drive / "model_backup_b.pt")]
    assert rec["ref_source"] == "twi_dir" and rec["use_ema"] is True
    clone = _strict_json(f5 / "en_to_twi" / "twi.json")
    assert clone["status"] == "ok" and clone["ckpt_loaded"] == str(drive / "model_backup_a.pt")


def test_f5_all_slots_fail_falls_back_to_pretrained(f5_env):
    drive = f5_env["drive"]
    _FakeF5.fail_ckpts = {str(drive / "model_backup_b.pt"), str(drive / "model_backup_a.pt")}
    f5 = f5_env["run"]("--f5-batch-sizes", "1", "--f5-no-ema")
    assert _FakeF5.loads[-1] == ""
    rec = _strict_json(f5 / "throughput" / "pretrained_fallback__b1__nfe32__bucketed.json")
    assert rec["status"] == "ok" and rec["fallback"] is True and rec["ckpt_loaded"] == "pretrained:F5TTS_v1_Base"
    assert len(rec["ckpt_failures"]) == 2 and rec["use_ema"] is False
    assert not (f5 / "throughput" / "twi__b1__nfe32__bucketed.json").exists()


def test_f5_bucket_batches_group_similar_lengths():
    items = ["a", "b", "c", "d", "e", "f"]
    frames = [10, 50, 20, 40, 30, 50]
    assert P.f5_bucket_batches(items, 2, frames) == [["b", "f"], ["d", "e"], ["c", "a"]]
    assert P.f5_bucket_batches(items, 4, frames) == [["b", "f", "d", "e"], ["c", "a"]]
    assert P.f5_bucket_batches(items, 1, frames) == [["b"], ["f"], ["d"], ["e"], ["c"], ["a"]]
    # bucketing never computes more padded frames than input order
    def padded(batches):
        f = dict(zip(items, frames))
        return sum(P.f5_padding([f[x] for x in bt])["frames_padded"] for bt in batches)
    in_order = [items[i:i + 2] for i in range(0, 6, 2)]
    assert padded(P.f5_bucket_batches(items, 2, frames)) == 220 < padded(in_order) == 280


def test_f5_frame_stats():
    assert P.f5_padding([100, 300, 200]) == {"frames_padded": 900, "frames_useful": 600}
    rows = [{"items": 2, "secs": 1.0, "audio_secs": 4.0, "min_dur": 1.0, "max_dur": 3.0,
             "frames_padded": 600, "frames_useful": 400},
            {"items": 2, "secs": 1.0, "audio_secs": 4.0, "min_dur": 1.0, "max_dur": 3.0,
             "frames_padded": 400, "frames_useful": 400}]
    s = P.f5_sweep_summary(rows, 2.73)
    assert s["pad_waste_frac"] == pytest.approx(0.2) and s["ms_per_kframe"] == pytest.approx(2000.0)
    assert "pad_waste_frac" not in P.f5_sweep_summary([{k: v for k, v in rows[0].items() if "frames" not in k}], 2.73)


def test_f5_sweep_bucketed_and_unbucketed_units_are_separate(f5_env):
    seen = []
    _FakeF5.synth_hook = lambda ref_text, texts: seen.append(list(texts))
    f5 = f5_env["run"]("--f5-batch-sizes", "2", "--f5-sweep-n", "6", "--f5-no-bucket")
    old = _strict_json(f5 / "throughput" / "twi__b2__nfe32.json")
    assert old["status"] == "ok" and old["bucketed"] is False and old["n_items"] == 6
    assert old["model_dtype"] == "float32" and old["ref_frames"] > 0
    assert all({"frames_padded", "frames_useful"} <= set(r) for r in old["rows"])
    seen.clear()
    f5 = f5_env["run"]("--f5-batch-sizes", "2", "--f5-sweep-n", "6")
    new = _strict_json(f5 / "throughput" / "twi__b2__nfe32__bucketed.json")
    assert new["status"] == "ok" and new["bucketed"] is True and new["n_items"] == 6
    assert len([b for b in seen if len(b) == 2]) == 3
    assert new["pad_waste_frac"] <= old["pad_waste_frac"]


def test_f5_ckpt_integrity_needs_tensor_records(tmp_path):
    _ckpt(tmp_path / "ok.pt")
    with zipfile.ZipFile(tmp_path / "pkl_only.pt", "w") as z:
        z.writestr("archive/data.pkl", b"x")
    (tmp_path / "trunc.pt").write_bytes((tmp_path / "ok.pt").read_bytes()[:30])
    assert P.f5_ckpt_complete(tmp_path / "ok.pt")
    assert not P.f5_ckpt_complete(tmp_path / "pkl_only.pt")
    assert not P.f5_ckpt_complete(tmp_path / "trunc.pt")


def test_f5_stale_local_refs_are_removed(tmp_path):
    drive, local = tmp_path / "drive", tmp_path / "local"
    drive.mkdir()
    local.mkdir()
    (drive / "vocab.txt").write_text("a\n", encoding="utf-8")
    _ckpt(drive / "model_last.pt")
    (local / "ref.wav").write_bytes(b"RIFF-old-source")
    (local / "ref.txt").write_text("old source transcript", encoding="utf-8")
    info = P.find_f5_twi(drive, local)
    assert info["ref_wav"] is None and info["ref_text"] is None
    assert not (local / "ref.wav").exists() and not (local / "ref.txt").exists()


def test_f5_silent_twi_ref_is_tagged_bundled_fallback(f5_env, tmp_path):
    import soundfile as sf

    sf.write(f5_env["drive"] / "ref.wav", np.zeros(24000, np.float32), 24000)
    f5 = f5_env["run"]("--f5-batch-sizes", "1")
    rec = _strict_json(f5 / "throughput" / "twi__b1__nfe32__bucketed.json")
    assert rec["status"] == "ok" and rec["ref_source"] == "bundled_en_fallback" and rec["ref"] == f5_env["en"]
    assert "silent" in rec["ref_source_note"]


def test_f5_batch_sizes_sorted_and_validated(f5_env):
    ns = __import__("argparse").Namespace
    assert P.f5_batch_sizes(ns(f5_batch_sizes=[4, 1, 2, 2], quick=True)) == [1, 2, 4]
    with pytest.raises(SystemExit):
        P.f5_batch_sizes(ns(f5_batch_sizes=[2, 0], quick=True))

    def oom_from_4(ref_text, texts):
        if len(texts) >= 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")

    _FakeF5.synth_hook = oom_from_4
    f5 = f5_env["run"]("--f5-batch-sizes", "4", "1", "2")
    st = {B: _strict_json(f5 / "throughput" / f"twi__b{B}__nfe32__bucketed.json")["status"] for B in (1, 2, 4)}
    assert st == {1: "ok", 2: "ok", 4: "oom"}  # unsorted input would stop at B=4 before timing 1 and 2


def test_f5_warmup_oom_writes_structured_records(f5_env):
    calls = {"n": 0}

    def warmup_oom(ref_text, texts):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

    _FakeF5.synth_hook = warmup_oom
    f5 = f5_env["run"]("--f5-batch-sizes", "1", "2")
    for B in (1, 2):
        rec = _strict_json(f5 / "throughput" / f"twi__b{B}__nfe32__bucketed.json")
        assert rec["status"] == "oom" and rec["stage"] == "warmup" and "out of memory" in rec["error"]
    assert _strict_json(f5 / "en_to_twi" / "twi.json")["status"] == "ok"  # cloning still ran


def test_f5_clone_oom_and_load_error_write_structured_records(f5_env):
    def clone_oom(ref_text, texts):
        if ref_text.startswith("Hello"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

    _FakeF5.synth_hook = clone_oom
    f5 = f5_env["run"]("--f5-batch-sizes", "1", "--en-ref", f5_env["en"], "--en-ref-text", "Hello there.")
    rec = _strict_json(f5 / "en_to_twi" / "twi.json")
    assert rec["status"] == "oom" and rec["stage"] == "en_to_twi" and rec["rows"] == []
    assert _strict_json(f5 / "throughput" / "twi__b1__nfe32__bucketed.json")["status"] == "ok"

    _FakeF5.synth_hook = None
    _FakeF5.fail_ckpts = {""}  # pretrained load fails too (non-OOM error)
    out = f5_env["run"]("--f5-ckpts", "pretrained", "--f5-batch-sizes", "1")
    rec = _strict_json(out / "throughput" / "pretrained__b1__nfe32__bucketed.json")
    assert rec["status"] == "error" and rec["stage"] == "load" and rec["traceback"]
    assert _strict_json(out / "en_to_twi" / "pretrained.json")["stage"] == "load"


def test_f5_en_ref_and_text_must_be_paired(f5_env):
    with pytest.raises(SystemExit, match="together"):
        f5_env["run"]("--en-ref", f5_env["en"])
    with pytest.raises(SystemExit, match="together"):
        f5_env["run"]("--en-ref-text", "Hello there.")


def test_f5_char_estimate_uses_same_short_text_rule():
    rt = P.f5_ref_text("Some call me nature, others call me mother nature.")
    assert P.f5_char_duration_frames(300, rt, "Aane") == 300 + int(300 / len(rt) * 4 / 0.3)
    assert P.f5_char_duration_frames(300, rt, "Aane", speed=2.0) == 300 + int(300 / len(rt) * 4 / 0.6)
    s = "Ɔdze atre no redzidzi."
    assert P.f5_char_duration_frames(300, rt, s) == 300 + int(300 / len(rt) * len(s))
    # ASCII-only text: byte and char estimates must agree exactly, short or long
    for t in ("Aane", "Mepa wo kyew"):
        assert P.f5_char_duration_frames(300, rt, t) == P.f5_duration_frames(300, rt, t)


# ----------------------------------------------------------------------------- cosyvoice3 guards
class _FakeCV:
    sample_rate = 24000
    plan = []  # per sentence: list of chunk sizes

    def inference_zero_shot(self, text, ptext, ref, stream=True, **kw):
        import torch

        sizes = type(self).plan.pop(0) if type(self).plan else [2400, 2400]
        for n in sizes:
            yield {"tts_speech": torch.full((1, n), 0.1)}


def _cv_run(tmp_path, monkeypatch, plan, *extra, ref=True, model=None):
    pytest.importorskip("torch")
    _FakeCV.plan = [list(p) for p in plan]
    model = _FakeCV() if model is None else model
    monkeypatch.setattr(C, "load_model", lambda repo, model_dir, **kw: model)
    argv = ["--out", str(tmp_path), "--quick", "--en-ref-text", "Hi."]
    if ref:
        argv += ["--en-ref", _wav(tmp_path / "en.wav")]
    rc = C.main(argv + list(extra))
    return rc, json.loads((tmp_path / "quick" / "cosyvoice3" / "results.json").read_text(encoding="utf-8"))


def test_cosyvoice_ttfa_ignores_empty_chunks_and_records_device(tmp_path, monkeypatch):
    rc, res = _cv_run(tmp_path, monkeypatch, [[0, 2400, 2400], [2400]])
    assert rc == 0 and res["status"] == "ok"
    assert res["rows"][0]["chunks"] == 2 and res["rows"][0]["empty_chunks"] == 1
    assert res["rows"][0]["audio_secs"] == pytest.approx(0.2) and res["ttfa_cold_secs"] is not None
    assert res["device"] == "cpu" and res["gpu_name"] is None and res["is_l4"] is False


@pytest.mark.parametrize("frontend, expected", [("wetext", "wetext"), ("ttsfrd", "ttsfrd"), ("", ""),
                                                 ("no-attr", None), ("no-frontend", None)])
def test_cosyvoice_records_text_frontend(tmp_path, monkeypatch, frontend, expected):
    from types import SimpleNamespace

    model = _FakeCV()
    if frontend == "no-attr":
        model.frontend = SimpleNamespace()
    elif frontend != "no-frontend":
        model.frontend = SimpleNamespace(text_frontend=frontend)
    rc, res = _cv_run(tmp_path, monkeypatch, [[2400], [2400]], model=model)
    assert rc == 0 and res["status"] == "ok"
    assert "text_frontend" in res and res["text_frontend"] == expected


@pytest.mark.parametrize("plan", [[[0, 0]], [[]]])
def test_cosyvoice_empty_audio_is_an_error(tmp_path, monkeypatch, plan):
    rc, res = _cv_run(tmp_path, monkeypatch, plan)
    assert rc == 1 and res["status"] == "error" and res["stage"] == "synth"
    assert "no audio" in res["error"] and res["device"] == "cpu"
    assert not list((tmp_path / "quick" / "cosyvoice3").glob("*.wav"))


def test_cosyvoice_require_cuda_fails_on_cpu(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    rc, res = _cv_run(tmp_path, monkeypatch, [], "--require-cuda")
    assert rc == 1 and res["stage"] == "validate" and "require-cuda" in res["error"]


def test_cosyvoice_missing_ref_is_validate_stage(tmp_path, monkeypatch):
    rc, res = _cv_run(tmp_path, monkeypatch, [], ref=False)
    assert rc == 1 and res["stage"] == "validate" and "en-ref" in res["error"]


@pytest.mark.parametrize("content", ["[1, 2]", "\"ok\"", "null", "{half"])
def test_cosyvoice_non_object_results_json_does_not_crash_resume(tmp_path, content):
    res_path = tmp_path / "quick" / "cosyvoice3" / "results.json"
    res_path.parent.mkdir(parents=True)
    res_path.write_text(content, encoding="utf-8")
    rc = C.main(["--out", str(tmp_path), "--quick", "--en-ref", str(tmp_path / "missing.wav"), "--en-ref-text", "Hi."])
    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert rc == 1 and res["status"] == "error" and res["stage"] in ("import", "validate")


def test_summary_surfaces_cosyvoice_gpu(tmp_path):
    out = tmp_path / "quick"
    P.write_json_atomic(out / "cosyvoice3" / "results.json",
                        {"status": "ok", "stage": "done", "device": "cpu", "gpu_name": None, "is_l4": False,
                         "ttfa_cold_secs": 0.5, "run_secs": 3.0})
    P.main(["summary", "--out", str(tmp_path), "--quick"])
    md = (out / "phase0_summary.md").read_text(encoding="utf-8")
    assert "gpu_name" in md and "did not run on an L4" in md
    assert _strict_json(out / "phase0_summary.json")["cosyvoice3"]["device"] == "cpu"


# ----------------------------------------------------------------------------- notebook: headless + venv isolation
def _nb():
    return json.loads((ROOT / "phase0_full_duplex_colab.ipynb").read_text(encoding="utf-8"))


def _cell(nb, cid):
    return "".join(next(c for c in nb["cells"] if c.get("id") == cid)["source"])


def test_notebook_ids_unique_and_code_compiles():
    nb = _nb()
    ids = [c.get("id") for c in nb["cells"]]
    assert all(ids) and len(ids) == len(set(ids))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "\n".join(l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("!", "%")))
            compile(src, c["id"], "exec")
    text = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "python scripts/" not in text and "\"pip " not in text and "'pip " not in text  # always sys.executable
    for cid in ("cell-6", "cell-8", "cell-10", "cell-12", "cell-16"):
        assert "{PY_SYS}" in _cell(nb, cid), cid
    md = _cell(nb, "cell-0")
    assert "ASR is not included" in md and "oom" in md and "not retried" in md and "Llama-3.2-1B-Instruct" in md
    assert "PHASE0_MOUNT_DRIVE=0" in md and "colab stop" in md


def _fake_colab(monkeypatch, mounts):
    import types

    google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda path, **k: mounts.append(path))
    colab.userdata = types.SimpleNamespace(get=lambda k: None)
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)


@pytest.mark.parametrize("mount_env, in_colab, expect_mount", [("0", True, False), ("1", True, True),
                                                               ("1", False, False)])
def test_notebook_headless_drive_mount(tmp_path, monkeypatch, mount_env, in_colab, expect_mount):
    nb, mounts = _nb(), []
    if in_colab:
        _fake_colab(monkeypatch, mounts)
    else:
        monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    monkeypatch.setenv("PHASE0_MOUNT_DRIVE", mount_env)
    monkeypatch.setenv("PHASE0_OUT_ROOT", str(tmp_path / "o u t"))  # a space: must be shell-quoted
    monkeypatch.setenv("PHASE0_QUICK", "0")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    ns = {}
    exec(compile(_cell(nb, "cell-2"), "cell-2", "exec"), ns)
    exec(compile(_cell(nb, "cell-4"), "cell-4", "exec"), ns)
    assert bool(mounts) is expect_mount and ns["MOUNT_DRIVE"] is expect_mount
    assert ns["OUT"] == tmp_path / "o u t" / "full" and ns["OUT"].is_dir()
    assert ns["DRIVE_ROOT"] == "/content/drive/MyDrive/ghana_sts/phase0"  # never overwritten
    assert f"--out '{tmp_path / 'o u t'}'" in ns["COMMON"]


def test_notebook_headless_default_out_root(tmp_path, monkeypatch):
    nb, mounts = _nb(), []
    _fake_colab(monkeypatch, mounts)
    monkeypatch.setenv("PHASE0_MOUNT_DRIVE", "0")
    monkeypatch.delenv("PHASE0_OUT_ROOT", raising=False)
    ns = {}
    exec(compile(_cell(nb, "cell-2"), "cell-2", "exec"), ns)
    src4 = _cell(nb, "cell-4").replace("OUT.mkdir(parents=True, exist_ok=True)", "pass")  # don't touch /content
    exec(compile(src4, "cell-4", "exec"), ns)
    assert not mounts and ns["OUT_ROOT"] == "/content/phase0_out"


def _run_cell14(tmp_path, monkeypatch, fail_stage=None, gpu="NVIDIA L4"):
    """Execute cell-14 with a fake run_logged: every command succeeds except the one for fail_stage."""
    import shlex

    nb = _nb()
    work = tmp_path / "cvwork"
    monkeypatch.setenv("PHASE0_CV_WORK", str(work))
    matcha = work / "CosyVoice" / "third_party" / "Matcha-TTS"
    matcha.mkdir(parents=True)
    (matcha / "setup.py").write_text("")
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, dst: Path(dst).write_bytes(b"RIFFfake"))
    patterns = {"uv_install": "pip -q install uv", "verify_py310": "version_info", "pip_torch": "torch==2.3.1 torchaudio==2.3.1 --index-url",
                "pip_reqs": "requirements.txt", "model_download": "snapshot_download", "run": "phase0_cosyvoice3.py"}
    cmds = []

    def run_logged(cmd):
        cmds.append(cmd)
        if fail_stage and patterns[fail_stage] in cmd:
            return 7, f"boom in {fail_stage}\n"
        return 0, ""

    out_root = tmp_path / "out"
    import os
    ns = {"Path": Path, "json": json, "os": os, "sys": sys, "subprocess": subprocess,  # cell-4's imports
          "RUN_COSYVOICE": True, "IN_COLAB": False, "QUICK": True, "OUT_ROOT": str(out_root),
          "OUT": out_root / "quick", "PY_SYS": shlex.quote(sys.executable), "q": shlex.quote, "GPU": gpu,
          "run_logged": run_logged, "sh": lambda cmd, check=True: run_logged(cmd)[0]}
    exec(compile(_cell(nb, "cell-14"), "cell-14", "exec"), ns)
    res_path = out_root / "quick" / "cosyvoice3" / "results.json"
    return cmds, (json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None), work


def test_notebook_cosyvoice_never_uses_ambient_python():
    src = _cell(_nb(), "cell-14")
    assert "sys.executable" not in src and "py = PY if PY.exists()" not in src
    run_lines = [l for l in src.splitlines() if "scripts/phase0_cosyvoice3.py" in l]
    assert run_lines and all("{q(str(PY))} scripts/phase0_cosyvoice3.py" in l for l in run_lines)
    for step in ("uv_install", "clone", "venv", "verify_py310", "pip_torch", "pip_reqs", "model_download",
                 "en_ref_stage"):
        assert f'"{step}"' in src, step
    # only the optional apt step may fail without stopping the setup
    assert all("apt-get" in l for l in src.splitlines() if "check=False" in l)


@pytest.mark.parametrize("stage", ["uv_install", "verify_py310", "pip_torch", "pip_reqs", "model_download"])
def test_notebook_cosyvoice_setup_failure_records_error_and_skips_benchmark(tmp_path, monkeypatch, stage):
    cmds, res, _ = _run_cell14(tmp_path, monkeypatch, fail_stage=stage)
    assert res["status"] == "error" and res["stage"] == stage and res["returncode"] == 7
    assert f"boom in {stage}" in res["tail"] and res["versions"]["kernel_python"]
    assert not any("phase0_cosyvoice3.py" in c for c in cmds)


def test_notebook_cosyvoice_success_path_runs_only_in_venv(tmp_path, monkeypatch):
    cmds, res, work = _run_cell14(tmp_path, monkeypatch, fail_stage="run")
    run = [c for c in cmds if "phase0_cosyvoice3.py" in c]
    assert len(run) == 1 and run[0].startswith(str(work / "cv3venv" / "bin" / "python") + " ")
    assert "--require-cuda" in run[0] and str(tmp_path / "out" / "quick" / "cosyvoice3" / "basic_ref_en.wav") in run[0]
    assert (tmp_path / "out" / "quick" / "cosyvoice3" / "basic_ref_en.wav").read_bytes() == b"RIFFfake"
    assert res["status"] == "error" and res["stage"] == "run" and res["returncode"] == 7  # died without results.json


def test_notebook_cosyvoice_overrides_wetext_pin(tmp_path, monkeypatch):
    """CosyVoice pins wetext==0.0.4 (ModelScope download at load); pip_reqs must override it with a bundled-FST wheel."""
    import shlex

    cmds, _, work = _run_cell14(tmp_path, monkeypatch, fail_stage="run")
    reqs = [c for c in cmds if "requirements.txt" in c]
    assert len(reqs) == 1
    argv = shlex.split(reqs[0])
    assert argv.count("--override") == 1 and argv.count("-r") == 1 and argv.count("-b") == 1
    override = Path(argv[argv.index("--override") + 1])
    assert override == work / "cv3_overrides.txt"
    assert override.read_text(encoding="utf-8") == "wetext==0.2.1\n"
    assert Path(argv[argv.index("-b") + 1]).read_text(encoding="utf-8") == "setuptools<81\n"
    assert argv[argv.index("-r") + 1] == str(work / "CosyVoice" / "requirements.txt")
    assert not any(a.startswith("wetext") for a in argv)  # a direct wetext arg would conflict with the pinned -r
    assert "setuptools<81" in argv and "transformers==4.51.3" in argv
    src = _cell(_nb(), "cell-14")
    assert "wetext==0.0.4" in src and "ModelScope" in src and "403" in src  # the why stays next to the fix


# ----------------------------------------------------------------------------- cosyvoice3 streaming speed
def test_cosyvoice_gapless_start():
    assert C.gapless_start_secs([]) is None
    assert C.gapless_start_secs([(0.5, 2.0)]) == pytest.approx(0.5)
    # chunk 2 arrives at 3.0 s but only 1 s of audio precedes it: start must be >= 2.0 s
    assert C.gapless_start_secs([(0.5, 1.0), (3.0, 1.0)]) == pytest.approx(2.0)
    # faster than real time: the first chunk dominates
    assert C.gapless_start_secs([(0.4, 1.0), (0.9, 1.0), (1.2, 2.0)]) == pytest.approx(0.4)


def test_cosyvoice_warm_stats():
    rows = [{"ttfa_secs": 0.2, "gapless_start_secs": 0.3, "run_secs": 1.0, "audio_secs": 2.0},
            {"ttfa_secs": 0.4, "gapless_start_secs": 0.5, "run_secs": 2.0, "audio_secs": 2.0}]
    w = C.warm_stats(rows)
    assert w["ttfa_warm_mean_secs"] == pytest.approx(0.3) and w["ttfa_warm_max_secs"] == pytest.approx(0.4)
    assert w["gapless_start_warm_max_secs"] == pytest.approx(0.5) and w["rtf"] == pytest.approx(0.75)


class _HopModel(_FakeCV):
    """Mimics CosyVoice3Model growing token_hop_len after each streamed chunk."""

    def __init__(self):
        from types import SimpleNamespace

        self.model = SimpleNamespace(token_hop_len=25)
        self.seen_hops, self.spk, self.calls = [], {}, []
        self.frontend = SimpleNamespace(text_frontend="wetext", text_normalize=lambda t, split=True: [t] if split else t)

    def add_zero_shot_spk(self, ptext, wav, spk_id):
        self.spk[spk_id] = (ptext, wav)

    def inference_zero_shot(self, text, ptext, ref, stream=True, **kw):
        self.seen_hops.append(self.model.token_hop_len)
        self.calls.append(kw)
        yield from super().inference_zero_shot(text, ptext, ref, stream=stream)
        self.model.token_hop_len = min(100, self.model.token_hop_len * 2)


def test_cosyvoice_resets_hop_and_caches_speaker(tmp_path, monkeypatch):
    m = _HopModel()
    rc, res = _cv_run(tmp_path, monkeypatch, [], model=m)
    assert rc == 0 and res["status"] == "ok"
    assert m.seen_hops == [25, 25, 25]  # cold + 2 warm, each starting from the trained hop
    assert all(c == {"zero_shot_spk_id": "en_ref"} for c in m.calls) and "en_ref" in m.spk
    assert [r["phase"] for r in res["rows"]] == ["cold", "warm", "warm"]
    assert res["settings"]["hop_reset"] and res["settings"]["spk_cache"]
    assert res["ttfa_cold_secs"] == res["rows"][0]["ttfa_secs"] and res["rtf"] is not None
    assert all(r["gapless_start_secs"] is not None and r["chunk_arrivals"] for r in res["rows"])
    assert (tmp_path / "quick" / "cosyvoice3" / "en_00_cold.wav").is_file()


def test_cosyvoice_legacy_flags_and_tag(tmp_path, monkeypatch):
    m = _HopModel()
    rc, res = _cv_run(tmp_path, monkeypatch, [], "--no-hop-reset", "--no-spk-cache", "--tag", "legacy", model=m)
    assert rc == 0 and m.seen_hops == [25, 50, 100] and m.calls == [{}, {}, {}]
    assert not res["settings"]["hop_reset"] and not res["settings"]["spk_cache"]


def test_cosyvoice_speed_flags_reach_load_model(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    seen = {}

    def fake_load(repo, model_dir, **kw):
        seen.update(kw)
        return _FakeCV()

    monkeypatch.setattr(C, "load_model", fake_load)
    rc = C.main(["--out", str(tmp_path), "--quick", "--en-ref-text", "Hi.", "--en-ref", _wav(tmp_path / "en.wav"),
                 "--fp16", "--load-trt", "--tag", "fast"])
    res = json.loads((tmp_path / "quick" / "cosyvoice3" / "fast" / "results.json").read_text(encoding="utf-8"))
    assert rc == 0 and seen == {"fp16": True, "load_trt": True, "load_vllm": False}
    assert res["settings"]["fp16"] and res["trt_plan"].endswith("flow.decoder.estimator.fp16.mygpu.plan")
