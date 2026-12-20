"""Unit tests for scripts/interp_demo.py: pipeline wiring with fake stage models (no downloads)."""
import json
import logging
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import interp_demo as D  # noqa: E402


class FakeASR:
    def __init__(self, name, text):
        self.name, self.text, self.calls = name, text, []

    def transcribe(self, wav16):
        self.calls.append(wav16)
        return self.text


class FakeMT:
    name = "fake-nllb"

    def __init__(self):
        self.calls = []

    def translate(self, text, src, tgt):
        self.calls.append((text, src, tgt))
        return f"<{D.LANG_CODES[tgt]}> {text}"


class FakeTTSBackend:
    sr = 24_000

    def __init__(self):
        self.calls = []

    def synth(self, texts, voices):
        self.calls.append((texts, voices))
        return [np.full(self.sr // 2, 0.1, np.float32) for _ in texts]


def make_interp(asr_text="hello", counts=None):
    counts = counts if counts is not None else {}
    stages = {
        "asr_tw": FakeASR("tw-asr", asr_text),
        "asr_en": FakeASR("en-asr", asr_text),
        "mt": FakeMT(),
        "tts_tw": D.TTS(FakeTTSBackend(), "twi", "fake-twi", provisional=True, note=D.TWI_VOICE_NOTE),
        "tts_en": D.TTS(FakeTTSBackend(), "af_heart", "fake-kokoro"),
    }

    def factory(k):
        def f():
            counts[k] = counts.get(k, 0) + 1
            return stages[k]
        return f

    return D.Interpreter({k: factory(k) for k in stages}), stages, counts


@pytest.mark.parametrize("direction,src,tgt", [("tw2en", "tw", "en"), ("en2tw", "en", "tw")])
def test_run_chains_asr_mt_tts_in_the_right_languages(direction, src, tgt):
    interp, st, _ = make_interp("me din de ama")
    audio = (np.zeros(48_000, np.int16), 48_000)  # 1 s at 48 kHz, int16 as Gradio sends it
    r = interp.run(direction, audio=audio)
    assert len(st[f"asr_{src}"].calls) == 1 and not st[f"asr_{tgt}"].calls
    assert len(st[f"asr_{src}"].calls[0]) == D.ASR_SR  # resampled to 16 kHz
    assert st["mt"].calls == [("me din de ama", src, tgt)]
    assert r.transcript == "me din de ama"
    assert r.translation == f"<{D.LANG_CODES[tgt]}> me din de ama"
    tts = st[f"tts_{tgt}"]
    assert tts.b.calls == [([r.translation], [tts.voice])]
    assert not st[f"tts_{src}"].b.calls
    assert r.sr == 24_000 and r.output_sec == pytest.approx(0.5)
    assert r.input_sec == pytest.approx(1.0)
    for k in ("asr", "mt", "tts", "total"):
        assert r.timings[k] >= 0
    assert r.timings["total"] >= r.timings["asr"] + r.timings["mt"] + r.timings["tts"]
    assert r.models == {"asr": f"{src}-asr", "mt": "fake-nllb", "tts": tts.name}
    assert (D.TWI_VOICE_NOTE in r.notes) == (tgt == "tw")


def test_typed_text_skips_asr_and_its_model_load():
    interp, st, counts = make_interp()
    r = interp.run("en2tw", text="  Thank you.  ")
    assert r.transcript == "Thank you."
    assert "asr" not in r.timings and "asr_en" not in counts and not st["asr_en"].calls
    assert st["mt"].calls == [("Thank you.", "en", "tw")]
    assert "typed text: ASR skipped" in r.notes


def test_no_speech_stops_before_mt_and_tts():
    interp, st, counts = make_interp(asr_text="  ")
    r = interp.run("tw2en", audio=(np.zeros(16_000, np.float32), 16_000))
    assert r.transcript == "" and r.audio is None
    assert "no speech recognised" in r.notes
    assert "mt" not in counts and "tts_en" not in counts
    assert set(r.timings) >= {"asr", "total"}


def test_models_load_once_and_load_time_is_reported_only_on_first_use():
    interp, _, counts = make_interp()
    r1 = interp.run("tw2en", text="a")
    r2 = interp.run("tw2en", text="b")
    assert counts == {"mt": 1, "tts_en": 1}
    assert {"load_mt", "load_tts_en"} <= set(r1.timings)
    assert not any(k.startswith("load_") for k in r2.timings)
    r3 = interp.run("en2tw", text="c")  # MT shared across directions; only the Twi voice loads
    assert counts == {"mt": 1, "tts_en": 1, "tts_tw": 1}
    assert [k for k in r3.timings if k.startswith("load_")] == ["load_tts_tw"]


def test_preload_loads_both_directions():
    interp, _, counts = make_interp()
    t = interp.preload()
    assert counts == {k: 1 for k in ("asr_tw", "mt", "tts_en", "asr_en", "tts_tw")}
    assert set(t) == {f"load_{k}" for k in counts}


def test_bad_input():
    interp, _, _ = make_interp()
    with pytest.raises(ValueError):
        interp.run("tw2xx", text="a")
    with pytest.raises(ValueError):
        interp.run("tw2en")


def test_total_excludes_model_loading():
    interp, st, _ = make_interp()
    slow_load = interp.factories["mt"]
    interp.factories["mt"] = lambda: (time.sleep(0.2), slow_load())[1]
    r = interp.run("tw2en", text="a")
    assert r.timings["load_mt"] >= 0.2 and r.timings["total"] < 0.2


def test_stage_timing_measures_the_stage():
    interp, st, _ = make_interp()
    slow = st["mt"].translate
    st["mt"].translate = lambda *a: (time.sleep(0.05), slow(*a))[1]
    r = interp.run("tw2en", text="a")
    assert r.timings["mt"] >= 0.05 and r.timings["tts"] < 0.05


def test_to_mono_float_handles_gradio_int16_stereo():
    w = np.stack([np.full(10, 16384, np.int16), np.zeros(10, np.int16)], axis=1)
    out, sr = D.to_mono_float(w, 44_100)
    assert out.dtype == np.float32 and out.shape == (10,) and sr == 44_100
    assert out[0] == pytest.approx(0.25, abs=1e-3)


def test_config_precedence_flag_over_env_over_default(monkeypatch):
    monkeypatch.setenv("INTERP_MT_MODEL", "/env/nllb")
    monkeypatch.setenv("INTERP_NUM_BEAMS", "2")
    monkeypatch.setenv("INTERP_F5_SPEED", "0.9")
    args = D.build_parser().parse_args(["run", "--direction", "tw2en", "--text", "x", "--num-beams", "5"])
    cfg = D.Config.from_args(args)
    assert cfg.mt_model == "/env/nllb"
    assert cfg.num_beams == 5 and isinstance(cfg.num_beams, int)
    assert cfg.f5_speed == 0.9
    assert cfg.tw_asr_adapter.endswith("ghana_asr/aka_v1/best_adapter")
    assert cfg.tw_asr_adapter.startswith(D.DRIVE)


def test_resolve_f5_ckpt_picks_newest_nonempty(tmp_path):
    assert D.resolve_f5_ckpt(str(tmp_path / "missing")) is None
    assert D.resolve_f5_ckpt(str(tmp_path)) is None
    a, b, empty = tmp_path / "model_backup_a.pt", tmp_path / "model_backup_b.pt", tmp_path / "model_z.pt"
    a.write_bytes(b"1")
    b.write_bytes(b"1")
    empty.write_bytes(b"")
    os.utime(a, (1, 1))
    assert D.resolve_f5_ckpt(str(tmp_path)) == str(b)
    assert D.resolve_f5_ckpt(str(a)) == str(a)


def test_twi_tts_falls_back_to_mms_when_f5_files_missing(tmp_path, monkeypatch):
    import synth_pairs as S

    made = []

    class FakeVits:
        sr = 16_000

        def __init__(self, device, path):
            made.append(("mms", path))

    class FakeF5:
        sr = 24_000

        def __init__(self, device, ckpt, vocab, voices, **kw):
            made.append(("f5", ckpt, voices, kw))

    monkeypatch.setattr(S, "MmsVitsTTS", FakeVits)
    monkeypatch.setattr(S, "F5TTS", FakeF5)
    cfg = D.Config(f5_ckpt=str(tmp_path / "none"), f5_vocab=str(tmp_path / "v.txt"), f5_ref_wav=str(tmp_path / "r.wav"))
    t = D.make_tw_tts(cfg, "cpu")
    assert made == [("mms", "facebook/mms-tts-aka")] and t.provisional and "not found" in t.note

    (tmp_path / "model_1.pt").write_bytes(b"x")
    (tmp_path / "v.txt").write_text("a\n")
    (tmp_path / "r.wav").write_bytes(b"x")
    (tmp_path / "ref.txt").write_text("Me din de Ama.\n", encoding="utf-8")
    cfg = D.Config(f5_ckpt=str(tmp_path), f5_vocab=str(tmp_path / "v.txt"), f5_ref_wav=str(tmp_path / "r.wav"),
                   f5_ref_text=str(tmp_path / "ref.txt"), f5_speed=1.0)
    t = D.make_tw_tts(cfg, "cpu")
    kind, ckpt, voices, kw = made[-1]
    assert kind == "f5" and ckpt.endswith("model_1.pt")
    assert voices == {"twi": {"ref_wav": str(tmp_path / "r.wav"), "ref_text": "Me din de Ama."}}
    assert kw["twi"] is True and kw["speed"] == 1.0
    assert t.provisional and t.voice == "twi"

    with pytest.raises(SystemExit):
        D.make_tw_tts(D.Config(tw_tts="nope"), "cpu")


def test_mt_falls_back_when_the_drive_checkpoint_is_missing(monkeypatch):
    import synth_pairs as S

    class FakeTranslator:
        def __init__(self, path, device, batch_size, num_beams, max_new_tokens):
            if path.startswith("/content"):
                raise OSError("not found")
            self.path, self.max_new = path, max_new_tokens

    monkeypatch.setattr(S, "Translator", FakeTranslator)
    mt = D.MT("/content/drive/MyDrive/ghana_sts/mt/run1/final_bf16", "facebook/nllb-200-distilled-600M", "cpu", 1, 64)
    assert mt.name == "facebook/nllb-200-distilled-600M (fallback)" and mt.t.max_new == 64
    with pytest.raises(OSError):
        D.MT("/content/x", "", "cpu", 1)


def test_timing_markdown_lists_each_stage():
    interp, _, _ = make_interp()
    r = interp.run("en2tw", audio=(np.zeros(32_000, np.float32), 16_000))
    md = D.timing_md(r)
    for s in ("| ASR |", "| MT |", "| TTS |", "**Total**", "Real-time factor", "provisional"):
        assert s in md
    r = interp.run("en2tw", text="x")
    assert "| ASR | skipped |" in D.timing_md(r)


def test_ui_builds_and_handler_returns_all_outputs():
    pytest.importorskip("gradio")
    interp, _, _ = make_interp("hi")
    demo = D.build_ui(interp, D.Config())
    assert demo is not None
    fns = [f for f in demo.fns.values()] if isinstance(demo.fns, dict) else list(demo.fns)
    fns = {f.api_name: f for f in fns if f.api_name in D.DIRECTIONS}
    assert set(fns) == set(D.DIRECTIONS)
    transcript, translation, audio, md = fns["en2tw"].fn((16_000, np.zeros(16_000, np.int16)), "", None)
    assert transcript == "hi" and translation == "<aka_Latn> hi"
    assert audio[0] == 24_000 and len(audio[1]) == 12_000
    assert "| TTS |" in md


# --------------------------------------------------------------------------- turn log
def read_turns(tlog):
    return [json.loads(line) for line in tlog.turns_path.read_text(encoding="utf-8").splitlines()]


def read_wav(path):
    with wave.open(str(path)) as f:
        return f.getframerate(), f.getnchannels(), f.getnframes()


def test_turn_log_successful_audio_turn_writes_jsonl_and_both_wavs(tmp_path):
    interp, _, _ = make_interp("me din de ama")
    tlog = D.TurnLog(tmp_path, session="s1")
    audio = (np.zeros((48_000, 2), np.int16), 48_000)  # 1 s stereo at 48 kHz, as Gradio sends it
    r = D.run_logged(interp, tlog, "tw2en", audio=audio, mode="mic")
    (rec,) = read_turns(tlog)
    assert rec["session"] == "s1" and rec["turn"] == 1 and rec["ts"].endswith("Z")
    assert rec["direction"] == "tw2en" and rec["input_mode"] == "mic" and rec["text"] == ""
    assert rec["transcript"] == "me din de ama" and rec["translation"] == r.translation
    assert set(rec["timings_s"]) >= {"asr", "mt", "tts", "total", "load_asr_tw"}
    assert rec["models"] == {"asr": "tw-asr", "mt": "fake-nllb", "tts": "fake-kokoro"}
    assert rec["input_sec"] == pytest.approx(1.0) and rec["output_sec"] == pytest.approx(0.5)
    assert rec["ok"] is True and rec["error"] is None
    assert rec["in_wav"] == "turn_0001_in.wav" and rec["out_wav"] == "turn_0001_out.wav"
    assert read_wav(tmp_path / "s1" / "turn_0001_in.wav") == (48_000, 1, 48_000)
    assert read_wav(tmp_path / "s1" / "turn_0001_out.wav") == (24_000, 1, 12_000)
    info = json.loads((tmp_path / "s1" / "session.json").read_text())  # first-use loads land in session.json
    assert set(info["load_timings_s"]) == {"asr_tw", "mt", "tts_en"}
    assert info["loaded_models"]["mt"] == "fake-nllb"


def test_turn_log_text_turn_has_no_input_wav_and_numbers_turns(tmp_path):
    interp, _, _ = make_interp()
    tlog = D.TurnLog(tmp_path, session="s2")
    D.run_logged(interp, tlog, "en2tw", text=" Thank you. ")
    # typed text wins over a leftover clip: the clip was not used, so it is not saved
    D.run_logged(interp, tlog, "en2tw", audio=(np.zeros(16_000, np.float32), 16_000), text="Hi", mode="upload")
    r1, r2 = read_turns(tlog)
    assert (r1["turn"], r2["turn"]) == (1, 2)
    for rec in (r1, r2):
        assert rec["input_mode"] == "text" and rec["in_wav"] is None and rec["input_sec"] is None
        assert "typed text: ASR skipped" in rec["notes"] and "asr" not in rec["timings_s"]
        assert D.TWI_VOICE_NOTE in rec["notes"]
    assert r1["text"] == " Thank you. " and r1["transcript"] == "Thank you."
    assert r1["out_wav"] == "turn_0001_out.wav" and r2["out_wav"] == "turn_0002_out.wav"
    assert sorted(p.name for p in (tmp_path / "s2").glob("*.wav")) == ["turn_0001_out.wav", "turn_0002_out.wav"]


def test_turn_log_failed_turns_are_recorded_with_traceback(tmp_path):
    interp, st, _ = make_interp("ɛte sɛn")
    tlog = D.TurnLog(tmp_path, session="s3")

    def boom(texts, voices):
        raise RuntimeError("CUDA out of memory")
    st["tts_en"].b.synth = boom
    audio = (np.zeros(8_000, np.float32), 16_000)
    with pytest.raises(RuntimeError):
        D.run_logged(interp, tlog, "tw2en", audio=audio, mode="upload")
    with pytest.raises(ValueError):
        D.run_logged(interp, tlog, "tw2en")  # no audio, no text
    bad, empty = read_turns(tlog)
    assert bad["ok"] is False and bad["input_mode"] == "upload"
    assert bad["error"]["type"] == "RuntimeError" and bad["error"]["message"] == "CUDA out of memory"
    assert "Traceback" in bad["error"]["traceback"] and "boom" in bad["error"]["traceback"]
    # what finished before the failure is kept
    assert bad["transcript"] == "ɛte sɛn" and bad["translation"] == "<eng_Latn> ɛte sɛn"
    assert bad["in_wav"] == "turn_0001_in.wav" and bad["out_wav"] is None and bad["input_sec"] == pytest.approx(0.5)
    assert empty["error"]["type"] == "ValueError" and empty["input_mode"] == "none"
    assert not (tmp_path / "s3" / "turn_0001_out.wav").exists()


def test_ui_handler_logs_turns_and_gradio_errors(tmp_path):
    gr = pytest.importorskip("gradio")
    interp, _, _ = make_interp("hi")
    tlog = D.TurnLog(tmp_path, session="ui")
    demo = D.build_ui(interp, D.Config(), tlog)
    fns = [f for f in demo.fns.values()] if isinstance(demo.fns, dict) else list(demo.fns)
    fn = {f.api_name: f for f in fns if f.api_name in D.DIRECTIONS}["tw2en"].fn
    fn((16_000, np.zeros(16_000, np.int16)), "", "mic")
    with pytest.raises(gr.Error):
        fn(None, "", None)
    ok, err = read_turns(tlog)
    assert ok["input_mode"] == "mic" and ok["ok"] and err["error"]["type"] == "ValueError"


def test_session_json_and_app_log(tmp_path):
    cfg = D.Config(log_dir=str(tmp_path), f5_ckpt=str(tmp_path / "none"))
    tlog = D.TurnLog(cfg.log_dir)
    lg = logging.getLogger("interp-test-session")
    h = tlog.attach_logging(lg)
    try:
        tlog.write_session(**D.session_info(cfg, "serve"))
        lg.warning("[tts tw] F5 files missing")
    finally:
        lg.removeHandler(h)
        h.close()
    info = json.loads((tlog.dir / "session.json").read_text())
    assert info["session"] == tlog.session and info["command"] == "serve"
    assert info["config"]["log_dir"] == str(tmp_path) and info["config"]["mt_model"] == cfg.mt_model
    assert set(info["git"]) == {"commit", "branch", "dirty"} and "gpu" in info
    assert info["resolved"]["tw_tts"]["f5_ckpt_resolved"] is None
    assert "WARNING [tts tw] F5 files missing" in (tlog.dir / "app.log").read_text()


def test_log_dir_option_follows_env(monkeypatch):
    monkeypatch.setenv("INTERP_LOG_DIR", "/content/drive/MyDrive/ghana_sts/demo_logs")
    cfg = D.Config.from_args(D.build_parser().parse_args(["serve"]))
    assert cfg.log_dir == "/content/drive/MyDrive/ghana_sts/demo_logs"
    monkeypatch.delenv("INTERP_LOG_DIR")
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).log_dir == ""
