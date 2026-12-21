"""Unit tests for the stage-4 interpreter demo polish changes."""
import ast
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import interp_demo as D  # noqa: E402


class FakeASR:
    def __init__(self, name, text=""):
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
        return [np.full(self.sr // 4, 0.1, np.float32) for _ in texts]


def make_interp(asr_text="hello", tw_note=None):
    tw_note = D.twi_voice_note("f5") if tw_note is None else tw_note
    stages = {
        "asr_tw": FakeASR("tw-asr", asr_text),
        "asr_en": FakeASR("en-asr", asr_text),
        "mt": FakeMT(),
        "tts_tw": D.TTS(FakeTTSBackend(), "twi", "fake-twi", provisional=True, note=tw_note),
        "tts_en": D.TTS(FakeTTSBackend(), "af_heart", "fake-kokoro"),
    }
    counts = {}

    def factory(k):
        def f():
            counts[k] = counts.get(k, 0) + 1
            return stages[k]
        return f

    return D.Interpreter({k: factory(k) for k in stages}), stages, counts


# --------------------------------------------------------------------------- (a) SSD staging
def test_default_stage_dir_follows_content_root_and_overrides(tmp_path, monkeypatch):
    missing = tmp_path / "no_content"
    present = tmp_path / "content"
    present.mkdir()

    monkeypatch.setattr(D, "CONTENT_ROOT", str(missing))
    monkeypatch.delenv("INTERP_STAGE_DIR", raising=False)
    assert D.default_stage_dir() == ""
    assert D.Config().stage_dir == ""
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).stage_dir == ""

    monkeypatch.setattr(D, "CONTENT_ROOT", str(present))
    assert D.default_stage_dir() == "/content/interp_cache"
    assert D.Config().stage_dir == "/content/interp_cache"
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).stage_dir == "/content/interp_cache"

    # Explicit empty env var or CLI flag disables staging even when /content exists.
    monkeypatch.setenv("INTERP_STAGE_DIR", "")
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).stage_dir == ""
    monkeypatch.setenv("INTERP_STAGE_DIR", "/custom/env_cache")
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).stage_dir == "/custom/env_cache"
    args = D.build_parser().parse_args(["serve", "--stage-dir", "/custom/flag_cache"])
    assert D.Config.from_args(args).stage_dir == "/custom/flag_cache"


def test_stage_path_idempotent_copy_and_size_change_recopy(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    cache = tmp_path / "cache"
    nllb = drive / "MyDrive" / "ghana_sts" / "mt" / "run1" / "final_bf16"
    nllb.mkdir(parents=True)
    (nllb / "config.json").write_text('{"model_type": "m2m_100"}', encoding="utf-8")
    (nllb / "model.safetensors").write_bytes(b"weights-v1")
    (nllb / "ignore.tmp").write_bytes(b"partial")

    monkeypatch.setattr(D, "DRIVE_ROOT", str(drive))

    copies = []
    real_copyfile = shutil.copyfile

    def tracked_copyfile(src, dst, *a, **kw):
        copies.append((Path(src).name, Path(dst).name))
        return real_copyfile(src, dst, *a, **kw)

    monkeypatch.setattr(shutil, "copyfile", tracked_copyfile)

    staged = Path(D.stage_path(nllb, cache))
    assert staged == cache / "MyDrive" / "ghana_sts" / "mt" / "run1" / "final_bf16"
    assert (staged / "model.safetensors").read_bytes() == b"weights-v1"
    assert (staged / "config.json").exists()
    assert not (staged / "ignore.tmp").exists()
    assert len(copies) == 2

    # Second call skips all files with matching byte size.
    copies.clear()
    staged2 = Path(D.stage_path(nllb, cache))
    assert staged2 == staged
    assert copies == []

    # Changing a file's byte size triggers a re-copy of only that file.
    (nllb / "model.safetensors").write_bytes(b"weights-v2-longer")
    staged3 = Path(D.stage_path(nllb, cache))
    assert staged3 == staged
    assert [src_name for src_name, _ in copies] == ["model.safetensors"]
    assert (staged / "model.safetensors").read_bytes() == b"weights-v2-longer"


def test_stage_path_local_passthrough_and_hub_id(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    drive.mkdir()
    cache = tmp_path / "cache"
    local_dir = tmp_path / "local_nllb"
    local_dir.mkdir()
    (local_dir / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(D, "DRIVE_ROOT", str(drive))

    # Local path outside Drive passes through unchanged without copying.
    assert D.stage_path(local_dir, cache) == str(local_dir)
    assert not cache.exists()

    # Non-existent path / HF hub id passes through unchanged.
    assert D.stage_path("facebook/nllb-200-distilled-600M", cache) == "facebook/nllb-200-distilled-600M"

    # Drive path with empty stage_dir passes through unchanged.
    drive_file = drive / "MyDrive" / "model.pt"
    drive_file.parent.mkdir(parents=True)
    drive_file.write_bytes(b"abc")
    assert D.stage_path(drive_file, "") == str(drive_file)

    # Path already inside stage_dir passes through unchanged.
    staged = D.stage_path(drive_file, cache)
    assert D.stage_path(staged, cache) == staged


def test_stage_wired_into_mt_and_f5_only_stages_selected_ckpt(tmp_path, monkeypatch):
    import synth_pairs as S

    drive = tmp_path / "drive"
    cache = tmp_path / "cache"
    monkeypatch.setattr(D, "DRIVE_ROOT", str(drive))

    # NLLB dir on Drive
    nllb = drive / "MyDrive" / "mt" / "final_bf16"
    nllb.mkdir(parents=True)
    (nllb / "model.safetensors").write_bytes(b"nllb")

    mt_seen = []

    class FakeTranslator:
        def __init__(self, path, device, batch_size, num_beams, max_new_tokens):
            mt_seen.append((path, batch_size, num_beams, max_new_tokens))

    monkeypatch.setattr(S, "Translator", FakeTranslator)
    mt = D.MT(str(nllb), "", "cpu", num_beams=4, max_new_tokens=200, batch_size=8, stage_dir=str(cache))
    assert mt.name == str(nllb)
    assert mt_seen == [(str(cache / "MyDrive" / "mt" / "final_bf16"), 8, 4, 200)]

    # F5 dir on Drive with two backup slots -> only newest .pt is staged, plus vocab/ref_wav/ref_txt
    f5_dir = drive / "MyDrive" / "f5" / "twi_v2"
    f5_dir.mkdir(parents=True)
    old_ckpt = f5_dir / "model_backup_a.pt"
    new_ckpt = f5_dir / "model_backup_b.pt"
    old_ckpt.write_bytes(b"old-big")
    new_ckpt.write_bytes(b"new-big")
    import os
    os.utime(old_ckpt, (100, 100))
    os.utime(new_ckpt, (200, 200))

    f5_assets = drive / "MyDrive" / "f5" / "twi"
    f5_assets.mkdir(parents=True)
    vocab = f5_assets / "vocab.txt"
    ref_wav = f5_assets / "ref.wav"
    ref_txt = f5_assets / "ref.txt"
    vocab.write_text("a\nb\n", encoding="utf-8")
    ref_wav.write_bytes(b"RIFF....")
    ref_txt.write_text("Me din de Ama.\n", encoding="utf-8")

    f5_seen = []

    class FakeF5:
        sr = 24_000

        def __init__(self, device, ckpt, vocab, voices, **kw):
            f5_seen.append((ckpt, vocab, voices))

    monkeypatch.setattr(S, "F5TTS", FakeF5)
    cfg = D.Config(tw_tts="f5", f5_ckpt=str(f5_dir), f5_vocab=str(vocab), f5_ref_wav=str(ref_wav),
                   f5_ref_text=str(ref_txt), stage_dir=str(cache))
    tts = D.make_tw_tts(cfg, "cpu")
    assert tts.name == "F5 Twi model_backup_b.pt"
    ckpt_arg, vocab_arg, voices_arg = f5_seen[0]
    assert ckpt_arg == str(cache / "MyDrive" / "f5" / "twi_v2" / "model_backup_b.pt")
    assert not (cache / "MyDrive" / "f5" / "twi_v2" / "model_backup_a.pt").exists()
    assert vocab_arg == str(cache / "MyDrive" / "f5" / "twi" / "vocab.txt")
    assert voices_arg == {"twi": {"ref_wav": str(cache / "MyDrive" / "f5" / "twi" / "ref.wav"),
                                  "ref_text": "Me din de Ama."}}
    assert (cache / "MyDrive" / "f5" / "twi" / "ref.txt").is_file()


# --------------------------------------------------------------------------- (b) --preload warmup
def test_preload_warmup_runs_all_stages_without_logging_turns(tmp_path, caplog):
    # Even when ASR returns empty string on synthetic audio, warmup must still exercise MT and TTS!
    interp, st, counts = make_interp(asr_text="")
    tlog = D.TurnLog(tmp_path, session="warm")
    lg = logging.getLogger("interp")
    h = tlog.attach_logging(lg)
    try:
        with caplog.at_level(logging.INFO, logger="interp"):
            loads, warm = D.run_preload(interp, tlog)
    finally:
        lg.removeHandler(h)
        h.close()

    assert set(loads) == {"load_asr_tw", "load_mt", "load_tts_en", "load_asr_en", "load_tts_tw"}
    assert set(warm) == {"tw2en", "en2tw"}
    for d in ("tw2en", "en2tw"):
        assert set(warm[d]) == {"asr", "mt", "tts", "total"}
        assert all(v >= 0 for v in warm[d].values())

    assert len(st["asr_tw"].calls) == 1
    assert len(st["asr_en"].calls) == 1
    assert st["mt"].calls == [(D.WARMUP_TEXT["tw"], "tw", "en"), (D.WARMUP_TEXT["en"], "en", "tw")]
    assert st["tts_en"].b.calls == [([D.WARMUP_TEXT["en"]], ["af_heart"])]
    assert st["tts_tw"].b.calls == [([D.WARMUP_TEXT["tw"]], ["twi"])]

    # Warmup MUST NOT write turns.jsonl or any WAV files.
    assert tlog.n == 0
    assert not tlog.turns_path.exists()
    assert list(tlog.dir.glob("*.wav")) == []

    # Warmup timings are logged cleanly and recorded in session.json.
    info = json.loads((tlog.dir / "session.json").read_text(encoding="utf-8"))
    assert set(info["warmup_timings_s"]) == {"tw2en", "en2tw"}
    app_log = (tlog.dir / "app.log").read_text(encoding="utf-8")
    assert "[warmup] tw2en:" in app_log and "[warmup] en2tw:" in app_log


# --------------------------------------------------------------------------- (c) MT batch_size=8
def test_mt_batch_size_default_8_and_configurable(monkeypatch):
    import synth_pairs as S

    monkeypatch.delenv("INTERP_MT_BATCH_SIZE", raising=False)
    cfg = D.Config.from_args(D.build_parser().parse_args(["serve"]))
    assert cfg.mt_batch_size == 8

    monkeypatch.setenv("INTERP_MT_BATCH_SIZE", "4")
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).mt_batch_size == 4

    args = D.build_parser().parse_args(["serve", "--mt-batch-size", "16"])
    assert D.Config.from_args(args).mt_batch_size == 16

    seen = []

    class FakeTranslator:
        def __init__(self, path, device, batch_size, num_beams, max_new_tokens):
            seen.append(batch_size)

    monkeypatch.setattr(S, "Translator", FakeTranslator)
    D.MT("fake-mt", "", "cpu", num_beams=4)
    D.MT("fake-mt", "", "cpu", num_beams=4, batch_size=12)
    assert seen == [8, 12]


# --------------------------------------------------------------------------- (d) MMS vs F5 notes
def test_twi_voice_notes_are_backend_specific_in_tts_ui_and_turn_log(tmp_path, monkeypatch):
    import synth_pairs as S

    class FakeVits:
        sr = 16_000

        def __init__(self, device, path):
            pass

        def synth(self, texts, voices):
            return [np.zeros(8000, np.float32) for _ in texts]

    class FakeF5:
        sr = 24_000

        def __init__(self, device, ckpt, vocab, voices, **kw):
            pass

        def synth(self, texts, voices):
            return [np.zeros(8000, np.float32) for _ in texts]

    monkeypatch.setattr(S, "MmsVitsTTS", FakeVits)
    monkeypatch.setattr(S, "F5TTS", FakeF5)

    # 1. Explicit MMS backend
    mms_tts = D.make_tw_tts(D.Config(tw_tts="mms"), "cpu")
    assert "flat/wrong-toned" not in mms_tts.note
    assert "MMS" in mms_tts.note and "lower tone fidelity" in mms_tts.note and "provisional" in mms_tts.note

    # 2. F5 backend with files present
    (tmp_path / "model_1.pt").write_bytes(b"x")
    (tmp_path / "v.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "r.wav").write_bytes(b"x")
    f5_cfg = D.Config(tw_tts="f5", f5_ckpt=str(tmp_path), f5_vocab=str(tmp_path / "v.txt"),
                      f5_ref_wav=str(tmp_path / "r.wav"), f5_ref_text="Akwaaba")
    f5_tts = D.make_tw_tts(f5_cfg, "cpu")
    assert "flat/wrong-toned" not in f5_tts.note
    assert "F5 v2" in f5_tts.note and "preferred over MMS" in f5_tts.note and "provisional" in f5_tts.note

    # 3. F5 requested but files missing -> fallback note uses MMS note (not F5-preferred note)
    fb_cfg = D.Config(tw_tts="f5", f5_ckpt=str(tmp_path / "missing"),
                      f5_vocab=str(tmp_path / "missing.txt"), f5_ref_wav=str(tmp_path / "missing.wav"))
    fb_tts = D.make_tw_tts(fb_cfg, "cpu")
    assert "not found" in fb_tts.note and "MMS" in fb_tts.note
    assert "preferred over MMS" not in fb_tts.note and "flat/wrong-toned" not in fb_tts.note

    # 4. turns.jsonl records backend-specific note
    interp_mms, _, _ = make_interp("hi", tw_note=mms_tts.note)
    tlog = D.TurnLog(tmp_path / "logs", session="mms_notes")
    D.run_logged(interp_mms, tlog, "en2tw", text="Good morning")
    rec = json.loads(tlog.turns_path.read_text(encoding="utf-8").splitlines()[0])
    assert mms_tts.note in rec["notes"]
    assert all("flat/wrong-toned" not in n for n in rec["notes"])

    # 5. Gradio UI banner reflects MMS vs F5 backend cleanly
    pytest.importorskip("gradio")
    for backend, expected_sub in (("mms", "lower tone fidelity"), ("f5", "preferred over MMS")):
        demo = D.build_ui(make_interp()[0], D.Config(tw_tts=backend))
        md_vals = [c["props"]["value"] for c in demo.get_config_file()["components"]
                   if c["type"] == "markdown" and isinstance(c["props"].get("value"), str)]
        banner = "\n".join(md_vals)
        assert expected_sub in banner
        assert "flat/wrong-toned" not in banner


# --------------------------------------------------------------------------- (e) Whisper-large-v3-turbo
def test_en_asr_default_turbo_and_cli_env_overrides(monkeypatch):
    monkeypatch.delenv("INTERP_EN_ASR_MODEL", raising=False)
    monkeypatch.delenv("INTERP_EN_ASR", raising=False)

    assert D.Config().en_asr_model == "openai/whisper-large-v3-turbo"
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).en_asr_model == "openai/whisper-large-v3-turbo"

    # INTERP_EN_ASR alias works
    monkeypatch.setenv("INTERP_EN_ASR", "openai/whisper-small")
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).en_asr_model == "openai/whisper-small"

    # INTERP_EN_ASR_MODEL takes precedence over INTERP_EN_ASR
    monkeypatch.setenv("INTERP_EN_ASR_MODEL", "openai/whisper-medium")
    assert D.Config.from_args(D.build_parser().parse_args(["serve"])).en_asr_model == "openai/whisper-medium"

    # Both --en-asr and --en-asr-model override env
    args_short = D.build_parser().parse_args(["serve", "--en-asr", "facebook/wav2vec2-base-960h"])
    assert D.Config.from_args(args_short).en_asr_model == "facebook/wav2vec2-base-960h"
    args_long = D.build_parser().parse_args(["run", "--direction", "en2tw", "--text", "hi",
                                             "--en-asr-model", "openai/whisper-tiny"])
    assert D.Config.from_args(args_long).en_asr_model == "openai/whisper-tiny"


def test_whisper_asr_dtype_bf16_fp16_on_cuda_and_fp32_on_cpu(monkeypatch):
    import torch
    import transformers

    calls = []

    def fake_pipeline(task, model, device, **kw):
        calls.append((task, model, device, kw.get("dtype", kw.get("torch_dtype"))))
        return lambda x, **g: [{"text": "hello"} for _ in x]

    _ = transformers.pipeline  # force lazy module init before patching sys.modules["transformers"]
    monkeypatch.setattr(sys.modules["transformers"], "pipeline", fake_pipeline)

    # CPU -> float32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    asr_cpu = D.EnglishASR("openai/whisper-large-v3-turbo", "cpu")
    assert asr_cpu.whisper is True and calls[-1] == (
        "automatic-speech-recognition", "openai/whisper-large-v3-turbo", "cpu", torch.float32
    )

    # CUDA with bf16 -> bfloat16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    D.EnglishASR("openai/whisper-large-v3-turbo", "cuda")
    assert calls[-1] == ("automatic-speech-recognition", "openai/whisper-large-v3-turbo", "cuda", torch.bfloat16)

    # CUDA without bf16 -> float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    D.EnglishASR("openai/whisper-large-v3-turbo", "cuda")
    assert calls[-1] == ("automatic-speech-recognition", "openai/whisper-large-v3-turbo", "cuda", torch.float16)


# --------------------------------------------------------------------------- (f) Gradio input_mode
def test_gradio_input_mode_listeners_handle_mic_upload_and_clear():
    pytest.importorskip("gradio")
    interp, _, _ = make_interp("hi")
    demo = D.build_ui(interp, D.Config())
    cfg = demo.get_config_file()
    deps = cfg["dependencies"]
    fns = demo.fns if isinstance(demo.fns, dict) else {i: f for i, f in enumerate(demo.fns)}

    events_by_target = {}
    for d in deps:
        for comp_id, ev in d["targets"]:
            if ev in ("start_recording", "stop_recording", "upload", "clear"):
                events_by_target.setdefault(comp_id, {})[ev] = (d, fns[d["id"]].fn)

    # Two tabs -> two Audio components, each wired for all four events with queue=False.
    assert len(events_by_target) == 2
    for ev_map in events_by_target.values():
        assert set(ev_map) == {"start_recording", "stop_recording", "upload", "clear"}
        assert ev_map["start_recording"][1]() == "mic"
        assert ev_map["stop_recording"][1]() == "mic"
        assert ev_map["upload"][1]() == "upload"
        assert ev_map["clear"][1]() is None
        for dep, _ in ev_map.values():
            assert dep["queue"] is False
            assert dep["show_progress"] == "hidden"


# --------------------------------------------------------------------------- (g) Notebook validation
def test_colab_notebook_json_syntax_and_polish_defaults():
    nb_path = ROOT / "interp_demo_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and isinstance(nb["cells"], list) and len(nb["cells"]) >= 8

    code_sources = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        code_sources.append(src)
        py_lines = [line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(py_lines), filename=f"interp_demo_colab.ipynb#cell-{idx}")

    all_code = "\n".join(code_sources)
    assert '"INTERP_EN_ASR_MODEL": "openai/whisper-large-v3-turbo"' in all_code
    assert '"INTERP_STAGE_DIR": "/content/interp_cache"' in all_code
    assert '"INTERP_MT_BATCH_SIZE": "8"' in all_code
    assert "tests/test_interp_demo_polish.py" in all_code
