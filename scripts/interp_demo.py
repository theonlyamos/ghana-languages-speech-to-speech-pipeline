"""English <-> Twi interpreter demo (Colab plan stage 4): ASR -> MT -> TTS, both directions,
with per-stage timing and the intermediate text shown in a Gradio app.

  tw2en  Twi speech -> MMS-1B-all + stage-1 aka adapter -> NLLB aka_Latn->eng_Latn -> Kokoro
  en2tw  English speech -> English ASR (Whisper-large-v3-turbo / wav2vec2) -> NLLB eng_Latn->aka_Latn
         -> Twi voice: F5 Twi (provisional) or MMS-TTS aka (fallback)

Model loading reuses scripts/train_asr_mms.py (MMS adapter) and scripts/synth_pairs.py
(Translator, CTCModel, WhisperASR, KokoroTTS, F5TTS, MmsVitsTTS). Every path is a CLI flag
with an INTERP_* environment variable as its default (flag > env > built-in default); the
built-in defaults point at Drive as mounted on Colab (/content/drive/MyDrive/...).

Commands
  serve   launch the Gradio app (--share for a public link on Colab)
  run     one clip (or --text) through one direction; prints the result + timings as JSON
          and writes the output wav (used for the CPU smoke test)

Turn log (--log-dir / INTERP_LOG_DIR; off when empty). Each process start is one session:
  <log-dir>/<session>/session.json        config, git commit, GPU, resolved model paths, load timings
  <log-dir>/<session>/app.log             Python logging (INFO): model loads, fallbacks, one line per turn
  <log-dir>/<session>/turns.jsonl         one JSON line per turn, failed turns included (flushed + fsynced)
  <log-dir>/<session>/turn_0001_in.wav    input audio as received (mono 16-bit, original rate)
  <log-dir>/<session>/turn_0001_out.wav   synthesised output

Examples
  python scripts/interp_demo.py serve --share --preload
  python scripts/interp_demo.py run --direction tw2en --audio clip.wav --out out.wav
  python scripts/interp_demo.py run --direction en2tw --text "Good morning" --out out.wav
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

log = logging.getLogger("interp")
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"

ASR_SR = 16_000
CONTENT_ROOT = "/content"
DRIVE_ROOT = "/content/drive"
DEFAULT_STAGE_DIR = "/content/interp_cache"
DRIVE = os.environ.get("INTERP_DRIVE", "/content/drive/MyDrive")
LANG_CODES = {"tw": "aka_Latn", "en": "eng_Latn"}
LANG_NAMES = {"tw": "Twi", "en": "English"}
DIRECTIONS = {"tw2en": ("tw", "en"), "en2tw": ("en", "tw")}
WARMUP_TEXT = {"tw": "Akwaaba paa", "en": "Good morning"}
TWI_VOICE_NOTES = {
    "f5": ("Twi voice is provisional (F5 v2): preferred over MMS by ear while the stage 3 "
           "tone retrain is pending."),
    "mms": ("Twi voice is provisional (MMS-TTS): fast provisional MMS Twi voice, lower tone "
            "fidelity than F5 while the stage 3 tone retrain is pending."),
}
TWI_VOICE_NOTE = TWI_VOICE_NOTES["f5"]

# name -> (default, help). Each is a --flag (dashes) and an INTERP_<NAME> env var.
OPTIONS = {
    "device": ("auto", "auto | cpu | cuda"),
    "tw_asr_model": ("facebook/mms-1b-all", "MMS base model (hub id or dir)"),
    "tw_asr_adapter": (f"{DRIVE}/ghana_asr/aka_v1/best_adapter",
                       "stage-1 adapter dir (adapter.aka_ft.safetensors + vocab.json); '' = stock aka adapter"),
    "en_asr_model": ("openai/whisper-large-v3-turbo",
                     "English ASR: a Whisper or wav2vec2-CTC model (alias --en-asr / INTERP_EN_ASR)"),
    "mt_model": (f"{DRIVE}/ghana_sts/mt/run1/final_bf16", "NLLB checkpoint (fine-tuned 1.3B)"),
    "mt_fallback": ("facebook/nllb-200-distilled-600M", "used when --mt-model is not a local dir/hub id that loads"),
    "mt_batch_size": ("8", "MT batch size for multi-chunk utterances"),
    "num_beams": ("4", "MT beams"),
    "mt_max_new_tokens": ("200", "MT output length cap in tokens (the pipeline uses max_length 200)"),
    "en_tts_voice": ("af_heart", "Kokoro voice"),
    "kokoro_repo": ("hexgrad/Kokoro-82M", "Kokoro repo"),
    "tw_tts": ("f5", "Twi TTS backend: f5 | mms (f5 falls back to mms if its files are missing)"),
    "f5_ckpt": (f"{DRIVE}/ghana_f5/models/tts_f5/twi_v2", "F5 Twi checkpoint .pt, or a dir (newest model_*.pt)"),
    "f5_vocab": (f"{DRIVE}/ghana_f5/models/tts_f5/twi/vocab.txt", "F5 Twi vocab.txt"),
    "f5_ref_wav": (f"{DRIVE}/ghana_f5/models/tts_f5/twi/ref.wav", "F5 reference clip"),
    "f5_ref_text": (f"{DRIVE}/ghana_f5/models/tts_f5/twi/ref.txt", "transcript of the reference clip (file or text)"),
    "f5_nfe": ("32", "F5 flow steps"),
    "f5_speed": ("1.0", "F5 speed (1.0 chosen 18 Dec 2026)"),
    "mms_tts_model": ("facebook/mms-tts-aka", "MMS-TTS model for the Twi fallback"),
    "stage_dir": ("auto", "local SSD cache for Drive checkpoints (auto = /content/interp_cache when /content exists, "
                          "'' = off)"),
    "log_dir": ("", "persist every turn under <log-dir>/<session>/ (turns.jsonl, wavs, session.json, app.log); "
                    "'' = off"),
}
FLAG_ALIASES = {"en_asr_model": ("--en-asr",)}
ENV_ALIASES = {"en_asr_model": ("INTERP_EN_ASR",)}


def env_name(name: str) -> str:
    return "INTERP_" + name.upper()


def twi_voice_note(backend: str) -> str:
    return TWI_VOICE_NOTES.get(backend, TWI_VOICE_NOTE)


def default_stage_dir(content_root: str | Path | None = None) -> str:
    root = Path(CONTENT_ROOT if content_root is None else content_root)
    return DEFAULT_STAGE_DIR if root.is_dir() else ""


def _stage_file(src: Path, dst: Path) -> tuple[bool, int]:
    """Copy one file atomically if dst is absent or its byte size differs. Returns (copied, size)."""
    size = src.stat().st_size
    if dst.is_file() and dst.stat().st_size == size:
        return False, size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True, size


def stage_path(src: str | Path, stage_dir: str | Path, *, drive_root: str | Path | None = None) -> str:
    """Copy a Drive checkpoint file or directory to local SSD `stage_dir`, preserving its path
    relative to `drive_root` and skipping files already staged with matching byte size.
    Returns `str(src)` unchanged if staging is off, `src` does not exist on disk (e.g. HF hub id),
    `src` is already inside `stage_dir`, or `src` is not under `drive_root` (local passthrough)."""
    if str(stage_dir) == "auto":
        stage_dir = default_stage_dir()
    if not src or not stage_dir:
        return str(src)
    src_p = Path(src)
    if not src_p.exists():
        return str(src)
    root = Path(os.path.abspath(str(DRIVE_ROOT if drive_root is None else drive_root)))
    abs_src = Path(os.path.abspath(str(src_p)))
    abs_stage = Path(os.path.abspath(str(stage_dir)))
    try:
        abs_src.relative_to(abs_stage)
        return str(src)
    except ValueError:
        pass
    try:
        rel = abs_src.relative_to(root)
    except ValueError:
        return str(src)
    if rel == Path("."):
        return str(src)
    dst_p = abs_stage / rel
    t0 = time.perf_counter()
    copied_files = skipped_files = copied_bytes = 0
    try:
        if src_p.is_file():
            did, sz = _stage_file(src_p, dst_p)
            copied_files += int(did)
            skipped_files += int(not did)
            copied_bytes += sz if did else 0
        elif src_p.is_dir():
            dst_p.mkdir(parents=True, exist_ok=True)
            for f in sorted(src_p.rglob("*")):
                if not f.is_file() or f.name.endswith(".tmp"):
                    continue
                did, sz = _stage_file(f, dst_p / f.relative_to(src_p))
                copied_files += int(did)
                skipped_files += int(not did)
                copied_bytes += sz if did else 0
        else:
            return str(src)
    except OSError as e:
        log.warning(f"[stage] failed to stage {src_p} -> {dst_p} ({e}); loading from source")
        return str(src)
    dt = time.perf_counter() - t0
    if copied_files:
        log.info(f"[stage] {src_p} -> {dst_p} (copied {copied_files} file(s), "
                 f"{copied_bytes / 1e6:.1f} MB in {dt:.1f}s; skipped {skipped_files} cached)")
    else:
        log.info(f"[stage] {src_p} -> {dst_p} (cached, {skipped_files} file(s) up to date)")
    return str(dst_p)


@dataclass
class Config:
    device: str = "auto"
    tw_asr_model: str = OPTIONS["tw_asr_model"][0]
    tw_asr_adapter: str = OPTIONS["tw_asr_adapter"][0]
    en_asr_model: str = OPTIONS["en_asr_model"][0]
    mt_model: str = OPTIONS["mt_model"][0]
    mt_fallback: str = OPTIONS["mt_fallback"][0]
    mt_batch_size: int = 8
    num_beams: int = 4
    mt_max_new_tokens: int = 200
    en_tts_voice: str = "af_heart"
    kokoro_repo: str = "hexgrad/Kokoro-82M"
    tw_tts: str = "f5"
    f5_ckpt: str = OPTIONS["f5_ckpt"][0]
    f5_vocab: str = OPTIONS["f5_vocab"][0]
    f5_ref_wav: str = OPTIONS["f5_ref_wav"][0]
    f5_ref_text: str = OPTIONS["f5_ref_text"][0]
    f5_nfe: int = 32
    f5_speed: float = 1.0
    mms_tts_model: str = "facebook/mms-tts-aka"
    stage_dir: str = "auto"
    log_dir: str = ""

    def __post_init__(self):
        if self.stage_dir == "auto":
            self.stage_dir = default_stage_dir()

    @classmethod
    def from_args(cls, args) -> "Config":
        kw = {}
        for name in OPTIONS:
            v = getattr(args, name, None)
            if v is None:
                for env_k in (env_name(name), *ENV_ALIASES.get(name, ())):
                    if env_k in os.environ:
                        v = os.environ[env_k]
                        break
                else:
                    v = OPTIONS[name][0]
            kw[name] = type(getattr(cls, name))(v)
        return cls(**kw)


# =========================================================================== audio
def to_mono_float(wav, sr: int) -> tuple[np.ndarray, int]:
    """Gradio gives int16 (n,) or (n, channels); files give float. -> float32 mono in [-1, 1]."""
    w = np.asarray(wav)
    if np.issubdtype(w.dtype, np.integer):  # scale before any channel mean turns it into float
        w = w.astype(np.float32) / float(np.iinfo(w.dtype).max)
    if w.ndim == 2:
        w = w.mean(axis=1) if w.shape[1] <= 8 else w.mean(axis=0)
    return w.astype(np.float32), int(sr)


def to_asr_input(wav, sr: int) -> np.ndarray:
    from phase0_checks import resample
    w, sr = to_mono_float(wav, sr)
    return resample(w, sr, ASR_SR).astype(np.float32) if sr != ASR_SR else w


def read_audio(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32", always_2d=False)
    return w, sr


# =========================================================================== stage backends
class TwiASR:
    """mms-1b-all + the stage-1 aka adapter, loaded with train_asr_mms.load_model (the code the
    adapter was trained and scored with: extended vocab, greedy CTC)."""

    def __init__(self, model_id: str, adapter: str, device: str, stage_dir: str = ""):
        import train_asr_mms as T
        self.T = T
        adapter = adapter or ""
        if adapter and not (Path(adapter) / "adapter.aka_ft.safetensors").exists():
            log.warning(f"[asr tw] adapter {adapter} not found; using the stock MMS aka adapter (WER ~57 vs 37)")
            adapter = ""
        load_model_id = stage_path(model_id, stage_dir)
        load_adapter = stage_path(adapter, stage_dir) if adapter else ""
        if load_adapter:
            v = json.loads((Path(load_adapter) / "vocab.json").read_text(encoding="utf-8"))[T.LANG]
            self.vocab = sorted(v, key=v.get)
        else:
            self.vocab = T.base_vocab(load_model_id)
        self.device = device
        self.model = T.load_model(load_model_id, self.vocab, load_adapter or None, device).eval()
        self.name = f"{model_id}#aka" + (f"+{Path(adapter).name}" if adapter else "")

    def transcribe(self, wav16: np.ndarray) -> str:
        import torch
        x, mask = self.T.featurize([wav16])
        with torch.inference_mode(), self.T.autocast(self.device):
            logits = self.model(x.to(self.device), attention_mask=mask.to(self.device)).logits
        return self.T.ctc_decode(logits[0].argmax(-1).cpu().tolist(), self.vocab)


class EnglishASR:
    """Whisper (via synth_pairs.WhisperASR) when the id says whisper, else a wav2vec2 CTC model."""

    def __init__(self, model_id: str, device: str):
        import synth_pairs as S
        self.name = model_id
        self.whisper = "whisper" in model_id.lower()
        self.m = S.WhisperASR(model_id, device, "en", batch_size=1) if self.whisper else S.CTCModel(model_id, device)

    def transcribe(self, wav16: np.ndarray) -> str:
        if self.whisper:
            return self.m.transcribe([wav16])[0]
        text = self.m.transcribe_lp(self.m.logprobs(wav16))
        return text.lower().capitalize() if text.isupper() else text  # LibriSpeech CTC is ALL CAPS


class MT:
    def __init__(self, path: str, fallback: str, device: str, num_beams: int, max_new_tokens: int = 200,
                 batch_size: int = 8, stage_dir: str = ""):
        import synth_pairs as S
        kw = {"batch_size": batch_size, "num_beams": num_beams, "max_new_tokens": max_new_tokens}
        load_path = stage_path(path, stage_dir)
        try:
            self.t = S.Translator(load_path, device, **kw)
            self.name = path
        except (OSError, ValueError) as e:
            if not fallback or fallback == path:
                raise
            log.warning(f"[mt] {path} did not load ({type(e).__name__}); using fallback {fallback}")
            self.t = S.Translator(fallback, device, **kw)
            self.name = fallback + " (fallback)"

    def translate(self, text: str, src: str, tgt: str) -> str:
        return self.t.translate([text], LANG_CODES[src], LANG_CODES[tgt])[0]


class TTS:
    """Wraps a synth_pairs TTS backend: synth(text) -> (wav float32, sr)."""

    def __init__(self, backend, voice: str, name: str, provisional: bool = False, note: str = ""):
        self.b, self.voice, self.name, self.provisional, self.note = backend, voice, name, provisional, note

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        return self.b.synth([text], [self.voice])[0], int(self.b.sr)


def resolve_f5_ckpt(path: str) -> str | None:
    """A .pt file, or the newest model_*.pt in a directory (Drive backups use model_backup_{a,b}.pt)."""
    p = Path(path) if path else None
    if not p or not p.exists():
        return None
    if p.is_file():
        return str(p)
    cands = sorted((c for c in p.glob("model_*.pt") if c.stat().st_size > 0), key=lambda c: c.stat().st_mtime)
    return str(cands[-1]) if cands else None


def f5_missing(cfg: Config) -> list[str]:
    miss = []
    if not resolve_f5_ckpt(cfg.f5_ckpt):
        miss.append(f"ckpt {cfg.f5_ckpt}")
    for k in ("f5_vocab", "f5_ref_wav"):
        if not Path(getattr(cfg, k)).is_file():
            miss.append(f"{k} {getattr(cfg, k)}")
    if not cfg.f5_ref_text:
        miss.append("f5_ref_text")
    return miss


def make_tw_tts(cfg: Config, device: str) -> TTS:
    import synth_pairs as S
    if cfg.tw_tts == "f5":
        miss = f5_missing(cfg)
        if not miss:
            ckpt = stage_path(resolve_f5_ckpt(cfg.f5_ckpt), cfg.stage_dir)
            vocab = stage_path(cfg.f5_vocab, cfg.stage_dir)
            ref_wav = stage_path(cfg.f5_ref_wav, cfg.stage_dir)
            rt = cfg.f5_ref_text
            if Path(rt).is_file():
                rt = Path(stage_path(rt, cfg.stage_dir)).read_text(encoding="utf-8").strip()
            voices = {"twi": {"ref_wav": ref_wav, "ref_text": rt}}
            b = S.F5TTS(device, ckpt, vocab, voices, batch_size=8, nfe=cfg.f5_nfe, speed=cfg.f5_speed, twi=True)
            return TTS(b, "twi", f"F5 Twi {Path(ckpt).name}", provisional=True, note=twi_voice_note("f5"))
        log.warning(f"[tts tw] F5 files missing ({'; '.join(miss)}); falling back to {cfg.mms_tts_model}")
        note = f"F5 Twi voice not found ({'; '.join(miss)}); using MMS-TTS fallback. " + twi_voice_note("mms")
    elif cfg.tw_tts == "mms":
        note = twi_voice_note("mms")
    else:
        raise SystemExit(f"unknown --tw-tts {cfg.tw_tts} (f5 | mms)")
    return TTS(S.MmsVitsTTS(device, cfg.mms_tts_model), "default", cfg.mms_tts_model, provisional=True, note=note)


def make_en_tts(cfg: Config, device: str) -> TTS:
    import synth_pairs as S
    return TTS(S.KokoroTTS(device, cfg.kokoro_repo), cfg.en_tts_voice, f"Kokoro {cfg.en_tts_voice}")


# =========================================================================== pipeline
def _sync_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


@dataclass
class Result:
    direction: str
    transcript: str = ""
    translation: str = ""
    audio: np.ndarray | None = None
    sr: int = 0
    timings: dict = field(default_factory=dict)  # seconds: asr, mt, tts, total (+ load_* when a model loaded)
    input_sec: float = 0.0
    models: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def output_sec(self) -> float:
        return len(self.audio) / self.sr if self.audio is not None and self.sr else 0.0

    def summary(self) -> dict:
        return {"direction": self.direction, "transcript": self.transcript, "translation": self.translation,
                "input_sec": round(self.input_sec, 2), "output_sec": round(self.output_sec, 2),
                "timings_s": {k: round(v, 3) for k, v in self.timings.items()}, "models": self.models,
                "notes": self.notes}


class Interpreter:
    """Loads each stage model on first use (or all at once with preload) and keeps it.
    `factories` maps stage keys to zero-arg constructors, so tests can inject fakes:
    asr_tw, asr_en, mt, tts_tw, tts_en."""

    def __init__(self, factories: dict):
        self.factories, self.models, self.lock = factories, {}, threading.Lock()

    @classmethod
    def from_config(cls, cfg: Config) -> "Interpreter":
        from synth_pairs import torch_setup
        _, dev, _ = torch_setup(cfg.device)
        return cls({
            "asr_tw": lambda: TwiASR(cfg.tw_asr_model, cfg.tw_asr_adapter, dev, cfg.stage_dir),
            "asr_en": lambda: EnglishASR(cfg.en_asr_model, dev),
            "mt": lambda: MT(cfg.mt_model, cfg.mt_fallback, dev, cfg.num_beams, cfg.mt_max_new_tokens,
                             cfg.mt_batch_size, cfg.stage_dir),
            "tts_tw": lambda: make_tw_tts(cfg, dev),
            "tts_en": lambda: make_en_tts(cfg, dev),
        })

    def get(self, key: str, timings: dict | None = None):
        if key not in self.models:
            t0 = time.perf_counter()
            log.info(f"[load] {key}")
            self.models[key] = self.factories[key]()
            if timings is not None:
                timings[f"load_{key}"] = time.perf_counter() - t0
        return self.models[key]

    def preload(self, directions=("tw2en", "en2tw")) -> dict:
        t = {}
        for d in directions:
            src, tgt = DIRECTIONS[d]
            for k in (f"asr_{src}", "mt", f"tts_{tgt}"):
                self.get(k, t)
        return t

    def warmup(self, directions=("tw2en", "en2tw")) -> dict[str, dict[str, float]]:
        """Run one tiny synthetic pass per direction through ASR, MT and TTS to trigger one-time
        CUDA/graph compilation. Never touches TurnLog or writes WAVs."""
        wav = (0.01 * np.sin(2.0 * np.pi * 220.0 * np.arange(ASR_SR // 2, dtype=np.float32) / ASR_SR)).astype(np.float32)
        timings: dict[str, dict[str, float]] = {}
        with self.lock:
            for d in directions:
                if d not in DIRECTIONS:
                    raise ValueError(f"direction must be one of {list(DIRECTIONS)}")
                src, tgt = DIRECTIONS[d]
                t_all = time.perf_counter()
                st: dict[str, float] = {}
                asr = self.get(f"asr_{src}")
                mt = self.get("mt")
                tts = self.get(f"tts_{tgt}")
                for key, fn in (
                    ("asr", lambda: asr.transcribe(wav)),
                    ("mt", lambda: mt.translate(WARMUP_TEXT[src], src, tgt)),
                    ("tts", lambda: tts.synth(WARMUP_TEXT[tgt])),
                ):
                    _sync_cuda()
                    t0 = time.perf_counter()
                    fn()
                    _sync_cuda()
                    st[key] = time.perf_counter() - t0
                st["total"] = time.perf_counter() - t_all
                timings[d] = st
                log.info(f"[warmup] {d}: asr {st['asr']:.2f}s, mt {st['mt']:.2f}s, tts {st['tts']:.2f}s, "
                         f"total {st['total']:.2f}s")
        return timings

    def run(self, direction: str, audio: tuple[np.ndarray, int] | None = None, text: str | None = None) -> Result:
        """audio = (wav, sr) in any rate/channels; text (if non-empty) replaces ASR.
        On failure the exception carries .partial_result (what finished before it) for the turn log."""
        r = Result(direction)
        try:
            return self._run(r, direction, audio, text)
        except Exception as e:
            try:
                e.partial_result = r
            except AttributeError:
                pass
            raise

    def _run(self, r: Result, direction: str, audio, text) -> Result:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {list(DIRECTIONS)}")
        src, tgt = DIRECTIONS[direction]
        text = (text or "").strip()
        if not text and audio is None:
            raise ValueError("give audio or text")
        with self.lock:  # one request at a time: the models are shared and not thread-safe on one GPU
            t_all = time.perf_counter()
            if text:
                r.transcript = text
                r.notes.append("typed text: ASR skipped")
            else:
                asr = self.get(f"asr_{src}", r.timings)
                wav16 = to_asr_input(*audio)
                r.input_sec = len(wav16) / ASR_SR
                r.models["asr"] = asr.name
                r.transcript = self._timed(r, "asr", lambda: asr.transcribe(wav16)).strip()
            if not r.transcript:
                r.notes.append("no speech recognised")
                r.timings["total"] = self._elapsed(r, t_all)
                return r
            mt = self.get("mt", r.timings)
            r.models["mt"] = mt.name
            r.translation = self._timed(r, "mt", lambda: mt.translate(r.transcript, src, tgt)).strip()
            tts = self.get(f"tts_{tgt}", r.timings)
            r.models["tts"] = tts.name
            if tts.note:
                r.notes.append(tts.note)
            if r.translation:
                wav, sr = self._timed(r, "tts", lambda: tts.synth(r.translation))
                r.audio, r.sr = np.asarray(wav, np.float32), sr
            r.timings["total"] = self._elapsed(r, t_all)
        return r

    @staticmethod
    def _elapsed(r: Result, t0: float) -> float:
        """Wall time since t0 minus model loading on this request (loading is reported separately)."""
        loads = sum(v for k, v in r.timings.items() if k.startswith("load_"))
        return max(0.0, time.perf_counter() - t0 - loads)

    @staticmethod
    def _timed(r: Result, key: str, fn):
        _sync_cuda()
        t0 = time.perf_counter()
        out = fn()
        _sync_cuda()
        r.timings[key] = time.perf_counter() - t0
        return out


# =========================================================================== turn log
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_session_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{os.getpid()}"


def write_wav(path: Path, wav: np.ndarray, sr: int):
    """Mono 16-bit PCM with the stdlib (no soundfile dependency)."""
    import wave
    w = (np.clip(np.asarray(wav, np.float32), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(sr))
        f.writeframes(w.tobytes())


def _fsync(f):
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:
        pass


def git_info() -> dict:
    root = Path(__file__).resolve().parents[1]
    out = {}
    for k, cmd in (("commit", ["rev-parse", "HEAD"]), ("branch", ["rev-parse", "--abbrev-ref", "HEAD"]),
                   ("dirty", ["status", "--porcelain", "--untracked-files=no"])):
        try:
            p = subprocess.run(["git", *cmd], cwd=root, capture_output=True, text=True, timeout=10)
            out[k] = p.stdout.strip() if p.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            out[k] = None
    if out.get("dirty") is not None:
        out["dirty"] = bool(out["dirty"])
    return out


def gpu_name() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # torch missing or CUDA init failure: the log must not stop the app
        return None


def session_info(cfg: Config, cmd: str) -> dict:
    tw_tts = {"backend": cfg.tw_tts}
    if cfg.tw_tts == "f5":
        tw_tts.update(f5_ckpt_resolved=resolve_f5_ckpt(cfg.f5_ckpt), f5_missing=f5_missing(cfg))
    adapter = cfg.tw_asr_adapter
    return {"started_utc": utc_now(), "command": cmd, "argv": sys.argv, "pid": os.getpid(),
            "python": sys.version.split()[0], "git": git_info(), "gpu": gpu_name(), "config": asdict(cfg),
            "resolved": {"tw_asr_adapter_found": bool(adapter) and (Path(adapter) / "adapter.aka_ft.safetensors").exists(),
                         "mt_model_is_dir": Path(cfg.mt_model).is_dir(), "tw_tts": tw_tts},
            "load_timings_s": {}, "loaded_models": {}}


class TurnLog:
    """Persists a session under <root>/<session>/: session.json, app.log, turns.jsonl (one line per turn,
    flushed and fsynced so a killed runtime loses nothing) and turn_NNNN_in/_out.wav."""

    def __init__(self, root: str | Path, session: str | None = None):
        self.session = session or new_session_id()
        self.dir = Path(root) / self.session
        self.dir.mkdir(parents=True, exist_ok=True)
        self.turns_path = self.dir / "turns.jsonl"
        self.info: dict = {"session": self.session}
        self.n = 0
        self.lock = threading.Lock()
        self.handler: logging.Handler | None = None

    def attach_logging(self, logger: logging.Logger | None = None) -> logging.Handler:
        """Also send Python logging (INFO+) to app.log; FileHandler flushes every record."""
        h = logging.FileHandler(self.dir / "app.log", encoding="utf-8")
        h.setLevel(logging.INFO)
        h.setFormatter(logging.Formatter(LOG_FORMAT, "%Y-%m-%d %H:%M:%S"))
        lg = logger or logging.getLogger()
        lg.addHandler(h)
        if lg.level == logging.NOTSET or lg.level > logging.INFO:
            lg.setLevel(logging.INFO)
        self.handler = h
        return h

    def write_session(self, **update):
        self.info.update(update)
        tmp = self.dir / "session.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.info, f, ensure_ascii=False, indent=1, default=str)
            _fsync(f)
        os.replace(tmp, self.dir / "session.json")

    def note_loads(self, timings: dict, interp: "Interpreter | None" = None):
        loads = {k[5:]: round(v, 3) for k, v in timings.items() if k.startswith("load_")}
        if not loads:
            return
        upd = {"load_timings_s": {**self.info.get("load_timings_s", {}), **loads}}
        if interp is not None:
            upd["loaded_models"] = {k: getattr(m, "name", type(m).__name__) for k, m in interp.models.items()}
        self.write_session(**upd)

    def log_turn(self, direction: str, mode: str, text: str | None, audio, result: Result | None = None,
                 error: BaseException | None = None) -> dict:
        with self.lock:
            self.n += 1
            n = self.n
        stem = f"turn_{n:04d}"
        r = result
        rec = {"ts": utc_now(), "session": self.session, "turn": n, "direction": direction, "input_mode": mode,
               "text": text or "", "transcript": r.transcript if r else "", "translation": r.translation if r else "",
               "timings_s": {k: round(v, 3) for k, v in r.timings.items()} if r else {},
               "models": dict(r.models) if r else {}, "notes": list(r.notes) if r else [],
               "input_sec": None, "output_sec": round(r.output_sec, 3) if r else 0.0,
               "in_wav": None, "out_wav": None, "ok": error is None, "error": None}
        if audio is not None:
            try:
                w, sr = to_mono_float(*audio)
                rec["input_sec"] = round(len(w) / sr, 3) if sr else None
                write_wav(self.dir / f"{stem}_in.wav", w, sr)
                rec["in_wav"] = f"{stem}_in.wav"
            except Exception as e:
                log.warning(f"[turnlog] turn {n}: input audio not saved ({type(e).__name__}: {e})")
        if r is not None and r.audio is not None and len(r.audio) and r.sr:
            try:
                write_wav(self.dir / f"{stem}_out.wav", r.audio, r.sr)
                rec["out_wav"] = f"{stem}_out.wav"
            except Exception as e:
                log.warning(f"[turnlog] turn {n}: output audio not saved ({type(e).__name__}: {e})")
        if error is not None:
            rec["error"] = {"type": type(error).__name__, "message": str(error),
                            "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__))}
        with self.lock, open(self.turns_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            _fsync(f)
        tot = rec["timings_s"].get("total")
        msg = (f"[turn {n}] {direction} {mode}" + (f" {rec['input_sec']:.1f}s" if rec["input_sec"] else "")
               + f" | {rec['transcript']!r} -> {rec['translation']!r}" + (f" | total {tot:.2f}s" if tot is not None else ""))
        if error is not None:
            log.warning(msg + f" | FAILED {type(error).__name__}: {error}")
        else:
            log.info(msg)
        return rec


def run_logged(interp: Interpreter, tlog: TurnLog | None, direction: str, audio=None, text: str | None = None,
               mode: str | None = None) -> Result:
    """interp.run plus one turn-log record, written for failures too (then the exception is re-raised).
    mode: how the audio arrived (mic | upload | file); a typed text always makes it 'text'."""
    typed = bool((text or "").strip())
    mode = "text" if typed else (mode or "audio") if audio is not None else "none"
    try:
        r = interp.run(direction, audio=audio, text=text)
    except Exception as e:
        _safe_log(tlog, interp, direction, mode, text, None if typed else audio, getattr(e, "partial_result", None), e)
        raise
    _safe_log(tlog, interp, direction, mode, text, None if typed else audio, r, None)
    return r


def _safe_log(tlog, interp, direction, mode, text, audio, result, error):
    if tlog is None:
        return
    try:  # a full Drive or a write error must not break the demo turn
        tlog.log_turn(direction, mode, text, audio, result, error)
        if result is not None:
            tlog.note_loads(result.timings, interp)
    except Exception:
        log.exception("[turnlog] could not write the turn record")


# =========================================================================== UI
def timing_md(r: Result) -> str:
    t = r.timings
    rows = [("ASR", t.get("asr")), ("MT", t.get("mt")), ("TTS", t.get("tts")), ("**Total**", t.get("total"))]
    md = "| stage | seconds |\n|---|---|\n" + "\n".join(
        f"| {k} | {'skipped' if v is None else f'{v:.2f}'} |" for k, v in rows)
    loads = {k[5:]: v for k, v in t.items() if k.startswith("load_")}
    if loads:
        md += "\n\nModel loading on this request (not in Total): " + ", ".join(f"{k} {v:.1f}s" for k, v in loads.items())
    if r.input_sec or r.output_sec:
        md += f"\n\nInput {r.input_sec:.1f}s of audio, output {r.output_sec:.1f}s."
        if r.input_sec and t.get("total"):
            md += f" Real-time factor {t['total'] / r.input_sec:.2f} (total / input)."
    if r.models:
        md += "\n\nModels: " + "; ".join(f"{k}: `{v}`" for k, v in r.models.items())
    if r.notes:
        md += "\n\n" + "\n".join(f"- {n}" for n in r.notes)
    return md


def build_ui(interp: Interpreter, cfg: Config, tlog: TurnLog | None = None):
    import gradio as gr

    def handler(direction):
        def fn(audio, text, mode=None):
            try:
                r = run_logged(interp, tlog, direction, audio=(audio[1], audio[0]) if audio is not None else None,
                               text=text, mode=mode)
            except ValueError as e:
                raise gr.Error(str(e))
            out = (r.sr, r.audio) if r.audio is not None and len(r.audio) else None
            return r.transcript, r.translation, out, timing_md(r)
        return fn

    tw_note = getattr(interp.models.get("tts_tw"), "note", "") or twi_voice_note(cfg.tw_tts)
    with gr.Blocks(title="English ↔ Twi interpreter (demo)") as demo:
        gr.Markdown("# English ↔ Twi interpreter — stage 4 demo\n"
                    "Speech recognition → translation → speech, one utterance at a time. "
                    "Record or upload a clip (or type text to skip ASR), then press **Translate**. "
                    f"The first request in each direction also loads its models.\n\n"
                    f"> ⚠️ **{tw_note}**"
                    + (f"\n\nEvery turn (audio, text, timings, errors) is logged to `{tlog.dir}`." if tlog else ""))
        for direction, label in (("tw2en", "Twi → English"), ("en2tw", "English → Twi")):
            src, tgt = DIRECTIONS[direction]
            with gr.Tab(label):
                with gr.Row():
                    with gr.Column():
                        audio_in = gr.Audio(sources=["microphone", "upload"], type="numpy",
                                            label=f"{LANG_NAMES[src]} speech")
                        text_in = gr.Textbox(label=f"…or type {LANG_NAMES[src]} text (skips ASR)", lines=2)
                        btn = gr.Button("Translate", variant="primary")
                        mode = gr.State(None)  # mic | upload, for the turn log
                        audio_in.start_recording(lambda: "mic", None, mode, queue=False, show_progress="hidden")
                        audio_in.stop_recording(lambda: "mic", None, mode, queue=False, show_progress="hidden")
                        audio_in.upload(lambda: "upload", None, mode, queue=False, show_progress="hidden")
                        audio_in.clear(lambda: None, None, mode, queue=False, show_progress="hidden")
                    with gr.Column():
                        transcript = gr.Textbox(label=f"Transcript ({LANG_NAMES[src]})", interactive=False)
                        translation = gr.Textbox(label=f"Translation ({LANG_NAMES[tgt]})", interactive=False)
                        voice = "Twi voice — PROVISIONAL" if tgt == "tw" else "English voice (Kokoro)"
                        audio_out = gr.Audio(label=f"{LANG_NAMES[tgt]} speech · {voice}", type="numpy")
                        timings = gr.Markdown()
                btn.click(handler(direction), [audio_in, text_in, mode], [transcript, translation, audio_out, timings],
                          api_name=direction)
        gr.Markdown(f"Config: MT `{cfg.mt_model}` (batch {cfg.mt_batch_size}) · Twi ASR `{cfg.tw_asr_model}` + "
                    f"`{cfg.tw_asr_adapter or 'stock aka'}` · English ASR `{cfg.en_asr_model}` · "
                    f"Twi TTS `{cfg.tw_tts}` · stage `{cfg.stage_dir or 'off'}` · device `{cfg.device}`")
    return demo


# =========================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_model_flags(sp):
        for name, (default, h) in OPTIONS.items():
            flags = ("--" + name.replace("_", "-"), *FLAG_ALIASES.get(name, ()))
            sp.add_argument(*flags, dest=name, default=None,
                            help=f"{h} [env {env_name(name)}; default {default}]")

    s = sub.add_parser("serve", help="launch the Gradio app")
    add_model_flags(s)
    s.add_argument("--share", action="store_true", help="public gradio.live link (Colab)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--preload", action="store_true", help="load and warm up all models before serving")

    r = sub.add_parser("run", help="one clip or text through one direction")
    add_model_flags(r)
    r.add_argument("--direction", choices=list(DIRECTIONS), required=True)
    r.add_argument("--audio", help="input audio file")
    r.add_argument("--text", help="input text (skips ASR)")
    r.add_argument("--out", help="write the output speech here (.wav)")
    r.add_argument("--json", help="also write the result summary here")
    return p


def run_preload(interp: Interpreter, tlog: TurnLog | None = None) -> tuple[dict, dict[str, dict[str, float]]]:
    """Load all stage models and run one dummy warmup pass per direction without logging turns."""
    t = interp.preload()
    log.info("[load] " + ", ".join(f"{k} {v:.1f}s" for k, v in t.items()))
    if tlog:
        tlog.note_loads(t, interp)
    w = interp.warmup()
    if tlog:
        tlog.write_session(warmup_timings_s={d: {k: round(v, 3) for k, v in st.items()} for d, st in w.items()})
    return t, w


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # gradio's per-request HTTP lines would swamp app.log
    args = build_parser().parse_args(argv)
    cfg = Config.from_args(args)
    tlog = None
    if cfg.log_dir:
        tlog = TurnLog(cfg.log_dir)
        tlog.attach_logging()
        tlog.write_session(**session_info(cfg, args.cmd))
        log.info(f"[turnlog] session {tlog.session}: logging every turn to {tlog.dir}")
    interp = Interpreter.from_config(cfg)
    if args.cmd == "serve":
        if args.preload:
            run_preload(interp, tlog)
        build_ui(interp, cfg, tlog).queue(default_concurrency_limit=1).launch(
            server_name=args.host, server_port=args.port, share=args.share)
        return
    if not args.audio and not args.text:
        raise SystemExit("run needs --audio or --text")
    res = run_logged(interp, tlog, args.direction, audio=read_audio(args.audio) if args.audio else None,
                     text=args.text, mode="file")
    if args.out and res.audio is not None:
        import soundfile as sf
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.out, res.audio, res.sr)
    s = res.summary()
    print(json.dumps(s, ensure_ascii=False, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
