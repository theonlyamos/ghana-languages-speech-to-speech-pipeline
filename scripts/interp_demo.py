"""English <-> Twi interpreter demo (Colab plan stage 4): ASR -> MT -> TTS, both directions,
with per-stage timing and the intermediate text shown in a Gradio app.

  tw2en  Twi speech -> MMS-1B-all + stage-1 aka adapter -> NLLB aka_Latn->eng_Latn -> Kokoro
  en2tw  English speech -> English ASR (Whisper-small / wav2vec2) -> NLLB eng_Latn->aka_Latn
         -> Twi voice: F5 Twi (provisional) or MMS-TTS aka (fallback)

Model loading reuses scripts/train_asr_mms.py (MMS adapter) and scripts/synth_pairs.py
(Translator, CTCModel, WhisperASR, KokoroTTS, F5TTS, MmsVitsTTS). Every path is a CLI flag
with an INTERP_* environment variable as its default (flag > env > built-in default); the
built-in defaults point at Drive as mounted on Colab (/content/drive/MyDrive/...).

Commands
  serve   launch the Gradio app (--share for a public link on Colab)
  run     one clip (or --text) through one direction; prints the result + timings as JSON
          and writes the output wav (used for the CPU smoke test)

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
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

log = logging.getLogger("interp")

ASR_SR = 16_000
DRIVE = os.environ.get("INTERP_DRIVE", "/content/drive/MyDrive")
LANG_CODES = {"tw": "aka_Latn", "en": "eng_Latn"}
LANG_NAMES = {"tw": "Twi", "en": "English"}
DIRECTIONS = {"tw2en": ("tw", "en"), "en2tw": ("en", "tw")}
TWI_VOICE_NOTE = ("Twi voice is provisional: the voice retrain (plan stage 3) is undecided, and the current "
                  "F5 Twi voice is known to be flat/wrong-toned.")

# name -> (default, help). Each is a --flag (dashes) and an INTERP_<NAME> env var.
OPTIONS = {
    "device": ("auto", "auto | cpu | cuda"),
    "tw_asr_model": ("facebook/mms-1b-all", "MMS base model (hub id or dir)"),
    "tw_asr_adapter": (f"{DRIVE}/ghana_asr/aka_v1/best_adapter",
                       "stage-1 adapter dir (adapter.aka_ft.safetensors + vocab.json); '' = stock aka adapter"),
    "en_asr_model": ("openai/whisper-small", "English ASR: a Whisper or wav2vec2-CTC model"),
    "mt_model": (f"{DRIVE}/ghana_sts/mt/run1/final_bf16", "NLLB checkpoint (fine-tuned 1.3B)"),
    "mt_fallback": ("facebook/nllb-200-distilled-600M", "used when --mt-model is not a local dir/hub id that loads"),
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
}


def env_name(name: str) -> str:
    return "INTERP_" + name.upper()


@dataclass
class Config:
    device: str = "auto"
    tw_asr_model: str = OPTIONS["tw_asr_model"][0]
    tw_asr_adapter: str = OPTIONS["tw_asr_adapter"][0]
    en_asr_model: str = OPTIONS["en_asr_model"][0]
    mt_model: str = OPTIONS["mt_model"][0]
    mt_fallback: str = OPTIONS["mt_fallback"][0]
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

    @classmethod
    def from_args(cls, args) -> "Config":
        kw = {}
        for name in OPTIONS:
            v = getattr(args, name, None)
            if v is None:
                v = os.environ.get(env_name(name), OPTIONS[name][0])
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

    def __init__(self, model_id: str, adapter: str, device: str):
        import train_asr_mms as T
        self.T = T
        adapter = adapter or ""
        if adapter and not (Path(adapter) / "adapter.aka_ft.safetensors").exists():
            log.warning(f"[asr tw] adapter {adapter} not found; using the stock MMS aka adapter (WER ~57 vs 37)")
            adapter = ""
        if adapter:
            v = json.loads((Path(adapter) / "vocab.json").read_text(encoding="utf-8"))[T.LANG]
            self.vocab = sorted(v, key=v.get)
        else:
            self.vocab = T.base_vocab(model_id)
        self.device = device
        self.model = T.load_model(model_id, self.vocab, adapter or None, device).eval()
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
    def __init__(self, path: str, fallback: str, device: str, num_beams: int, max_new_tokens: int = 200):
        import synth_pairs as S
        kw = {"batch_size": 1, "num_beams": num_beams, "max_new_tokens": max_new_tokens}
        try:
            self.t = S.Translator(path, device, **kw)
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
            ckpt = resolve_f5_ckpt(cfg.f5_ckpt)
            rt = cfg.f5_ref_text
            rt = Path(rt).read_text(encoding="utf-8").strip() if Path(rt).is_file() else rt
            voices = {"twi": {"ref_wav": cfg.f5_ref_wav, "ref_text": rt}}
            b = S.F5TTS(device, ckpt, cfg.f5_vocab, voices, batch_size=8, nfe=cfg.f5_nfe, speed=cfg.f5_speed, twi=True)
            return TTS(b, "twi", f"F5 Twi {Path(ckpt).name}", provisional=True, note=TWI_VOICE_NOTE)
        log.warning(f"[tts tw] F5 files missing ({'; '.join(miss)}); falling back to {cfg.mms_tts_model}")
        note = f"F5 Twi voice not found ({'; '.join(miss)}); using MMS-TTS fallback. " + TWI_VOICE_NOTE
    elif cfg.tw_tts == "mms":
        note = TWI_VOICE_NOTE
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
            "asr_tw": lambda: TwiASR(cfg.tw_asr_model, cfg.tw_asr_adapter, dev),
            "asr_en": lambda: EnglishASR(cfg.en_asr_model, dev),
            "mt": lambda: MT(cfg.mt_model, cfg.mt_fallback, dev, cfg.num_beams, cfg.mt_max_new_tokens),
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

    def run(self, direction: str, audio: tuple[np.ndarray, int] | None = None, text: str | None = None) -> Result:
        """audio = (wav, sr) in any rate/channels; text (if non-empty) replaces ASR."""
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {list(DIRECTIONS)}")
        src, tgt = DIRECTIONS[direction]
        r = Result(direction)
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


def build_ui(interp: Interpreter, cfg: Config):
    import gradio as gr

    def handler(direction):
        def fn(audio, text):
            try:
                r = interp.run(direction, audio=(audio[1], audio[0]) if audio is not None else None, text=text)
            except ValueError as e:
                raise gr.Error(str(e))
            out = (r.sr, r.audio) if r.audio is not None and len(r.audio) else None
            return r.transcript, r.translation, out, timing_md(r)
        return fn

    with gr.Blocks(title="English ↔ Twi interpreter (demo)") as demo:
        gr.Markdown("# English ↔ Twi interpreter — stage 4 demo\n"
                    "Speech recognition → translation → speech, one utterance at a time. "
                    "Record or upload a clip (or type text to skip ASR), then press **Translate**. "
                    f"The first request in each direction also loads its models.\n\n"
                    f"> ⚠️ **{TWI_VOICE_NOTE}**")
        for direction, label in (("tw2en", "Twi → English"), ("en2tw", "English → Twi")):
            src, tgt = DIRECTIONS[direction]
            with gr.Tab(label):
                with gr.Row():
                    with gr.Column():
                        audio_in = gr.Audio(sources=["microphone", "upload"], type="numpy",
                                            label=f"{LANG_NAMES[src]} speech")
                        text_in = gr.Textbox(label=f"…or type {LANG_NAMES[src]} text (skips ASR)", lines=2)
                        btn = gr.Button("Translate", variant="primary")
                    with gr.Column():
                        transcript = gr.Textbox(label=f"Transcript ({LANG_NAMES[src]})", interactive=False)
                        translation = gr.Textbox(label=f"Translation ({LANG_NAMES[tgt]})", interactive=False)
                        voice = "Twi voice — PROVISIONAL" if tgt == "tw" else "English voice (Kokoro)"
                        audio_out = gr.Audio(label=f"{LANG_NAMES[tgt]} speech · {voice}", type="numpy")
                        timings = gr.Markdown()
                btn.click(handler(direction), [audio_in, text_in], [transcript, translation, audio_out, timings],
                          api_name=direction)
        gr.Markdown(f"Config: MT `{cfg.mt_model}` · Twi ASR `{cfg.tw_asr_model}` + `{cfg.tw_asr_adapter or 'stock aka'}`"
                    f" · English ASR `{cfg.en_asr_model}` · Twi TTS `{cfg.tw_tts}` · device `{cfg.device}`")
    return demo


# =========================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_model_flags(sp):
        for name, (default, h) in OPTIONS.items():
            sp.add_argument("--" + name.replace("_", "-"), dest=name, default=None,
                            help=f"{h} [env {env_name(name)}; default {default}]")

    s = sub.add_parser("serve", help="launch the Gradio app")
    add_model_flags(s)
    s.add_argument("--share", action="store_true", help="public gradio.live link (Colab)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--preload", action="store_true", help="load all models before serving")

    r = sub.add_parser("run", help="one clip or text through one direction")
    add_model_flags(r)
    r.add_argument("--direction", choices=list(DIRECTIONS), required=True)
    r.add_argument("--audio", help="input audio file")
    r.add_argument("--text", help="input text (skips ASR)")
    r.add_argument("--out", help="write the output speech here (.wav)")
    r.add_argument("--json", help="also write the result summary here")
    return p


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    cfg = Config.from_args(args)
    interp = Interpreter.from_config(cfg)
    if args.cmd == "serve":
        if args.preload:
            t = interp.preload()
            log.info("[load] " + ", ".join(f"{k} {v:.1f}s" for k, v in t.items()))
        build_ui(interp, cfg).queue(default_concurrency_limit=1).launch(
            server_name=args.host, server_port=args.port, share=args.share)
        return
    if not args.audio and not args.text:
        raise SystemExit("run needs --audio or --text")
    res = interp.run(args.direction, audio=read_audio(args.audio) if args.audio else None, text=args.text)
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
