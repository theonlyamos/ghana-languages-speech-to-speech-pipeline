"""Synthetic parallel speech for the English <-> Twi interpreter (Colab plan stages 5 and 6).

Two directions, one resumable sharded pipeline:

  tw2en  real Twi speech + transcript (WAXAL ASR/aka *train* only) -> NLLB tw->en (batched)
         -> English TTS (Kokoro by default, a few fixed voices)
  en2tw  real English speech + transcript (LibriSpeech clean) -> NLLB en->tw
         -> F5 Twi voice (model path + ref clip/text arguments, batched)

Every pair also gets
  * word-level CTC forced alignment of both clips (MMS for Twi, wav2vec2 for English),
  * target-side ASR round trip (CER) and a back-translation chrF check, cutoffs as arguments,
  * a record in the manifest; rejected pairs are kept with keep=false so cutoffs can be
    re-tuned later without a GPU (`export`).

Shards: the plan (plan.json) fixes which source rows go in which shard. A shard is
written as one tar (audio) + one JSONL (records); manifest.json is rewritten after every
shard and, with --drive-dir, the shard files and the manifest are copied to Drive at once.
A reclaimed session therefore loses at most the shard it was working on. A timer thread
also mirrors the whole output folder (and the run log) to Drive every --backup-min (30).

Commands
  plan       build plan.json only (CPU, reads transcripts only)
  run        process shards (resumes from manifest.json, local or Drive)
  run --probe N   time N items, report sec/sentence and projected CU per 10k pairs
  tts-bench  English TTS throughput + round-trip CER per engine/voice (Kokoro vs F5)
  export     merge shard records into pairs.jsonl with (new) cutoffs, print stats

See docs/synth_pairs.md for launch commands, the manifest schema and costs.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import traceback
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_checks import (  # noqa: E402
    F5_EN_REF_TEXT, decode_audio_bytes, fix_twi, free_memory, gpu_name, is_oom, json_safe, resample,
    write_json_atomic,
)

SCHEMA_VERSION = 1
CU_RATES = {"A100": 13.1, "L4": 2.73}  # measured on Amos's account (A100 80 GB billed ~13.1 in stage 2)
ASR_SR = 16_000
HERE = Path(__file__).resolve().parent
EVAL_EXCLUDE = HERE / "synth_exclude" / "twi_tts_eval_220.tsv"
log = logging.getLogger("synth")

# Source presets. Licences checked 2026-12-19 on the Hugging Face dataset cards.
SOURCES = {
    "waxal_aka": {
        "repo": "google/WaxalNLP", "pattern": "data/ASR/aka/aka-train-*.parquet", "split": "train",
        "text": "transcription", "id": "id", "speaker": "speaker_id", "gender": "gender", "lang": "tw",
        "exclude_patterns": ["data/ASR/aka/aka-test-*.parquet"], "exclude_files": [str(EVAL_EXCLUDE)],
        "license": "CC-BY-4.0 (Akan ASR from University of Ghana / UGSpeechData)",
    },
    "librispeech_clean100": {
        "repo": "openslr/librispeech_asr", "pattern": "clean/train.100/*.parquet", "split": "train.clean.100",
        "text": "text", "id": "id", "speaker": "speaker_id", "gender": None, "lang": "en",
        "exclude_patterns": [], "exclude_files": [], "license": "CC-BY-4.0",
    },
    "librispeech_clean360": {
        "repo": "openslr/librispeech_asr", "pattern": "clean/train.360/*.parquet", "split": "train.clean.360",
        "text": "text", "id": "id", "speaker": "speaker_id", "gender": None, "lang": "en",
        "exclude_patterns": [], "exclude_files": [], "license": "CC-BY-4.0",
    },
}

DIRECTIONS = {
    "tw2en": {"src": "tw", "tgt": "en", "src_code": "aka_Latn", "tgt_code": "eng_Latn", "source": "waxal_aka",
              "tts": "kokoro", "max_cer": 0.10},
    "en2tw": {"src": "en", "tgt": "tw", "src_code": "eng_Latn", "tgt_code": "aka_Latn",
              "source": "librispeech_clean100", "tts": "f5", "max_cer": 0.20},
}
DEFAULT_KOKORO_VOICES = ["af_heart", "am_michael", "bf_emma", "bm_george"]
DEFAULTS = {
    "mt_model": "facebook/nllb-200-1.3B",
    "en_ctc": "facebook/wav2vec2-large-960h-lv60-self",
    "tw_ctc": "facebook/mms-1b-all", "tw_ctc_adapter": "aka",
    "kokoro_repo": "hexgrad/Kokoro-82M",
}

# Same look-alike map as compare_asr.normalize (copied: compare_asr imports pandas at module level).
LOOKALIKES = {"ε": "ɛ", "Ɛ": "ɛ", "Ε": "ɛ", "є": "ɛ", "ℇ": "ɛ", "ↄ": "ɔ", "Ɔ": "ɔ", "Ↄ": "ɔ", "Ŋ": "ŋ",
              "’": "'", "‘": "'"}
# Last resort for aligners whose vocabulary lacks a letter (e.g. an English CTC model on Twi).
ROMAN = {"ɛ": "e", "ɔ": "o", "ŋ": "n", "ɖ": "d", "ƒ": "f", "ʋ": "v", "ɣ": "g"}


# =========================================================================== text
def normalize(text: str) -> str:
    """Scoring normaliser (same rules as compare_asr.normalize): lowercase, look-alikes,
    no tone marks, no punctuation."""
    text = unicodedata.normalize("NFC", text or "")
    text = "".join(LOOKALIKES.get(c, c) for c in text).lower()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[^\w\s']", " ", text).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def clean_source_text(text: str, lang: str) -> str:
    """Text as fed to MT. LibriSpeech is upper case without punctuation: sentence case it."""
    if lang == "tw":
        return fix_twi(text)
    t = " ".join((text or "").split())
    if t and t.upper() == t:
        t = t.lower()
        t = t[0].upper() + t[1:]
        t = re.sub(r"\bi\b", "I", t)
    return t


def split_sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in re.split(r"(?<=[.!?])\s+", text or "")) if s]


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Sentence pieces, merged up to max_chars; an over-long sentence is cut at commas, then words."""
    pieces = []
    for s in split_sentences(text):
        if len(s) <= max_chars:
            pieces.append(s)
            continue
        cur = ""
        for part in re.split(r"(?<=[,;:])\s+", s):
            for w in part.split() if len(part) > max_chars else [part]:
                if cur and len(cur) + 1 + len(w) > max_chars:
                    pieces.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
        if cur:
            pieces.append(cur)
    out, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        out.append(cur)
    return out


def safe_id(s) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("._")[:120] or "x"


def stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:12], 16)


# =========================================================================== metrics
def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """Character error rate on normalize()d text (spaces count as characters, like jiwer)."""
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    try:
        import jiwer
        return float(jiwer.cer(r, h))
    except ImportError:
        return edit_distance(r, h) / len(r)


def chrf(hyp: str, ref: str) -> float:
    from sacrebleu.metrics import CHRF
    return float(CHRF().sentence_score(normalize(hyp), [normalize(ref)]).score)


def translation_problem(src: str, mt: str, max_len_ratio: float, min_latin: float = 0.9) -> str | None:
    """Pre-TTS check, so runaway or wrong-script MT output never costs TTS time.
    Both targets (English, Twi) are Latin script; ɛ/ɔ are Latin letters."""
    if not (mt or "").strip():
        return "empty_translation"
    letters = [c for c in mt if c.isalpha()]
    if letters and sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters) < min_latin:
        return "bad_translation_script"
    if max_len_ratio and len(mt) > max_len_ratio * max(len(src or ""), 20):
        return "bad_translation_length"
    return None


def decide_keep(rec: dict, cut: dict) -> tuple[bool, list[str]]:
    """Filter decision from stored metrics only, so export can re-run it with new cutoffs."""
    if rec.get("status") != "ok":
        return False, [rec.get("status") or "error"]
    f, reasons = rec.get("filter") or {}, []
    if f.get("cer") is None or f["cer"] > cut["max_cer"]:
        reasons.append("cer")
    if cut.get("min_bt_chrf") is not None and (f.get("bt_chrf") is None or f["bt_chrf"] < cut["min_bt_chrf"]):
        reasons.append("bt_chrf")
    r = f.get("dur_ratio")
    if r is None or not (cut["min_dur_ratio"] <= r <= cut["max_dur_ratio"]):
        reasons.append("dur_ratio")
    if cut.get("require_align", True):
        al = rec.get("align") or {}
        for side in ("source", "target"):
            a = al.get(side) or {}
            if not a.get("words") or (a.get("coverage") or 0) < cut["min_align_coverage"]:
                reasons.append(f"align_{side}")
    return not reasons, reasons


def cu_rate_for(gpu: str, override: float | None = None) -> float:
    if override is not None:
        return override
    for k, v in CU_RATES.items():
        if k in (gpu or ""):
            return v
    return 0.0


def project_cu(sec_per_pair: float) -> dict:
    """CU per 10k pairs at the measured A100 and L4 rates."""
    hours = sec_per_pair * 10_000 / 3600
    return {f"{k}_cu_per_10k": round(hours * v, 1) for k, v in CU_RATES.items()} | {"gpu_hours_per_10k": round(hours, 2)}


# =========================================================================== CTC forced alignment
def ctc_forced_align(logp: np.ndarray, tokens: list[int], blank: int):
    """Viterbi CTC alignment. logp: (T, V) log-probs. Returns, per token, (start_frame, end_frame_excl,
    mean prob), or None if the clip has too few frames for the token sequence."""
    T, L = logp.shape[0], len(tokens)
    if L == 0:
        return []
    need = L + sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)
    if T < need:
        return None
    ext = np.full(2 * L + 1, blank, dtype=np.int64)
    ext[1::2] = tokens
    S = len(ext)
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[3::2] = ext[3::2] != ext[1:-2:2]
    neg = -np.inf
    dp = np.full(S, neg)
    dp[0] = logp[0, blank]
    dp[1] = logp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        p1 = np.concatenate(([neg], dp[:-1]))
        p2 = np.concatenate(([neg, neg], dp[:-2]))
        p2[~skip_ok] = neg
        cand = np.stack([dp, p1, p2])
        arg = cand.argmax(0)
        dp = cand[arg, np.arange(S)] + logp[t, ext]
        bp[t] = arg
    s = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    if not np.isfinite(dp[s]):
        return None
    states = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(bp[t, s])
    out = []
    for i in range(L):
        fr = np.nonzero(states == 2 * i + 1)[0]
        out.append((int(fr[0]), int(fr[-1]) + 1, float(np.exp(logp[fr, tokens[i]]).mean())))
    return out


def text_to_ctc(text: str, vocab: dict, upper: bool) -> tuple[list[str], list[int], list[int]]:
    """Words of `text` and the CTC token ids for each (word index per token). Characters the
    vocabulary lacks are romanised (ɛ->e...) or dropped; a word can end up with no tokens."""
    words, ids, owner = text.split(), [], []
    for wi, w in enumerate(words):
        w2 = "".join(LOOKALIKES.get(c, c) for c in unicodedata.normalize("NFC", w))
        w2 = w2.upper() if upper else w2.lower()
        for c in w2:
            cands = [c, ROMAN.get(c.lower(), "")]
            cands.append("".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x)))
            for cand in cands:
                cand = cand.upper() if upper else cand
                if cand and all(x in vocab for x in cand):
                    for x in cand:
                        ids.append(vocab[x])
                        owner.append(wi)
                    break
    return words, ids, owner


def words_from_alignment(words, owner, spans, frame_sec: float) -> tuple[list[dict], float]:
    """Word records {w, s, e, p}; words without tokens get a zero-length span at the previous end."""
    per = {}
    for wi, (a, b, p) in zip(owner, spans):
        d = per.setdefault(wi, [a, b, []])
        d[0], d[1] = min(d[0], a), max(d[1], b)
        d[2].append(p)
    out, last = [], 0.0
    for wi, w in enumerate(words):
        if wi in per:
            a, b, ps = per[wi]
            rec = {"w": w, "s": round(a * frame_sec, 3), "e": round(b * frame_sec, 3), "p": round(float(np.mean(ps)), 3)}
            last = rec["e"]
        else:
            rec = {"w": w, "s": last, "e": last, "p": None}
        out.append(rec)
    return out, (len(per) / len(words) if words else 0.0)


# =========================================================================== models
def torch_setup(device: str):
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
    return torch, dev, dtype


def from_pretrained(cls, path, dtype, **kw):
    try:
        return cls.from_pretrained(path, dtype=dtype, **kw)
    except TypeError:  # transformers < 4.56 spells it torch_dtype
        return cls.from_pretrained(path, torch_dtype=dtype, **kw)


class Translator:
    """Any HF seq2seq checkpoint (path or hub id). NLLB/M2M-style models get src_lang and a forced
    target-language BOS when the code is a token of the tokenizer; other models translate as is."""

    def __init__(self, path: str, device: str, batch_size=16, num_beams=4, max_chars=300, max_new_tokens=256):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch, self.device, dtype = torch_setup(device)
        self.path, self.bs, self.beams, self.max_chars, self.max_new = path, batch_size, num_beams, max_chars, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = from_pretrained(AutoModelForSeq2SeqLM, path, dtype).to(self.device).eval()
        self.vocab = set(self.tok.get_vocab())

    def lang_codes(self, src_code, tgt_code) -> bool:
        return src_code in self.vocab and tgt_code in self.vocab

    def translate(self, texts: list[str], src_code: str, tgt_code: str) -> list[str]:
        pieces, owner = [], []
        for i, t in enumerate(texts):
            for p in chunk_text(t, self.max_chars) or [""]:
                pieces.append(p)
                owner.append(i)
        coded = self.lang_codes(src_code, tgt_code)
        gen = {"num_beams": self.beams, "max_new_tokens": self.max_new}
        if coded:
            self.tok.src_lang = src_code
            gen["forced_bos_token_id"] = self.tok.convert_tokens_to_ids(tgt_code)
        out = [""] * len(pieces)
        order = sorted(range(len(pieces)), key=lambda i: -len(pieces[i]))
        bs = self.bs
        k = 0
        while k < len(order):
            idx = [i for i in order[k:k + bs] if pieces[i]]
            try:
                if idx:
                    enc = self.tok([pieces[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                                   max_length=512).to(self.device)
                    with self.torch.inference_mode():
                        ids = self.model.generate(**enc, **gen)
                    for i, s in zip(idx, self.tok.batch_decode(ids, skip_special_tokens=True)):
                        out[i] = s.strip()
                k += bs
            except Exception as e:
                if is_oom(e) and bs > 1:
                    bs = max(1, bs // 2)
                    free_memory()
                    log.warning(f"[mt] OOM, batch size -> {bs}")
                    continue
                raise
        res = [[] for _ in texts]
        for i, s in zip(owner, out):
            if s:
                res[i].append(s)
        return [" ".join(r) for r in res]


class CTCModel:
    """wav2vec2-style CTC model: greedy transcript and word-level forced alignment from one
    forward pass. MMS: pass adapter='aka' (Twi). A stage-1 fine-tune is a path (+ optional LoRA)."""

    def __init__(self, path: str, device: str, adapter: str | None = None, lora: str | None = None,
                 adapter_dir: str | None = None):
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        self.torch, self.device, dtype = torch_setup(device)
        self.path, self.adapter, self.adapter_dir = path, adapter, adapter_dir
        self.processor = AutoProcessor.from_pretrained(path)
        kw = {"target_lang": adapter, "ignore_mismatched_sizes": True} if adapter else {}
        if adapter:
            self.processor.tokenizer.set_target_lang(adapter)
        model = from_pretrained(Wav2Vec2ForCTC, path, dtype, **kw)
        if adapter_dir:
            model = self._load_adapter_dir(model, adapter_dir, adapter)
        if lora:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora).merge_and_unload()
        self.model = model.to(self.device).eval()
        tok = self.processor.tokenizer
        self.vocab = tok.get_vocab()
        self.blank = tok.pad_token_id
        self.delim = getattr(tok, "word_delimiter_token", "|")
        letters = [k for k in self.vocab if len(k) == 1 and k.isalpha()]
        self.upper = sum(k.isupper() for k in letters) > sum(k.islower() for k in letters)

    def _load_adapter_dir(self, model, adapter_dir: str, lang: str | None):
        """Stage-1 fine-tune from train_asr_mms.save_adapter: adapter.<lang>_ft.safetensors (adapter
        layers + lm_head) and vocab.json {lang: {char: id}}, which may add letters to the stock vocab."""
        import tempfile
        from safetensors.torch import load_file
        from transformers import Wav2Vec2CTCTokenizer
        torch, d, lang = self.torch, Path(adapter_dir), lang or "aka"
        files = sorted(d.glob("adapter.*_ft.safetensors"))
        if not files:
            raise SystemExit(f"{adapter_dir}: no adapter.*_ft.safetensors")
        sd = load_file(str(files[0]))
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        vocab = vocab.get(lang, vocab)
        n = len(vocab)
        if model.lm_head.out_features != n:
            old = model.lm_head
            model.lm_head = torch.nn.Linear(old.in_features, n).to(old.weight.dtype)
            model.config.vocab_size = n
        expected = set(model._get_adapters())
        if set(sd) != expected:
            raise SystemExit(f"{adapter_dir}: adapter keys do not match {self.path} "
                             f"(missing {sorted(expected - set(sd))[:3]}, extra {sorted(set(sd) - expected)[:3]})")
        model.load_state_dict(sd, strict=False)
        tmp = Path(tempfile.mkdtemp(prefix="ctc_vocab_")) / "vocab.json"
        tmp.write_text(json.dumps({lang: vocab}, ensure_ascii=False), encoding="utf-8")
        self.processor.tokenizer = Wav2Vec2CTCTokenizer(str(tmp), target_lang=lang, word_delimiter_token="|")
        log.info(f"[ctc] {self.path} + {files[0]} ({n} labels)")
        return model

    def logprobs(self, wav16: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = self.processor(wav16, sampling_rate=ASR_SR, return_tensors="pt").input_values
        with torch.inference_mode():
            logits = self.model(x.to(self.device, next(self.model.parameters()).dtype)).logits[0]
        return torch.log_softmax(logits.float(), -1).cpu().numpy()

    def transcribe_lp(self, lp: np.ndarray) -> str:
        ids = lp.argmax(-1)
        return self.processor.decode(ids).strip()

    def align_lp(self, lp: np.ndarray, text: str, dur: float) -> dict:
        words, ids, owner = text_to_ctc(text, self.vocab, self.upper)
        frame_sec = dur / max(1, lp.shape[0])
        spans = ctc_forced_align(lp, ids, self.blank) if ids else None
        if not spans:
            return {"model": self.name(), "words": [], "coverage": 0.0,
                    "error": "too_few_frames" if ids else "no_alignable_chars"}
        wds, cov = words_from_alignment(words, owner, spans, frame_sec)
        return {"model": self.name(), "words": wds, "coverage": round(cov, 3), "frame_sec": round(frame_sec, 5)}

    def name(self) -> str:
        return self.path + (f"#{self.adapter}" if self.adapter else "") + (f"+{self.adapter_dir}" if self.adapter_dir else "")


class WhisperASR:
    """Optional target-side ASR (e.g. openai/whisper-large-v3-turbo) instead of the CTC model."""

    def __init__(self, path: str, device: str, lang: str, batch_size=16):
        from transformers import pipeline
        torch, dev, dtype = torch_setup(device)
        self.path, self.lang, self.bs = path, {"en": "en", "tw": None}.get(lang), batch_size
        try:
            self.pipe = pipeline("automatic-speech-recognition", model=path, device=dev, dtype=dtype)
        except TypeError:
            self.pipe = pipeline("automatic-speech-recognition", model=path, device=dev, torch_dtype=dtype)

    def transcribe(self, wavs16: list[np.ndarray]) -> list[str]:
        gk = {"task": "transcribe"} | ({"language": self.lang} if self.lang else {})
        res = self.pipe([{"raw": w, "sampling_rate": ASR_SR} for w in wavs16], chunk_length_s=30,
                        batch_size=self.bs, generate_kwargs=gk)
        return [r["text"].strip() for r in res]


# --------------------------------------------------------------------------- TTS backends
class KokoroTTS:
    """hexgrad/Kokoro-82M (Apache-2.0). Voice prefix: a=US, b=UK English; f/m = female/male."""
    sr = 24_000
    engine = "kokoro"

    def __init__(self, device: str, repo: str = DEFAULTS["kokoro_repo"], speed: float = 1.0):
        from kokoro import KModel, KPipeline
        torch, dev, _ = torch_setup(device)
        self.torch, self.repo, self.speed, self.KPipeline = torch, repo, speed, KPipeline
        self.model = KModel(repo_id=repo).to(dev).eval()
        self.pipes = {}

    def _pipe(self, voice: str):
        lc = voice[0]
        if lc not in self.pipes:
            self.pipes[lc] = self.KPipeline(lang_code=lc, repo_id=self.repo, model=self.model)
        return self.pipes[lc]

    def synth(self, texts: list[str], voices: list[str]) -> list[np.ndarray]:
        out = []
        for t, v in zip(texts, voices):
            segs = [r.audio for r in self._pipe(v)(t, voice=v, speed=self.speed) if r.audio is not None]
            out.append(np.concatenate([s.float().cpu().numpy() for s in segs]) if segs else np.zeros(0, np.float32))
        return out

    def model_name(self):
        return self.repo


class F5TTS:
    """F5-TTS through phase0_checks.F5Batch: one CFM.sample call per length-bucketed batch of
    text chunks that share a voice. Pretrained English (ckpt='') or the Twi fine-tune (ckpt+vocab)."""
    sr = 24_000
    engine = "f5"

    def __init__(self, device: str, ckpt: str, vocab: str, voices: dict, batch_size=8, nfe=32,
                 speed=1.0, max_chars=135, gap_sec=0.12, twi=False):
        from phase0_checks import F5Batch, load_ref_audio
        _, dev, _ = torch_setup(device)
        self.f5 = F5Batch(ckpt, vocab, dev)
        self.ckpt, self.bs, self.nfe, self.speed, self.max_chars, self.gap, self.twi = \
            ckpt, batch_size, nfe, speed, max_chars, gap_sec, twi
        self.voices = {}
        for name, v in voices.items():
            wav, rms = load_ref_audio(v["ref_wav"])
            self.voices[name] = (wav, rms, v["ref_text"])

    def synth(self, texts: list[str], voices: list[str]) -> list[np.ndarray]:
        from phase0_checks import f5_bucket_batches
        chunks = []  # (item index, chunk index, text)
        for i, t in enumerate(texts):
            t = fix_twi(t) if self.twi else t
            for j, c in enumerate(chunk_text(t, self.max_chars) or [t]):
                chunks.append((i, j, c))
        got = {}
        for vname in sorted(set(voices)):
            ref_wav, ref_rms, ref_text = self.voices[vname]
            mine = [k for k, (i, _, _) in enumerate(chunks) if voices[i] == vname]
            frames = self.f5.est_frames(ref_wav, ref_text, [chunks[k][2] for k in mine], self.speed)
            fr = dict(zip(mine, frames))
            bs = self.bs
            todo = f5_bucket_batches(mine, bs, [fr[k] for k in mine])
            while todo:
                batch = todo.pop(0)
                try:
                    waves, _ = self.f5.synth(ref_wav, ref_rms, ref_text, [chunks[k][2] for k in batch],
                                             nfe=self.nfe, speed=self.speed, seed=stable_hash(chunks[batch[0]][2]) % 2**31)
                    got.update(zip(batch, waves))
                except Exception as e:
                    if is_oom(e) and len(batch) > 1:
                        free_memory()
                        half = len(batch) // 2
                        todo[:0] = [batch[:half], batch[half:]]
                        log.warning(f"[f5] OOM at batch {len(batch)}, splitting")
                        continue
                    raise
        gap = np.zeros(int(self.gap * self.sr), np.float32)
        out = []
        for i in range(len(texts)):
            parts = [got[k] for k, (ii, _, _) in enumerate(chunks) if ii == i]
            joined = []
            for p in parts:
                joined += [p, gap]
            out.append(np.concatenate(joined[:-1]) if joined else np.zeros(0, np.float32))
        return out

    def model_name(self):
        return self.ckpt or "pretrained:F5TTS_v1_Base"


class MmsVitsTTS:
    """facebook/mms-tts-* (VITS, single speaker, CC-BY-NC-4.0). Small enough for the CPU smoke test."""
    engine = "mms"

    def __init__(self, device: str, path: str):
        from transformers import AutoTokenizer, VitsModel
        self.torch, self.device, _ = torch_setup(device)
        self.path = path
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = VitsModel.from_pretrained(path).to(self.device).eval()
        self.sr = int(self.model.config.sampling_rate)

    def synth(self, texts, voices):
        out = []
        for t in texts:
            enc = self.tok(t, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                self.torch.manual_seed(stable_hash(t) % 2**31)
                out.append(self.model(**enc).waveform[0].float().cpu().numpy())
        return out

    def model_name(self):
        return self.path


def voice_gender(engine: str, voice: str) -> str | None:
    if engine == "kokoro" and len(voice) > 1 and voice[1] in "fm":
        return {"f": "female", "m": "male"}[voice[1]]
    return None


def pick_voices(item_id: str, gender: str | None, voices: list[str], engine: str, k: int, match_gender: bool) -> list[str]:
    """k distinct voices for an item, fixed by the item id (identical across resumes)."""
    cands = voices
    g = (gender or "").lower()
    if match_gender and g in ("male", "female"):
        same = [v for v in voices if voice_gender(engine, v) == g]
        cands = same or voices
    start = stable_hash(item_id) % len(cands)
    return [cands[(start + j) % len(cands)] for j in range(min(k, len(cands)))]


# =========================================================================== source data
class Source:
    def __init__(self, name: str, stream: bool, files: list[str] | None = None):
        self.name, self.cfg, self.stream = name, SOURCES[name], stream
        self._files = files
        self._open = {}

    def list(self, pattern: str) -> list[str]:
        if self.cfg.get("local_dir"):  # tests / pre-downloaded copies
            root = Path(self.cfg["local_dir"])
            return sorted(str(f) for f in root.glob(pattern))
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(self.cfg["repo"], repo_type="dataset")
        return sorted(f for f in files if fnmatch.fnmatch(f, pattern))

    def files(self) -> list[str]:
        if self._files is None:
            self._files = self.list(self.cfg["pattern"])
            bad = [f for f in self._files if "test" in Path(f).name or "valid" in Path(f).name]
            if bad:
                raise SystemExit(f"[plan] refusing non-train files for {self.name}: {bad}")
        return self._files

    def parquet(self, f: str):
        import pyarrow.parquet as pq
        if f not in self._open:
            if os.path.exists(f):
                self._open[f] = pq.ParquetFile(f)
            elif self.stream:
                from huggingface_hub import HfFileSystem
                self._open[f] = pq.ParquetFile(HfFileSystem().open(f"datasets/{self.cfg['repo']}/{f}", "rb"))
            else:
                from huggingface_hub import hf_hub_download
                self._open[f] = pq.ParquetFile(hf_hub_download(self.cfg["repo"], f, repo_type="dataset"))
        return self._open[f]

    def columns(self, f: str, cols: list[str]) -> dict:
        pf = self.parquet(f)
        cols = [c for c in cols if c and c in pf.schema_arrow.names]
        t = pf.read(columns=cols)
        return {c: t.column(c).to_pylist() for c in cols}

    def rows(self, f: str, rows: list[int], cols: list[str]) -> dict[int, dict]:
        pf = self.parquet(f)
        cols = [c for c in cols if c and c in pf.schema_arrow.names]
        starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
        out = {}
        by_group = {}
        for r in rows:
            g = int(np.searchsorted(starts, r, side="right") - 1)
            by_group.setdefault(g, []).append(r)
        for g, rs in by_group.items():
            t = pf.read_row_group(g, columns=cols).to_pylist()
            for r in rs:
                out[r] = t[r - int(starts[g])]
        return out

    def close(self):
        self._open.clear()


def load_exclusions(src: Source, extra_files: list[str]) -> dict:
    """Normalised whole texts and sentences that must not appear in the synthetic data:
    every row of the excluded splits (WAXAL aka test) and the 220 TTS eval texts."""
    texts, eval_texts = set(), set()
    for pat in src.cfg["exclude_patterns"]:
        for f in src.list(pat):
            for t in src.columns(f, [src.cfg["text"]])[src.cfg["text"]]:
                texts.add(normalize(t))
                texts.update(normalize(s) for s in split_sentences(fix_twi(t)))
    for f in list(src.cfg["exclude_files"]) + list(extra_files or []):
        lines = Path(f).read_text(encoding="utf-8").splitlines()
        if lines and lines[0].startswith("id\t"):
            lines = [ln.split("\t", 1)[1] for ln in lines[1:] if "\t" in ln]
        for ln in lines:
            if ln.strip():
                eval_texts.add(normalize(ln))
                texts.update(normalize(s) for s in split_sentences(ln))
    texts.discard("")
    eval_texts.discard("")
    return {"texts": texts, "eval_texts": eval_texts}


def excluded(text: str, lang: str, ex: dict) -> bool:
    n = normalize(text)
    if n in ex["texts"] or any(normalize(s) in ex["texts"] for s in split_sentences(clean_source_text(text, lang))):
        return True
    return any(e in n for e in ex["eval_texts"] if len(e) >= 20)


def build_plan(args, d: dict) -> dict:
    src = Source(d["source_name"], args.stream_source)
    cfg = src.cfg
    ex = load_exclusions(src, args.exclude_file)
    items, counts = [], {"rows": 0, "empty": 0, "excluded": 0, "too_long_text": 0}
    files = src.files()[: args.max_source_files or None]
    for fi, f in enumerate(files):
        cols = src.columns(f, [cfg["text"], cfg["id"], cfg["speaker"], cfg["gender"]])
        for r, text in enumerate(cols[cfg["text"]]):
            counts["rows"] += 1
            t = clean_source_text(text or "", d["src"])
            if not t:
                counts["empty"] += 1
            elif len(t) > args.max_text_chars:
                counts["too_long_text"] += 1
            elif excluded(t, d["src"], ex):
                counts["excluded"] += 1
            else:
                rid = cols[cfg["id"]][r] if cfg["id"] in cols else f"{fi}-{r}"
                items.append({"id": safe_id(rid), "file": f, "row": r})
        log.info(f"[plan] {f}: {counts}")
    src.close()
    order = np.random.default_rng(args.seed).permutation(len(items))
    items = [items[i] for i in order]
    if args.limit:
        items = items[: args.limit]
    shards = [items[k:k + args.shard_size] for k in range(0, len(items), args.shard_size)]
    return {"schema_version": SCHEMA_VERSION, "direction": args.direction, "source": d["source_name"],
            "source_repo": cfg["repo"], "source_split": cfg["split"], "source_license": cfg["license"],
            "seed": args.seed, "shard_size": args.shard_size, "n_items": len(items), "n_shards": len(shards),
            "counts": counts, "n_exclusion_texts": len(ex["texts"]), "n_eval_texts": len(ex["eval_texts"]),
            "created_utc": utc(), "shards": shards}


# =========================================================================== IO / Drive
def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl_atomic(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(json_safe(r), ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def copy_atomic(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class DriveSync:
    """Copies finished files to Drive (or any mounted folder). push() is called after each
    shard; a timer thread mirrors the whole folder (logs included) every `every_min` minutes."""

    SKIP = ("work/", ".tmp")

    def __init__(self, out: Path, drive: Path | None, every_min: float):
        self.out, self.drive, self.every = out, drive, every_min * 60
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.thread = None
        self.last_backup = None

    def push(self, paths):
        if not self.drive:
            return
        with self.lock:
            for p in paths:
                p = Path(p)
                for attempt in range(3):
                    try:
                        copy_atomic(p, self.drive / p.relative_to(self.out))
                        break
                    except OSError as e:
                        log.warning(f"[drive] push {p.name} failed ({e}); retry {attempt + 1}/3")
                        time.sleep(5)

    def backup_all(self) -> int:
        if not self.drive:
            return 0
        n = 0
        with self.lock:
            # plan/manifest last, so a backup cut short never lists a shard whose files are not on Drive yet
            for p in sorted(self.out.rglob("*"), key=lambda q: (q.name in ("manifest.json", "plan.json"), str(q))):
                rel = p.relative_to(self.out).as_posix()
                if not p.is_file() or any(s in rel for s in self.SKIP):
                    continue
                q = self.drive / rel
                try:
                    if q.exists() and q.stat().st_size == p.stat().st_size and q.stat().st_mtime >= p.stat().st_mtime:
                        continue
                    copy_atomic(p, q)
                    n += 1
                except OSError as e:
                    log.warning(f"[drive] backup {rel} failed: {e}")
        self.last_backup = utc()
        return n

    def restore(self):
        """Bring plan, manifest and shard records back from Drive when Drive is ahead (new VM)."""
        if not self.drive or not (self.drive / "manifest.json").exists():
            return False
        dm, lm = read_json(self.drive / "manifest.json"), read_json(self.out / "manifest.json")
        done = lambda m: sum(1 for s in (m or {}).get("shards", {}).values() if s.get("status") == "done")  # noqa: E731
        if lm and done(lm) >= done(dm):
            return False
        for rel in ["plan.json", "manifest.json"] + [p.relative_to(self.drive).as_posix()
                                                    for p in (self.drive / "records").glob("*.jsonl")]:
            if (self.drive / rel).exists():
                copy_atomic(self.drive / rel, self.out / rel)
        log.info(f"[drive] restored plan/manifest/records from {self.drive} ({done(dm)} shards done)")
        return True

    def start(self):
        if not self.drive or self.every <= 0:
            return

        def loop():
            while not self.stop_evt.wait(self.every):
                n = self.backup_all()
                log.info(f"[drive] 30-min backup: {n} files copied to {self.drive}")
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        n = self.backup_all()
        if self.drive:
            log.info(f"[drive] final backup: {n} files copied")


def setup_logging(out: Path, tag: str) -> Path:
    (out / "logs").mkdir(parents=True, exist_ok=True)
    path = out / "logs" / f"{tag}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return path


# =========================================================================== pipeline
class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, key):
        timer = self

        class _T:
            def __enter__(self):
                _sync_cuda()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                _sync_cuda()
                timer.t[key] = timer.t.get(key, 0.0) + time.perf_counter() - self.t0
        return _T()


def _sync_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class Models:
    """Loads each model once and keeps it (GPU), or frees it after each stage (--low-mem, CPU)."""

    def __init__(self, args, d, timer: Timer):
        self.args, self.d, self.timer, self.cache = args, d, timer, {}

    def get(self, key, factory):
        if key not in self.cache:
            with self.timer("load_models"):
                log.info(f"[models] loading {key}")
                self.cache[key] = factory()
        return self.cache[key]

    def release(self):
        if self.args.low_mem:
            self.cache.clear()
            free_memory()

    def mt(self):
        a = self.args
        return self.get(("mt", a.mt_model), lambda: Translator(a.mt_model, a.device, a.mt_batch_size, a.num_beams,
                                                               max_new_tokens=a.mt_max_new_tokens))

    def bt(self):
        a = self.args
        p = a.bt_model or a.mt_model
        return self.get(("mt", p), lambda: Translator(p, a.device, a.mt_batch_size, a.num_beams,
                                                      max_new_tokens=a.mt_max_new_tokens))

    def ctc(self, lang):
        a = self.args
        if lang == "tw":
            k = ("ctc", a.tw_ctc_model, a.tw_ctc_adapter, a.tw_ctc_lora, a.tw_ctc_adapter_dir)
            return self.get(k, lambda: CTCModel(a.tw_ctc_model, a.device, a.tw_ctc_adapter or None, a.tw_ctc_lora,
                                                a.tw_ctc_adapter_dir))
        return self.get(("ctc", a.en_ctc_model), lambda: CTCModel(a.en_ctc_model, a.device))

    def asr(self):
        a = self.args
        if a.asr_model:
            return self.get(("whisper", a.asr_model), lambda: WhisperASR(a.asr_model, a.device, self.d["tgt"]))
        return None

    def tts(self):
        a = self.args
        return self.get(("tts", a.tts), lambda: make_tts(a, self.d))


def make_tts(a, d):
    if a.tts == "kokoro":
        return KokoroTTS(a.device, a.kokoro_repo, a.speed)
    if a.tts == "mms":
        return MmsVitsTTS(a.device, a.mms_tts_model or ("facebook/mms-tts-aka" if d["tgt"] == "tw" else "facebook/mms-tts-eng"))
    if a.tts == "f5":
        voices = f5_voices(a, d)
        return F5TTS(a.device, a.f5_ckpt or "", a.f5_vocab or "", voices, a.tts_batch_size, a.nfe, a.speed,
                     a.tts_max_chars, twi=d["tgt"] == "tw")
    raise SystemExit(f"unknown --tts {a.tts}")


def f5_voices(a, d) -> dict:
    if a.voice_file:
        return {v["name"]: v for v in json.loads(Path(a.voice_file).read_text(encoding="utf-8"))}
    if a.ref_wav:
        if not a.ref_text:
            raise SystemExit("--ref-wav needs --ref-text (the exact transcript of the clip)")
        txt = Path(a.ref_text).read_text(encoding="utf-8").strip() if os.path.exists(a.ref_text) else a.ref_text
        return {Path(a.ref_wav).stem: {"ref_wav": a.ref_wav, "ref_text": txt}}
    if d["tgt"] == "tw":
        raise SystemExit("en2tw with F5 needs --ref-wav/--ref-text or --voice-file for the Twi voice")
    from phase0_checks import f5_bundled_en_ref
    return {"f5_basic_en": {"ref_wav": f5_bundled_en_ref(), "ref_text": F5_EN_REF_TEXT}}


def voice_list(a, d) -> list[str]:
    if a.tts == "kokoro":
        return a.voices or DEFAULT_KOKORO_VOICES
    if a.tts == "f5":
        return sorted(f5_voices(a, d))
    return ["default"]


def load_items(src: Source, items: list[dict], store_sr: int, lang: str, timer: Timer):
    """Fetch audio + text for planned items; returns records with wav16 (ASR) and wav_store."""
    cfg = src.cfg
    by_file = {}
    for it in items:
        by_file.setdefault(it["file"], []).append(it)
    out = []
    with timer("load_audio"):
        for f, its in by_file.items():
            rows = src.rows(f, [it["row"] for it in its], [cfg["text"], cfg["id"], cfg["speaker"], cfg["gender"], "audio"])
            for it in its:
                r = rows[it["row"]]
                rec = {"item": it, "row": r, "text": clean_source_text(r.get(cfg["text"]) or "", lang)}
                try:
                    wav, sr = decode_audio_bytes(r["audio"])
                    rec["wav16"] = resample(wav, sr, ASR_SR)
                    rec["wav_store"] = resample(wav, sr, store_sr)
                    rec["sr_native"] = sr
                    rec["dur"] = len(wav) / sr
                except Exception as e:
                    rec["error"] = f"decode: {e!r}"[:300]
                out.append(rec)
    return out


def write_flac(path: Path, wav: np.ndarray, sr: int):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(np.asarray(wav, np.float32), -1, 1), sr, format="FLAC", subtype="PCM_16")


def process_items(args, d, src: Source, items: list[dict], models: Models, timer: Timer, work: Path,
                  shard_id: str) -> list[dict]:
    """Run one batch of planned items through every stage; returns pair records and writes
    the audio into `work`."""
    cfg = src.cfg
    loaded = load_items(src, items, args.store_sr, d["src"], timer)
    voices = voice_list(args, d)
    for rec in loaded:
        if "error" not in rec and not (args.min_src_sec <= rec["dur"] <= args.max_src_sec):
            rec["error"] = "skipped_duration"
    ok = [r for r in loaded if "error" not in r]

    # 1. MT and back-translation (once per source item)
    if ok:
        with timer("mt"):
            hyps = models.mt().translate([r["text"] for r in ok], args.src_code, args.tgt_code)
        for r, h in zip(ok, hyps):
            r["mt"] = h
        with timer("bt"):
            bts = models.bt().translate([r["mt"] for r in ok], args.tgt_code, args.src_code) if args.min_bt_chrf is not None \
                else [None] * len(ok)
        for r, b in zip(ok, bts):
            r["bt"] = b
        models.release()

    # 2. pairs = (item, voice); TTS
    pairs = []
    for r in loaded:
        gender = (r["row"].get(cfg["gender"]) if cfg["gender"] else None)
        vs = pick_voices(r["item"]["id"], gender, voices, args.tts, args.voices_per_item, args.match_gender) \
            if "error" not in r else [None]
        for v in vs:
            pairs.append({"r": r, "voice": v})
    for p in pairs:
        if "error" not in p["r"]:
            bad = translation_problem(p["r"]["text"], p["r"].get("mt"), args.max_mt_len_ratio, args.min_mt_latin)
            if bad:
                p["error"] = bad
    live = [p for p in pairs if "error" not in p["r"] and "error" not in p]
    if live:
        tts = models.tts()
        with timer("tts"):
            bs = max(1, args.tts_batch_size if args.tts == "f5" else 64)
            for k in range(0, len(live), bs * 8):
                grp = live[k:k + bs * 8]
                try:
                    waves = tts.synth([p["r"]["mt"] for p in grp], [p["voice"] for p in grp])
                except Exception as e:
                    if is_oom(e):
                        raise
                    log.warning(f"[tts] batch failed ({e!r}); retrying one by one")
                    waves = []
                    for p in grp:
                        try:
                            waves += tts.synth([p["r"]["mt"]], [p["voice"]])
                        except Exception as e1:
                            if is_oom(e1):
                                raise
                            p["error"] = f"tts: {e1!r}"[:300]
                            waves.append(None)
                for p, w in zip(grp, waves):
                    if w is not None and len(w):
                        p["tgt_store"] = resample(w, tts.sr, args.store_sr)
                        p["tgt16"] = resample(w, tts.sr, ASR_SR)
                        p["tgt_dur"] = len(w) / tts.sr
                    elif "error" not in p:
                        p["error"] = "tts_empty"
        tts_name, tts_engine = tts.model_name(), tts.engine
        models.release()
    else:
        tts_name, tts_engine = None, args.tts
    live = [p for p in live if "error" not in p]

    # 3. target ASR + target alignment (one CTC pass), then source alignment
    if live:
        ctc_t = models.ctc(d["tgt"])
        with timer("asr_align_target"):
            for p in live:
                lp = ctc_t.logprobs(p["tgt16"])
                p["asr"] = ctc_t.transcribe_lp(lp)
                p["align_t"] = ctc_t.align_lp(lp, p["r"]["mt"], p["tgt_dur"])
        asr_name = ctc_t.name()
        if args.asr_model:
            models.release()
            asr = models.asr()
            with timer("asr_whisper"):
                for p, t in zip(live, asr.transcribe([p["tgt16"] for p in live])):
                    p["asr"] = t
            asr_name = args.asr_model
        models.release()
        ctc_s = models.ctc(d["src"])
        with timer("align_source"):
            for r in {id(p["r"]): p["r"] for p in live}.values():
                r["align_s"] = ctc_s.align_lp(ctc_s.logprobs(r["wav16"]), r["text"], r["dur"])
        models.release()
    else:
        asr_name = None

    # 4. records + audio
    cut = cutoffs(args)
    records = []
    with timer("write"):
        for p in pairs:
            r, it = p["r"], p["r"]["item"]
            pid = safe_id(f"{it['id']}__{p['voice'] or 'none'}")
            src_member = f"{safe_id(it['id'])}.src.flac"
            tgt_member = f"{pid}.tgt.flac"
            status = r.get("error") or p.get("error") or "ok"
            row = r["row"]
            rec = {
                "pair_id": pid, "direction": args.direction, "shard": shard_id, "status": status,
                "source": {"dataset": cfg["repo"], "split": cfg["split"], "file": it["file"], "row": it["row"],
                           "orig_id": row.get(cfg["id"]), "speaker_id": row.get(cfg["speaker"]),
                           "gender": row.get(cfg["gender"]) if cfg["gender"] else None, "lang": d["src"],
                           "text": r["text"],
                           "audio": src_member if status == "ok" and not args.no_source_audio else None,
                           "sr": args.store_sr, "dur": round(r["dur"], 3) if "dur" in r else None,
                           "license": cfg["license"]},
                "target": {"lang": d["tgt"], "text": r.get("mt"), "audio": tgt_member if status == "ok" else None,
                           "sr": args.store_sr, "dur": round(p["tgt_dur"], 3) if "tgt_dur" in p else None,
                           "tts": {"engine": tts_engine, "model": tts_name, "voice": p["voice"]}},
                "mt": {"model": args.mt_model, "bt_model": args.bt_model or args.mt_model, "src_code": args.src_code,
                       "tgt_code": args.tgt_code, "bt_text": r.get("bt")},
                "align": {"source": r.get("align_s"), "target": p.get("align_t")},
                "filter": {"asr_model": asr_name, "asr_text": p.get("asr"),
                           "cer": round(cer(r["mt"], p["asr"]), 4) if p.get("asr") is not None else None,
                           "bt_chrf": round(chrf(r["bt"], r["text"]), 2) if r.get("bt") else None,
                           "dur_ratio": round(p["tgt_dur"] / r["dur"], 3) if "tgt_dur" in p and r.get("dur") else None,
                           "len_ratio": round(len(r["mt"]) / len(r["text"]), 3) if r.get("mt") and r["text"] else None},
            }
            rec["keep"], rec["reject_reasons"] = decide_keep(rec, cut)
            if status == "ok":
                if not args.no_source_audio and not (work / src_member).exists():
                    write_flac(work / src_member, r["wav_store"], args.store_sr)
                if rec["keep"] or not args.drop_rejected_audio:
                    write_flac(work / tgt_member, p["tgt_store"], args.store_sr)
                else:
                    rec["target"]["audio"] = None
            records.append(rec)
    return records


def cutoffs(args) -> dict:
    return {"max_cer": args.max_cer, "min_bt_chrf": args.min_bt_chrf, "min_dur_ratio": args.min_dur_ratio,
            "max_dur_ratio": args.max_dur_ratio, "min_align_coverage": args.min_align_coverage,
            "require_align": not args.no_require_align}


def finish_shard(out: Path, work: Path, shard_id: str, records: list[dict]) -> dict:
    tar_path = out / "shards" / f"{shard_id}.tar"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for f in sorted(work.iterdir()):
            tf.add(f, arcname=f"{shard_id}/{f.name}")
    os.replace(tmp, tar_path)
    rec_path = out / "records" / f"{shard_id}.jsonl"
    write_jsonl_atomic(rec_path, records)
    shutil.rmtree(work, ignore_errors=True)
    return {"tar": tar_path, "records": rec_path, "sha256": sha256(tar_path), "bytes": tar_path.stat().st_size}


def shard_is_done(entry: dict | None, out: Path, drive: Path | None) -> bool:
    if not entry or entry.get("status") != "done":
        return False
    for root in [out] + ([drive] if drive else []):
        t, r = root / entry["tar"], root / entry["records"]
        if t.exists() and t.stat().st_size == entry["bytes"] and r.exists():
            return True
    return False


def summarize(records: list[dict]) -> dict:
    n = len(records)
    ok = [r for r in records if r["status"] == "ok"]
    kept = [r for r in records if r["keep"]]
    reasons = {}
    for r in records:
        for x in r["reject_reasons"]:
            reasons[x] = reasons.get(x, 0) + 1
    med = lambda xs: round(float(np.median(xs)), 4) if xs else None  # noqa: E731
    return {"pairs": n, "ok": len(ok), "kept": len(kept),
            "src_hours": round(sum({(r["source"]["file"], r["source"]["row"]): r["source"]["dur"] or 0 for r in ok}.values()) / 3600, 4),
            "tgt_hours_kept": round(sum(r["target"]["dur"] or 0 for r in kept) / 3600, 4),
            "median_cer": med([r["filter"]["cer"] for r in ok if r["filter"]["cer"] is not None]),
            "median_bt_chrf": med([r["filter"]["bt_chrf"] for r in ok if r["filter"]["bt_chrf"] is not None]),
            "reject_reasons": reasons}


def direction_cfg(args) -> dict:
    d = dict(DIRECTIONS[args.direction])
    d["source_name"] = args.source or d["source"]
    if SOURCES[d["source_name"]]["lang"] != d["src"]:
        raise SystemExit(f"--source {d['source_name']} is not {d['src']} speech")
    args.src_code = args.src_code or d["src_code"]
    args.tgt_code = args.tgt_code or d["tgt_code"]
    args.tts = args.tts or d["tts"]
    args.max_cer = d["max_cer"] if args.max_cer is None else args.max_cer
    return d


def get_plan(args, d, out: Path, sync: DriveSync) -> dict:
    plan = read_json(out / "plan.json")
    if plan:
        if plan["direction"] != args.direction:
            raise SystemExit(f"{out}/plan.json is for {plan['direction']}, not {args.direction}")
        return plan
    plan = build_plan(args, d)
    write_json_atomic(out / "plan.json", plan)
    sync.push([out / "plan.json"])
    log.info(f"[plan] {plan['n_items']} items in {plan['n_shards']} shards of {plan['shard_size']}; "
             f"excluded {plan['counts']['excluded']} rows that match the test split / eval texts")
    return plan


def run_config(args) -> dict:
    keys = ["direction", "source", "max_source_files", "mt_model", "bt_model", "src_code", "tgt_code", "num_beams", "tts", "voices",
            "voice_file", "ref_wav", "ref_text", "f5_ckpt", "f5_vocab", "nfe", "speed", "voices_per_item",
            "match_gender", "en_ctc_model", "tw_ctc_model", "tw_ctc_adapter", "tw_ctc_lora", "tw_ctc_adapter_dir", "asr_model", "kokoro_repo",
            "mms_tts_model", "store_sr", "min_src_sec", "max_src_sec", "max_mt_len_ratio", "min_mt_latin"]
    return {k: getattr(args, k) for k in keys}


def cmd_run(args):
    d = direction_cfg(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drive = Path(args.drive_dir) if args.drive_dir else None
    sync = DriveSync(out, drive, args.backup_min)
    logp = setup_logging(out, "probe" if args.probe else "run")
    sync.restore()
    plan = get_plan(args, d, out, sync)
    gpu = gpu_name()
    rate = cu_rate_for(gpu, args.cu_rate)
    log.info(f"[run] {args.direction} on {gpu} ({rate} CU/h); out {out}; drive {drive}; log {logp}")
    src = Source(plan["source"], args.stream_source)
    timer = Timer()
    models = Models(args, d, timer)
    if args.probe:
        return run_probe(args, d, plan, src, models, timer, out, gpu, rate, sync)

    man = read_json(out / "manifest.json") or {
        "schema_version": SCHEMA_VERSION, "direction": args.direction, "created_utc": utc(), "plan_n_items":
        plan["n_items"], "plan_n_shards": plan["n_shards"], "source_license": plan["source_license"], "shards": {},
        "sessions": []}
    man["config"] = run_config(args)
    man["cutoffs"] = cutoffs(args)
    session = {"started_utc": utc(), "gpu": gpu, "cu_rate": rate, "shards_done": 0, "secs": 0.0, "log": logp.name}
    man["sessions"].append(session)
    sync.start()
    t_start = time.time()
    done_now = 0
    try:
        for si, items in enumerate(plan["shards"]):
            sid = f"{args.direction}-{si:05d}"
            if shard_is_done(man["shards"].get(sid), out, drive):
                continue
            elapsed = time.time() - t_start
            avg = session["secs"] / done_now if done_now else 0
            if args.max_shards and done_now >= args.max_shards:
                log.info(f"[run] --max-shards {args.max_shards} reached")
                break
            if args.deadline_min and (elapsed + avg) / 60 > args.deadline_min:
                log.info(f"[run] stopping: next shard would pass --deadline-min {args.deadline_min}")
                break
            if args.cu_cap and rate and (elapsed + avg) / 3600 * rate > args.cu_cap:
                log.info(f"[run] stopping: next shard would pass --cu-cap {args.cu_cap} CU")
                break
            work = out / "work" / sid
            shutil.rmtree(work, ignore_errors=True)  # a half-done shard from a killed session
            work.mkdir(parents=True)
            t0 = time.time()
            man["shards"][sid] = {"status": "running", "started_utc": utc()}
            log.info(f"[shard {sid}] {len(items)} items")
            records = process_items(args, d, src, items, models, timer, work, sid)
            fin = finish_shard(out, work, sid, records)
            secs = time.time() - t0
            stats = summarize(records)
            man["shards"][sid] = {"status": "done", "tar": fin["tar"].relative_to(out).as_posix(),
                                  "records": fin["records"].relative_to(out).as_posix(), "sha256": fin["sha256"],
                                  "bytes": fin["bytes"], "secs": round(secs, 1), "finished_utc": utc(), "gpu": gpu,
                                  **stats}
            done_now += 1
            session.update(shards_done=done_now, secs=round(session["secs"] + secs, 1),
                           est_cu=round((time.time() - t_start) / 3600 * rate, 2), stage_secs=
                           {k: round(v, 1) for k, v in timer.t.items()})
            man["totals"] = totals(man)
            write_json_atomic(out / "manifest.json", man)
            if not args.no_shard_push:
                sync.push([fin["tar"], fin["records"], out / "manifest.json", logp])
            log.info(f"[shard {sid}] done in {secs:.0f}s ({secs / max(1, stats['ok']):.3f} s/pair): "
                     f"{stats['kept']}/{stats['pairs']} kept, "
                     f"median CER {stats['median_cer']}, median BT chrF {stats['median_bt_chrf']}; "
                     f"session {session['est_cu']} CU")
    finally:
        man["shards"] = {k: v for k, v in man["shards"].items() if v.get("status") == "done"}
        man["totals"] = totals(man)
        session["ended_utc"] = utc()
        write_json_atomic(out / "manifest.json", man)
        sync.stop()
        src.close()
    left = sum(1 for si in range(plan["n_shards"]) if f"{args.direction}-{si:05d}" not in man["shards"])
    log.info(f"[run] {done_now} shards this session; {left} of {plan['n_shards']} left; totals {man['totals']}")
    return 0


def totals(man) -> dict:
    sh = [s for s in man["shards"].values() if s.get("status") == "done"]
    t = {k: sum(s.get(k, 0) or 0 for s in sh) for k in ("pairs", "ok", "kept", "bytes", "secs")}
    t["tgt_hours_kept"] = round(sum(s.get("tgt_hours_kept", 0) for s in sh), 3)
    t["shards_done"] = len(sh)
    return t


def run_probe(args, d, plan, src, models, timer, out, gpu, rate, sync):
    items = [it for sh in plan["shards"] for it in sh][: args.probe]
    pdir = out / f"probe-{args.probe}"
    work = pdir / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t0 = time.time()
    # model loading is timed separately (stage "load_models") and left out of the per-pair numbers
    records = process_items(args, d, src, items, models, timer, work, "probe")
    wall = time.time() - t0
    stage = {k: round(v, 2) for k, v in timer.t.items()}
    compute = sum(v for k, v in timer.t.items() if k != "load_models")
    n_items = len(items)
    stats = summarize(records)
    n_pairs = max(1, stats["ok"])
    sec_pair = compute / n_pairs
    kept_rate = stats["kept"] / n_pairs if n_pairs else 0
    rep = {"direction": args.direction, "gpu": gpu, "cu_rate_this_gpu": rate, "items": n_items, "pairs_ok": stats["ok"],
           "pairs_kept": stats["kept"], "wall_secs": round(wall, 1), "stage_secs": stage,
           "sec_per_sentence": round(compute / max(1, n_items), 3), "sec_per_pair": round(sec_pair, 3),
           "projection_per_10k_pairs": project_cu(sec_pair),
           "projection_per_10k_kept_pairs": project_cu(sec_pair / kept_rate) if kept_rate else None,
           "note": ("Projection uses this GPU's per-pair time for both rates; a CPU or other-GPU probe "
                    "does not transfer. Model loading is excluded (stage 'load_models')."),
           "config": run_config(args), "cutoffs": cutoffs(args), "summary": stats, "finished_utc": utc()}
    write_json_atomic(pdir / "probe.json", rep)
    write_jsonl_atomic(pdir / "records.jsonl", records)
    sync.push([pdir / "probe.json", pdir / "records.jsonl"])
    sync.stop()
    log.info(f"[probe] {n_items} sentences, {stats['ok']} pairs ok, {stats['kept']} kept; "
             f"{rep['sec_per_sentence']} s/sentence, {rep['sec_per_pair']} s/pair (excl. {stage.get('load_models', 0)} s loading)")
    log.info(f"[probe] per 10k pairs: {rep['projection_per_10k_pairs']}; per 10k kept: {rep['projection_per_10k_kept_pairs']}")
    log.info(f"[probe] stages: {stage}")
    return 0


def cmd_plan(args):
    d = direction_cfg(args)
    out = Path(args.out)
    setup_logging(out, "plan")
    plan = get_plan(args, d, out, DriveSync(out, Path(args.drive_dir) if args.drive_dir else None, 0))
    print(json.dumps({k: v for k, v in plan.items() if k != "shards"}, indent=2))


def cmd_export(args):
    out = Path(args.out)
    man = read_json(out / "manifest.json")
    if not man:
        raise SystemExit(f"no manifest.json in {out}")
    cut = {**man.get("cutoffs", {})}
    for k in ("max_cer", "min_bt_chrf", "min_dur_ratio", "max_dur_ratio", "min_align_coverage"):
        v = getattr(args, k, None)
        if v is not None:
            cut[k] = v
    recs = []
    for sid in sorted(man["shards"]):
        for line in (out / man["shards"][sid]["records"]).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["keep"], r["reject_reasons"] = decide_keep(r, cut)
            if r["keep"] and not r["target"]["audio"]:
                r["keep"], r["reject_reasons"] = False, ["audio_dropped"]
            recs.append(r)
    sfx = f"_{args.name}" if args.name else ""
    write_jsonl_atomic(out / f"pairs{sfx}.jsonl", [r for r in recs if r["keep"] or args.all])
    s = summarize(recs) | {"cutoffs": cut, "name": args.name or None}
    write_json_atomic(out / f"export_summary{sfx}.json", s)
    print(json.dumps(s, indent=2))


# --------------------------------------------------------------------------- TTS bench
BENCH_TEXTS = [
    "The market opens early on Saturday, so we should leave before six.",
    "My grandmother told me that story when I was a small child.",
    "Please call me when you reach the station, and I will come for you.",
    "The rain was so heavy that the road to the village was closed for two days.",
    "He bought three tubers of yam and a bunch of plantain for the family.",
    "Teachers say the new school building will be ready next month.",
    "Can you tell me where the nearest hospital is?",
    "We thank everyone who came to support us during the funeral.",
]


def cmd_tts_bench(args):
    out = Path(args.out)
    setup_logging(out, "tts-bench")
    texts = (Path(args.text_file).read_text(encoding="utf-8").splitlines() if args.text_file else BENCH_TEXTS)
    texts = [t for t in texts if t.strip()][: args.n]
    gpu = gpu_name()
    ctc = CTCModel(args.en_ctc_model, args.device)
    rows = []
    for engine in args.engines:
        a = argparse.Namespace(**vars(args))
        a.tts = engine
        d = {"tgt": "en", "src": "tw"}
        tts = make_tts(a, d)
        voices = (args.voices or DEFAULT_KOKORO_VOICES) if engine == "kokoro" else voice_list(a, d)
        tts.synth(texts[:1], voices[:1])  # warm-up
        for v in voices:
            _sync_cuda()
            t0 = time.perf_counter()
            waves = tts.synth(texts, [v] * len(texts))
            _sync_cuda()
            secs = time.perf_counter() - t0
            audio = sum(len(w) for w in waves) / tts.sr
            cers = [cer(t, ctc.transcribe_lp(ctc.logprobs(resample(w, tts.sr, ASR_SR)))) for t, w in zip(texts, waves)]
            rows.append({"engine": engine, "model": tts.model_name(), "voice": v, "sentences": len(texts),
                         "sec_per_sentence": round(secs / len(texts), 4), "rtf": round(secs / max(audio, 1e-6), 4),
                         "audio_secs": round(audio, 1), "mean_cer": round(float(np.mean(cers)), 4),
                         **project_cu(secs / len(texts))})
            log.info(f"[tts-bench] {rows[-1]}")
            if args.save_audio:
                for i, w in enumerate(waves[:2]):
                    write_flac(out / "samples" / f"{engine}_{v}_{i}.flac", w, tts.sr)
        del tts
        free_memory()
    rep = {"gpu": gpu, "asr": args.en_ctc_model, "rows": rows, "finished_utc": utc(),
           "note": "TTS-only throughput; the full pipeline adds MT, ASR and alignment (see run --probe)."}
    write_json_atomic(out / "tts_bench.json", rep)
    lines = ["| engine | voice | s/sentence | RTF | mean CER | A100 CU/10k | L4 CU/10k |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['engine']} | {r['voice']} | {r['sec_per_sentence']} | {r['rtf']} | {r['mean_cer']} | "
              f"{r['A100_cu_per_10k']} | {r['L4_cu_per_10k']} |" for r in rows]
    (out / "tts_bench.md").write_text(f"GPU: {gpu}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# =========================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--out", required=True, help="local output folder (e.g. /content/synth/tw2en)")
        sp.add_argument("--device", default="auto")

    def pipeline_args(sp):
        common(sp)
        sp.add_argument("--direction", choices=sorted(DIRECTIONS), required=True)
        sp.add_argument("--source", choices=sorted(SOURCES), help="source speech preset (default per direction)")
        sp.add_argument("--stream-source", action="store_true",
                        help="read parquet over HTTP range requests instead of downloading whole files")
        sp.add_argument("--exclude-file", action="append", default=[],
                        help="extra text file(s) (one text per line, or id<TAB>text with header) to keep out")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--limit", type=int, default=0, help="use only the first N planned items (0 = all)")
        sp.add_argument("--shard-size", type=int, default=200)
        sp.add_argument("--max-text-chars", type=int, default=600)
        sp.add_argument("--max-source-files", type=int, default=0, help="plan from the first N parquet files only")
        g = sp.add_argument_group("translation")
        g.add_argument("--mt-model", default=DEFAULTS["mt_model"], help="HF id or local path (stage-2 fine-tune)")
        g.add_argument("--bt-model", help="back-translation model (default: --mt-model)")
        g.add_argument("--src-code", help="NLLB source code (default aka_Latn / eng_Latn)")
        g.add_argument("--tgt-code")
        g.add_argument("--num-beams", type=int, default=4)
        g.add_argument("--mt-batch-size", type=int, default=32)
        g.add_argument("--mt-max-new-tokens", type=int, default=256)
        g = sp.add_argument_group("speech synthesis")
        g.add_argument("--tts", choices=["kokoro", "f5", "mms"], help="default kokoro (tw2en) / f5 (en2tw)")
        g.add_argument("--voices", nargs="+", help=f"Kokoro voices (default {' '.join(DEFAULT_KOKORO_VOICES)})")
        g.add_argument("--voice-file", help='F5 voices JSON: [{"name","ref_wav","ref_text"}]')
        g.add_argument("--ref-wav", help="F5 reference clip (e.g. the Twi voice's ref.wav)")
        g.add_argument("--ref-text", help="F5 reference transcript, or a path to ref.txt")
        g.add_argument("--f5-ckpt", help="F5 checkpoint (.pt/.safetensors); empty = pretrained F5TTS_v1_Base")
        g.add_argument("--f5-vocab", help="vocab.txt for --f5-ckpt (the Twi voice's extended vocab)")
        g.add_argument("--nfe", type=int, default=32)
        g.add_argument("--speed", type=float, default=1.0)
        g.add_argument("--tts-batch-size", type=int, default=1,
                       help="F5 batch size (split on OOM). Default 1: on L4, bucketed B=1 had the best RTF "
                            "(0.226 vs 0.375 at B=16, results/phase0_gaps_2026-12-18/f5); try 4-8 in an A100 probe")
        g.add_argument("--tts-max-chars", type=int, default=135, help="F5 text chunk size")
        g.add_argument("--voices-per-item", type=int, default=1, help="target renditions per source item")
        g.add_argument("--match-gender", action="store_true", help="pick voices of the source speaker's gender")
        g.add_argument("--kokoro-repo", default=DEFAULTS["kokoro_repo"])
        g.add_argument("--mms-tts-model", help="--tts mms checkpoint (CPU smoke test)")
        g.add_argument("--store-sr", type=int, default=24_000)
        g = sp.add_argument_group("alignment / ASR")
        g.add_argument("--en-ctc-model", default=DEFAULTS["en_ctc"])
        g.add_argument("--tw-ctc-model", default=DEFAULTS["tw_ctc"], help="MMS or the stage-1 fine-tune path")
        g.add_argument("--tw-ctc-adapter", default=DEFAULTS["tw_ctc_adapter"], help="MMS adapter ('' for none)")
        g.add_argument("--tw-ctc-lora", help="PEFT LoRA folder merged into --tw-ctc-model")
        g.add_argument("--tw-ctc-adapter-dir",
                       help="stage-1 fine-tuned MMS adapter folder (adapter.aka_ft.safetensors + vocab.json)")
        g.add_argument("--asr-model", help="Whisper-style ASR for the target-side CER (default: target CTC model)")
        g = sp.add_argument_group("filters (all metrics are stored; `export` can re-apply new cutoffs)")
        g.add_argument("--max-cer", type=float, help="target ASR round-trip CER (default 0.10 en / 0.20 tw)")
        g.add_argument("--min-bt-chrf", type=float, default=35.0, help="back-translation chrF; set -1 to skip BT")
        g.add_argument("--min-dur-ratio", type=float, default=0.3)
        g.add_argument("--max-dur-ratio", type=float, default=3.0)
        g.add_argument("--min-align-coverage", type=float, default=0.8)
        g.add_argument("--no-require-align", action="store_true")
        g.add_argument("--max-mt-len-ratio", type=float, default=3.0,
                       help="reject (before TTS) translations longer than this x the source text; 0 = off")
        g.add_argument("--min-mt-latin", type=float, default=0.9,
                       help="reject (before TTS) translations with a smaller share of Latin letters; 0 = off")
        g.add_argument("--min-src-sec", type=float, default=0.5)
        g.add_argument("--max-src-sec", type=float, default=35.0)
        g.add_argument("--drop-rejected-audio", action="store_true")
        g.add_argument("--no-source-audio", action="store_true",
                       help="do not store source speech (it stays addressable by source.file/row in the dataset)")
        g = sp.add_argument_group("session control")
        g.add_argument("--drive-dir", help="Drive folder for per-shard copies, 30-min backups and resume")
        g.add_argument("--backup-min", type=float, default=30.0)
        g.add_argument("--no-shard-push", action="store_true",
                       help="copy finished shards to Drive only in the --backup-min backups, not after each shard")
        g.add_argument("--max-shards", type=int, default=0)
        g.add_argument("--deadline-min", type=float, default=0, help="start no shard that would end after this")
        g.add_argument("--cu-cap", type=float, default=0, help="stop before the session passes this many CU")
        g.add_argument("--cu-rate", type=float, help="CU/h override (default: A100 13.1, L4 2.73, else 0)")
        g.add_argument("--probe", type=int, default=0, help="time N items into <out>/probe-N, no shards")
        g.add_argument("--low-mem", action="store_true", help="free each model after its stage (CPU smoke)")

    sp = sub.add_parser("run", help="process shards (resumable)")
    pipeline_args(sp)
    sp = sub.add_parser("plan", help="write plan.json only")
    pipeline_args(sp)
    sp = sub.add_parser("export", help="merge shard records into pairs.jsonl, optionally with new cutoffs")
    sp.add_argument("--out", required=True)
    sp.add_argument("--all", action="store_true", help="include rejected pairs")
    sp.add_argument("--name", help="write pairs_<name>.jsonl / export_summary_<name>.json (e.g. kept_loose)")
    for k in ("max-cer", "min-bt-chrf", "min-dur-ratio", "max-dur-ratio", "min-align-coverage"):
        sp.add_argument(f"--{k}", type=float)
    sp = sub.add_parser("tts-bench", help="English TTS throughput + round-trip CER per engine/voice")
    common(sp)
    sp.add_argument("--engines", nargs="+", default=["kokoro", "f5"], choices=["kokoro", "f5", "mms"])
    sp.add_argument("--voices", nargs="+", help="Kokoro voices to compare")
    sp.add_argument("--voice-file", help="F5 English voices JSON (default: F5's bundled English reference)")
    sp.add_argument("--ref-wav")
    sp.add_argument("--ref-text")
    sp.add_argument("--f5-ckpt", default="")
    sp.add_argument("--f5-vocab", default="")
    sp.add_argument("--nfe", type=int, default=32)
    sp.add_argument("--speed", type=float, default=1.0)
    sp.add_argument("--tts-batch-size", type=int, default=1)
    sp.add_argument("--tts-max-chars", type=int, default=135)
    sp.add_argument("--kokoro-repo", default=DEFAULTS["kokoro_repo"])
    sp.add_argument("--mms-tts-model", default="facebook/mms-tts-eng")
    sp.add_argument("--en-ctc-model", default=DEFAULTS["en_ctc"])
    sp.add_argument("--text-file")
    sp.add_argument("--n", type=int, default=50)
    sp.add_argument("--save-audio", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "min_bt_chrf", None) is not None and args.min_bt_chrf < 0:
        args.min_bt_chrf = None
    try:
        return {"run": cmd_run, "plan": cmd_plan, "export": cmd_export, "tts-bench": cmd_tts_bench}[args.cmd](args) or 0
    except Exception:
        log.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    sys.exit(main())
