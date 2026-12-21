#!/usr/bin/env python
"""
train_tts_f5.py — fine-tune F5-TTS (v1 Base) into a natural Twi (or Ewe) voice.

Two steps:

  prepare  Audio/text folders (e.g. BibleTTS) and/or Hugging Face datasets
           (WAXAL TTS, WAXAL v1 ASR/aka, Loud Lounge, Twi Multi-Speaker; see HF_SOURCES)
           -> one F5 dataset (raw.arrow, duration.json, vocab.txt), a reference clip
           (ref.wav / ref.txt), sources.json and prep_stats.json.
  train    Fine-tune F5TTS_v1_Base (or warm-start via --init-ckpt) on that dataset,
           with optional probe mode (--probe-updates), CU/wall-clock caps (--cu-cap,
           --cu-per-hour, --max-minutes), atomic 30-minute Drive backups and --resume.

The pretrained F5 vocab already contains the open e/o and eng letters used in
Twi/Ewe. Any other character in your data (e.g. tone-marked vowels) is appended to the
vocab and the text embedding is grown to match, so no symbol is silently mapped to
"unknown".

Examples:
  python scripts/train_tts_f5.py prepare --name twi_stage3_r1 \\
      --source waxal_twi --source waxal_aka_asr --vocab-from v2/vocab.txt --grow-vocab
  python scripts/train_tts_f5.py train --name twi_stage3_r1 \\
      --init-ckpt v2/model_backup_a.pt --probe-updates 50 --cu-cap 40.0
  python scripts/train_tts_f5.py train --name twi_stage3_r1 \\
      --resume --init-ckpt v2/model_backup_a.pt --backup-dir Drive/checkpoints --cu-cap 40.0

Needs: pip install f5-tts   (and a CUDA GPU with ~24 GB for training)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter
from importlib.resources import files
from pathlib import Path

import numpy as np

# F5 never closes an epoch's progress bar, so from epoch 2 on tqdm draws the new one
# on the line below with a newline per redraw, flooding notebook output. Pin all bars
# to one line (read by tqdm at import, so set before anything imports it).
os.environ.setdefault("TQDM_POSITION", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from config import config  # noqa: E402

PRETRAINED_CKPT = "hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"
EMBED_KEY = "ema_model.transformer.text_embed.text_embed.weight"
MEL = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
           target_sample_rate=24000, mel_spec_type="vocos")
# Same architecture as F5TTS_v1_Base (f5_tts/train/finetune_cli.py).
DIT_CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
MODEL_DIR_F5 = Path(config.tts.f5_output_dir)

# WAXAL v1 ASR/aka parquet files ONLY (never v3, which moves 1,260 test rows into train,
# and never validation/test shards in training).
WAXAL_REPO = "google/WaxalNLP"
WAXAL_AKA_TRAIN_FILES = tuple(f"data/ASR/aka/aka-train-{i:05d}.parquet" for i in range(6))
WAXAL_AKA_TEST_FILE = "data/ASR/aka/aka-test-00000.parquet"
DEFAULT_EVAL_30_PATH = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_EVAL_220_PATH = REPO_ROOT / "scripts" / "synth_exclude" / "twi_tts_eval_220.tsv"


def pretrained_vocab_path() -> Path:
    # The Emilia vocab the pretrained model was trained with; shipped in the wheel.
    return Path(str(files("f5_tts").joinpath("infer/examples/vocab.txt")))


def read_vocab(path: Path) -> list[str]:
    # One symbol per line; F5 reads line[:-1], so index 0 must be the space.
    with open(path, encoding="utf-8") as f:
        return [line[:-1] for line in f]


# Look-alikes typed in place of the Twi/Ewe letters (seen in the HF transcripts), and
# curly quotes; mapped so each sound has one symbol, matching what users will type.
LOOKALIKES = str.maketrans({
    "ε": "ɛ", "Ε": "Ɛ", "ϵ": "ɛ", "є": "ɛ", "ℇ": "Ɛ", "ԑ": "ɛ", "Ԑ": "Ɛ",  # epsilon / U+2107 -> open e
    "ͻ": "ɔ", "ↄ": "ɔ", "Ↄ": "Ɔ", "ᴐ": "ɔ",                                # reversed c / small-cap o -> open o
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "ʼ": "'",  # modifier apostrophe (n'ani etc. in the eBible Twi text)
})


def normalize(text: str) -> str:
    # NFC so "e" + combining accent and the precomposed letter are the same symbol.
    return " ".join(unicodedata.normalize("NFC", text or "").translate(LOOKALIKES).split())


def is_latin_text(text: str) -> bool:
    """False if any letter is from a non-Latin script (e.g. stray Devanagari in a
    transcript): such lines are mis-transcribed and only teach the model noise."""
    return all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in text)


_EN_COMMON = set("the and to you is that it of i in we for so what this my be are was have but "
                 "on with they like not just do me your know can yeah all".split())
_BACKCHANNEL = re.compile(r"\b(mhm|yeah|hmm|um|uh)\b", re.I)


def mostly_twi(text: str, max_en=0.15) -> bool:
    """True if under max_en of the words are common English words and no backchannels."""
    words = [w.strip(".,?!'\"").lower() for w in (text or "").split()]
    if not words or _BACKCHANNEL.search(text):
        return False
    return sum(w in _EN_COMMON for w in words) / len(words) < max_en


# ---------------------------------------------------------------------------
# Strict zero-leakage text normalization & exclusion blocklist
# ---------------------------------------------------------------------------
def normalize_for_match(text: str) -> str:
    """Lowercase, map look-alikes, strip tone/combining marks and punctuation (same rules
    as scripts/compare_asr.py and scripts/train_asr_mms.py)."""
    t = unicodedata.normalize("NFC", text or "").translate(LOOKALIKES).lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"[^\w\s']", " ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def match_sentences(text: str, min_chars: int = 25) -> list[str]:
    """Normalized constituent sentences with at least `min_chars` characters."""
    out = []
    for piece in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        n = normalize_for_match(piece)
        if len(n) >= min_chars:
            out.append(n)
    return out


def build_exclusion_blocklist(texts, min_sentence_chars: int = 25) -> tuple[set[str], set[str]]:
    full = {normalize_for_match(t) for t in texts if normalize_for_match(t)}
    sents = {s for t in texts for s in match_sentences(t, min_sentence_chars)}
    return full, sents


def load_exclusion_texts(path: Path) -> list[str]:
    """Load reference texts from a .json, .tsv, .csv, .parquet or plain .txt file."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            out = []
            for item in obj:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, dict):
                    val = item.get("text") or item.get("transcription") or ""
                    if val:
                        out.append(str(val))
            return out
        raise ValueError(f"Unsupported JSON exclusion structure in {path}")
    if suf in (".tsv", ".csv"):
        delim = "\t" if suf == ".tsv" else ","
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            cols = reader.fieldnames or []
            col = next((c for c in ("text", "transcription", "sentence") if c in cols), None)
            if col is None:
                raise ValueError(f"No text/transcription column in {path} (columns: {cols})")
            return [str(r[col]) for r in reader if r.get(col)]
    if suf == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        cols = pf.schema_arrow.names
        col = next((c for c in ("transcription", "text", "sentence") if c in cols), None)
        if col is None:
            raise ValueError(f"No transcription/text column in {path} (columns: {cols})")
        tab = pq.read_table(str(path), columns=[col])
        return [str(x) for x in tab.column(col).to_pylist() if x]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ExclusionIndex:
    """Zero-leakage exclusion index across multiple named held-out sources."""

    def __init__(self, min_sentence_chars: int = 25):
        self.min_sentence_chars = min_sentence_chars
        self.by_source: dict[str, tuple[set[str], set[str]]] = {}
        self.all_full: set[str] = set()
        self.all_sents: set[str] = set()
        self.source_counts: dict[str, dict] = {}

    def add_source(self, name: str, texts: list[str]):
        full, sents = build_exclusion_blocklist(texts, self.min_sentence_chars)
        self.by_source[name] = (full, sents)
        self.all_full.update(full)
        self.all_sents.update(sents)
        self.source_counts[name] = {"rows": len(texts), "full_unique": len(full), "sentences_unique": len(sents)}

    def check(self, text: str) -> dict | None:
        """Return match details if `text` leaks any held-out full text or >=min_chars sentence."""
        norm = normalize_for_match(text)
        if not norm:
            return None
        full_hit = norm in self.all_full
        sents = match_sentences(text, self.min_sentence_chars)
        sent_hit = any(s in self.all_sents for s in sents)
        if not full_hit and not sent_hit:
            return None
        matched_sources = []
        for name, (s_full, s_sents) in self.by_source.items():
            if norm in s_full or any(s in s_sents for s in sents):
                matched_sources.append(name)
        return {"match_type": "full" if full_hit else "sentence", "sources": matched_sources}


def build_stage3_exclusions(
    waxal_test_file: str | Path | None = None,
    eval_30_path: str | Path | None = DEFAULT_EVAL_30_PATH,
    eval_220_path: str | Path | None = DEFAULT_EVAL_220_PATH,
    extra_files: list[str | Path] | tuple[str | Path, ...] = (),
    load_waxal_test: bool = True,
    min_sentence_chars: int = 25,
) -> ExclusionIndex:
    """Build the strict zero-leakage exclusion index for Stage 3 prepare."""
    idx = ExclusionIndex(min_sentence_chars=min_sentence_chars)
    if waxal_test_file:
        idx.add_source("waxal_aka_test", load_exclusion_texts(Path(waxal_test_file)))
    elif load_waxal_test:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(WAXAL_REPO, WAXAL_AKA_TEST_FILE, repo_type="dataset")
        idx.add_source("waxal_aka_test", load_exclusion_texts(Path(p)))
    if eval_30_path:
        p30 = Path(eval_30_path)
        if p30.exists():
            idx.add_source("eval_sentences_30", load_exclusion_texts(p30))
        elif eval_30_path != DEFAULT_EVAL_30_PATH:
            sys.exit(f"error: exclusion file not found: {p30}")
    if eval_220_path:
        p220 = Path(eval_220_path)
        if p220.exists():
            idx.add_source("eval_sentences_220", load_exclusion_texts(p220))
        elif eval_220_path != DEFAULT_EVAL_220_PATH:
            sys.exit(f"error: exclusion file not found: {p220}")
    for ef in extra_files:
        pe = Path(ef)
        if not pe.exists():
            sys.exit(f"error: exclusion file not found: {pe}")
        idx.add_source(f"extra:{pe.name}", load_exclusion_texts(pe))
    return idx


# ---------------------------------------------------------------------------
# High-precision Fante filter (for mixed Akan ASR corpora such as WAXAL aka_asr)
# ---------------------------------------------------------------------------
# Verified against 2,848 Asante/Akuapem Twi sentences (FLORES aka + twi, crowd674,
# akuapem150) with 0/2,848 false positives. Standalone `dɛ` is matched separately so
# the Asante/Akuapem Twi idiom "(ɛ)(n)yɛ dɛ" / "ayɛ dɛ" ("is sweet/delicious") is preserved.
FANTE_MARKERS = (
    "hɔn", "nnyimpa", "nyimpa",
    "wɔdze", "ɔdze", "yɛdze", "dze",
    "mbɔfra", "mbofra",
    "mbasiafo", "mbenyinfo", "mbenyimba",
    "ndzɛmba", "adze", "ahyɛnsodze",
    "tsena", "tsenatsena", "tsir",
    "ekyir", "enyim",
    "ɔtse", "wɔtse", "tse",
    "ebien", "ɛkor",
)
_FANTE_WORD_RE = re.compile(r"(?<!\w)(" + "|".join(FANTE_MARKERS) + r")(?!\w)", re.IGNORECASE)
_FANTE_DE_RE = re.compile(r"(?<!\w)dɛ(?!\w)", re.IGNORECASE)
_TWI_SWEET_DE_RE = re.compile(r"(?<!\w)(?:ɛ?n?yɛ|ayɛ)\s+dɛ(?!\w)", re.IGNORECASE)


def fante_markers_in(text: str) -> list[str]:
    """Return high-precision Fante lexical/phonological markers found in `text`."""
    norm = normalize(text)
    if not norm:
        return []
    hits = [m.group(1).lower() for m in _FANTE_WORD_RE.finditer(norm)]
    masked = _TWI_SWEET_DE_RE.sub(" ", norm)
    if _FANTE_DE_RE.search(masked):
        hits.append("dɛ")
    return hits


def is_fante_text(text: str) -> bool:
    """True if `text` contains a high-precision Fante marker (not Asante/Akuapem Twi)."""
    return bool(fante_markers_in(text))


def should_drop_fante(source_name: str, drop_fante_arg: bool | None) -> bool:
    """Default: enabled for `waxal_aka_asr`, disabled for other sources unless overridden."""
    if drop_fante_arg is not None:
        return bool(drop_fante_arg)
    return source_name == "waxal_aka_asr"


# Hugging Face sources, by name. "keep" filters rows before any audio is decoded.
# Multi-speaker data is fine: F5 is a voice-cloning model, so the output voice
# comes from the reference clip, while extra speakers teach it Twi rhythm/prosody.
HF_SOURCES = {
    # Studio voice actors, phonetically balanced scripts (Google WAXAL, Univ. of Ghana).
    "waxal_twi": dict(repo=WAXAL_REPO, config="twi_tts", text="text",
                      splits=("train", "validation", "test"), license="CC-BY-4.0"),
    "waxal_fante": dict(repo=WAXAL_REPO, config="fat_tts", text="text",
                        splits=("train", "validation", "test"), license="CC-BY-4.0"),
    "waxal_ewe": dict(repo=WAXAL_REPO, config="ewe_tts", text="text",
                      splits=("train", "validation", "test"), license="CC-BY-4.0"),
    # Spontaneous Akan image descriptions (Google WAXAL v1 ASR/aka train shards ONLY:
    # aka-train-00000..00005.parquet; never v3, never validation/test). 44.1 kHz MP3.
    "waxal_aka_asr": dict(repo=WAXAL_REPO, files=WAXAL_AKA_TRAIN_FILES, text="transcription",
                          audio="audio", speaker="speaker_id", license="CC-BY-4.0", kind="parquet"),
    # ~65 h conversational podcast Twi/English. Skip lines with digits: numbers
    # are written as numerals, not words, so the text wouldn't match the audio.
    "loud_lounge": dict(repo="ghanaopenai/loud-lounge-twi-tts", config=None, text="text",
                        splits=("train", "validation"), license="CC-BY-NC-4.0",
                        keep=lambda r: not r["has_digits"]),
    # Stricter Loud Lounge: also skip English-heavy lines and lines with another
    # speaker's backchannel ("Mhm", "Yeah"), which make the voice mumble and switch accent.
    "loud_lounge_twi": dict(repo="ghanaopenai/loud-lounge-twi-tts", config=None, text="text",
                            splits=("train", "validation"), license="CC-BY-NC-4.0",
                            keep=lambda r: not r["has_digits"] and mostly_twi(r["text"])),
    # ~172 h of clean dubbed/broadcast Twi (JW.org-style talks and readings), 24 kHz,
    # ~200 pseudo-speakers. qc_pass drops ASR-failure rows and rare speakers (~147 h left).
    "jw_twi": dict(repo="ghanaopenai/new-twi-tts-aligned-ipa", config=None, text="text",
                   splits=("train", "test"), license="CC-BY-NC-4.0",
                   keep=lambda r: bool(r["qc_pass"])),
    # ~90 h of 30 s single-speaker clips with quality scores; keep the clean ones.
    # Note: this set is 16 kHz, so it carries nothing above 8 kHz (sounds muffled at 24 kHz).
    # Filter on DNSMOS, not UTMOS: UTMOS is English-trained and scores this Twi
    # data low across the board (median ~2.0), while DNSMOS overall has median ~3.3.
    "twi_multispeaker": dict(repo="ghanaopenai/twi-multispeaker-tts", config=None,
                             text="transcription", splits=("train",), license="CC-BY-NC-4.0",
                             keep=lambda r: r["spk_count"] == 1 and (r["dnsmos_ovr"] or 0) >= 3.0
                             and (r["speech_ratio"] or 0) >= 0.7),
}
FOLDER_LICENSE = "see source (BibleTTS: CC-BY-SA-4.0)"


def _decode_audio_native(audio) -> tuple[np.ndarray, int]:
    """Decode audio struct/bytes/path to mono float32 at its native sample rate."""
    import soundfile as sf

    if isinstance(audio, dict):
        if audio.get("bytes"):
            src = io.BytesIO(audio["bytes"])
        elif audio.get("path"):
            src = audio["path"]
        else:
            raise ValueError("audio dict has neither 'bytes' nor 'path'")
    elif isinstance(audio, (bytes, bytearray, memoryview)):
        src = io.BytesIO(bytes(audio))
    else:
        src = str(audio)

    data, sr = sf.read(src, dtype="float32", always_2d=True)
    if len(data) == 0 or sr <= 0:
        raise ValueError(f"empty or invalid audio (frames={len(data)}, sr={sr})")
    wav = data.mean(axis=1).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


def decode_and_resample_audio(audio, target_sr: int = MEL["target_sample_rate"]) -> tuple[np.ndarray, float]:
    """Decode audio struct/bytes/path (e.g. 44.1 kHz MP3 in WAXAL v1 parquet) to mono
    float32 at `target_sr` (24 kHz for F5-TTS). Returns (wav, duration_seconds)."""
    from scipy.signal import resample_poly

    wav, sr = _decode_audio_native(audio)
    dur = float(len(wav) / sr)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32), dur


def _new_source_stats() -> dict:
    return {
        "rows_seen": 0,
        "dropped_empty_or_non_latin": 0,
        "dropped_source_filter": 0,
        "dropped_leakage": 0,
        "leakage_by_source": Counter(),
        "leakage_by_match_type": Counter(),
        "dropped_fante": 0,
        "fante_marker_counts": Counter(),
        "dropped_undecodable": 0,
        "first_decode_error": "",
        "dropped_duration": 0,
        "kept": 0,
    }


def _finalize_source_stats(st: dict) -> dict:
    out = dict(st)
    out["leakage_by_source"] = dict(st["leakage_by_source"])
    out["leakage_by_match_type"] = dict(st["leakage_by_match_type"])
    out["fante_marker_counts"] = dict(st["fante_marker_counts"].most_common(20))
    return out


def _check_text_filters(text: str, excl: ExclusionIndex | None, drop_fante: bool, stats: dict) -> bool:
    """Apply empty/Latin, zero-leakage, and Fante filters, updating `stats`. True = keep."""
    if not text or not is_latin_text(text):
        stats["dropped_empty_or_non_latin"] += 1
        return False
    if excl is not None:
        hit = excl.check(text)
        if hit is not None:
            stats["dropped_leakage"] += 1
            stats["leakage_by_match_type"][hit["match_type"]] += 1
            for sname in hit["sources"]:
                stats["leakage_by_source"][sname] += 1
            return False
    if drop_fante:
        markers = fante_markers_in(text)
        if markers:
            stats["dropped_fante"] += 1
            for m in set(markers):
                stats["fante_marker_counts"][m] += 1
            return False
    return True


def _assert_waxal_v1_train_files(files_list: list[str] | tuple[str, ...]):
    """Guardrail: refuse WAXAL v2/v3 or validation/test shards in training."""
    for f in files_list:
        s = str(f).replace("\\", "/")
        low = s.lower()
        if any(bad in low for bad in ("asr_v2", "asr_v3", "validation", "aka-test", "/test-", "_test")):
            raise ValueError(f"Refusing disallowed WAXAL shard for training: {f}")


def waxal_aka_asr_rows(
    wav_dir: Path,
    args,
    stats: dict,
    excl: ExclusionIndex | None = None,
    drop_fante: bool = True,
):
    """Load WAXAL v1 ASR/aka train parquets ONLY (aka-train-00000..00005.parquet),
    enforce zero-leakage and optional Fante filter, decode 44.1 kHz MP3 and write
    24 kHz mono FLAC files."""
    import pyarrow.parquet as pq
    import soundfile as sf

    override = getattr(args, "waxal_aka_train_files", None)
    if override:
        parquet_files = list(override)
    else:
        from huggingface_hub import hf_hub_download

        parquet_files = [hf_hub_download(WAXAL_REPO, f, repo_type="dataset") for f in WAXAL_AKA_TRAIN_FILES]
    _assert_waxal_v1_train_files(override or WAXAL_AKA_TRAIN_FILES)

    wav_dir.mkdir(parents=True, exist_ok=True)
    target_sr = MEL["target_sample_rate"]
    for shard_idx, fpath in enumerate(parquet_files):
        pf = pq.ParquetFile(str(fpath))
        cols = [c for c in ("id", "transcription", "audio", "speaker_id") if c in pf.schema_arrow.names]
        if "transcription" not in cols or "audio" not in cols:
            raise ValueError(f"{fpath}: expected 'transcription' and 'audio' columns, found {pf.schema_arrow.names}")
        row_idx = 0
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg, columns=cols).to_pydict()
            n = len(batch["transcription"])
            for k in range(n):
                cur_row = row_idx
                row_idx += 1
                stats["rows_seen"] += 1
                text = normalize(batch["transcription"][k] or "")
                if not _check_text_filters(text, excl, drop_fante, stats):
                    continue
                audio = batch["audio"][k]
                if not audio:
                    stats["dropped_undecodable"] += 1
                    stats["first_decode_error"] = stats["first_decode_error"] or "empty audio column"
                    continue
                try:
                    wav, dur = decode_and_resample_audio(audio, target_sr=target_sr)
                except Exception as e:  # noqa: BLE001 - record and skip undecodable clips
                    stats["dropped_undecodable"] += 1
                    stats["first_decode_error"] = stats["first_decode_error"] or repr(e)[:200]
                    continue
                if not args.min_sec <= dur <= args.max_sec:
                    stats["dropped_duration"] += 1
                    continue
                path = wav_dir / f"waxal_aka_asr_{shard_idx:02d}_{cur_row:07d}.flac"
                tmp = path.with_name(path.name + ".tmp.flac")
                sf.write(str(tmp), wav, target_sr)
                os.replace(tmp, path)
                stats["kept"] += 1
                yield path.resolve().as_posix(), text, dur


def find_pairs(root: Path):
    """BibleTTS ships one audio file + one .txt per verse; match them by stem."""
    for audio in sorted(p for ext in ("*.flac", "*.wav") for p in root.rglob(ext)):
        txt = audio.with_suffix(".txt")
        if txt.exists():
            text = normalize(txt.read_text(encoding="utf-8"))
            if text and is_latin_text(text):
                yield audio, text


# ---------------------------------------------------------------------------
# BibleTTS text restoration. OpenSLR 129 replaced every non-ASCII character and every
# punctuation mark with a space (so all ɛ/ɔ are gone) and left some USFM markup in. The
# source text is Biblica's Open Contemporary Bible on eBible.org (e.g. twiasante_vpl.txt,
# one "BOOK C:V text" line per verse). A clip gets the eBible verse only if applying the
# BibleTTS rule to the verse and to the clip's text gives the same words, allowing only
# inserted USFM marker tokens (\nd ... \nd*, table cells) and BibleTTS's own extraction
# loss: a word that lost its first letter ("na" -> "a", "Mede" -> "ede") or a one-letter
# word that vanished ("wɔ" -> "w" -> gone). Footnotes, headings and any other changed word
# are a mismatch. BibleTTS kept "?" and "-" in some clips, so both sides get the same strip.
# ---------------------------------------------------------------------------
BIBLE_STEM = re.compile(r"^([0-9A-Z]{3})_(\d+)_Verse_(\d+)$")
# BibleTTS names books with USFM codes; the VPL file uses BibleWorks codes for these.
USFM_TO_VPL = {"SNG": "SOL", "EZK": "EZE", "JOL": "JOE", "NAM": "NAH", "MRK": "MAR", "JHN": "JOH",
               "PHP": "PHI", "JAS": "JAM", "1JN": "1JO", "2JN": "2JO", "3JN": "3JO"}
USFM_MARKER = re.compile(r"^(nd|wj|qs|tcr?\d+|thr?\d+)$")


def bibletts_strip(text: str) -> str:
    """The rule BibleTTS applied: non-ASCII letters and punctuation -> space, collapse spaces."""
    return " ".join(re.sub(r"[^A-Za-z0-9 ]", " ", unicodedata.normalize("NFC", text)).split())


def read_vpl(path: Path) -> dict:
    verses = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^(\S+) (\d+):(\d+) (.*)$", line.rstrip("\n"))
        if m:
            verses[(m[1], int(m[2]), int(m[3]))] = m[4]
    return verses


def restore_bible_text(stem: str, bt_text: str, verses: dict) -> tuple:
    """(tier, eBible verse or None). tier: exact | markup (same words plus marker tokens) |
    initial (also words that lost their first letter, or vanished one-letter words) |
    mismatch | no_verse | bad_name. Only exact, markup and initial return text."""
    import difflib

    m = BIBLE_STEM.match(stem)
    if not m:
        return "bad_name", None
    verse = verses.get((USFM_TO_VPL.get(m[1], m[1]), int(m[2]), int(m[3])))
    if verse is None:
        return "no_verse", None
    bt, want = bibletts_strip(bt_text).split(), bibletts_strip(verse).split()
    if bt == want:
        return "exact", verse
    kinds = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=want, b=bt, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert" and all(USFM_MARKER.match(w) for w in bt[j1:j2]):
            kinds.add("markup")
        elif op == "replace" and i2 - i1 == j2 - j1 and all(
                len(a) > 1 and a[1:] == b for a, b in zip(want[i1:i2], bt[j1:j2])):
            kinds.add("initial")
        elif op == "delete" and all(len(a) == 1 for a in want[i1:i2]):
            kinds.add("initial")
        else:
            return "mismatch", None
    return ("initial" if "initial" in kinds else "markup"), verse


def folder_rows(root: Path, args, log=None, stats: dict | None = None,
                excl: ExclusionIndex | None = None, drop_fante: bool = False):
    """Clips from an audio + .txt folder. With --bibletts-text-from, each clip's text is
    replaced by its restored eBible verse; `log` collects one (stem, tier, kept) per clip."""
    import soundfile as sf

    if stats is None:
        stats = _new_source_stats()
    verses = read_vpl(Path(args.bibletts_text_from)) if getattr(args, "bibletts_text_from", None) else None
    if verses is None:
        for audio, text in find_pairs(root):
            stats["rows_seen"] += 1
            if not _check_text_filters(text, excl, drop_fante, stats):
                continue
            dur = sf.info(str(audio)).duration
            if args.min_sec <= dur <= args.max_sec:
                stats["kept"] += 1
                yield audio.resolve().as_posix(), text, dur
            else:
                stats["dropped_duration"] += 1
        return

    wav_dir = Path(args.out_dir) / "wavs" / "bibletts" if args.copy_folder_audio else None
    for audio in sorted(p for ext in ("*.flac", "*.wav") for p in root.rglob(ext)):
        txt = audio.with_suffix(".txt")
        if not txt.exists():
            continue
        stats["rows_seen"] += 1
        stripped = " ".join(txt.read_text(encoding="utf-8").split())
        tier, verse = restore_bible_text(audio.stem, stripped, verses)
        if verse is not None:
            text, keep = normalize(verse), "restored"
            if not args.bibletts_keep_digits and re.search(r"\d", text):
                text, keep = None, "drop_digits"  # numerals are read as Twi words in the audio
        elif args.bibletts_unmatched == "stripped":
            text, keep = normalize(stripped), "stripped"
        else:
            text, keep = None, "drop_unmatched"
        dur = sf.info(str(audio)).duration
        if text and not is_latin_text(text):
            text, keep = None, "drop_non_latin"
            stats["dropped_empty_or_non_latin"] += 1
        elif text and excl is not None and (hit := excl.check(text)) is not None:
            text, keep = None, "drop_leakage"
            stats["dropped_leakage"] += 1
            stats["leakage_by_match_type"][hit["match_type"]] += 1
            for sname in hit["sources"]:
                stats["leakage_by_source"][sname] += 1
        elif text and drop_fante and (markers := fante_markers_in(text)):
            text, keep = None, "drop_fante"
            stats["dropped_fante"] += 1
            for m in set(markers):
                stats["fante_marker_counts"][m] += 1
        elif text and not args.min_sec <= dur <= args.max_sec:
            text, keep = None, "drop_duration"
            stats["dropped_duration"] += 1
        if log is not None:
            log.append((audio.stem, tier, keep))
        if not text:
            continue
        path = audio.resolve().as_posix()
        if wav_dir is not None:
            path = copy_resampled(audio, wav_dir / f"{audio.stem}.flac")
        stats["kept"] += 1
        yield path, text, dur


def copy_resampled(src: Path, dst: Path) -> str:
    """24 kHz mono FLAC copy (F5's rate; a third of BibleTTS's 48 kHz size), so the
    prepared folder is self-contained and can be moved to Drive."""
    import soundfile as sf

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        wav, _ = decode_and_resample_audio(src, target_sr=MEL["target_sample_rate"])
        sf.write(f"{dst}.tmp.flac", wav, MEL["target_sample_rate"])
        os.replace(f"{dst}.tmp.flac", dst)
    return dst.resolve().as_posix()


def waxal_twi_clean_rows(
    wav_dir: Path,
    args,
    stats: dict,
    excl: ExclusionIndex | None = None,
    drop_fante: bool = False,
    aligner=None,
):
    """Load google/WaxalNLP twi_tts parquets directly, exclude twi_898/twi_50, enforce
    zero-leakage on both raw and cleaned chunk text, run CTC forced-alignment chunking
    (<= max_chunk_sec, click/silence trim, -24 dBFS normalization), and write 24 kHz mono FLAC."""
    import pyarrow.parquet as pq
    import soundfile as sf

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import waxal_twi_clean as W

    override = getattr(args, "waxal_twi_files", None)
    if override:
        parquet_files = list(override)
    else:
        from huggingface_hub import hf_hub_download

        parquet_files = [hf_hub_download(W.WAXAL_TWI_REPO, f, repo_type="dataset") for f in W.WAXAL_TWI_PARQUET_FILES]

    if aligner is None:
        align_dev = getattr(args, "waxal_twi_align_device", "auto")
        aligner = W.MMSForcedAligner(device=align_dev, lazy=False)

    max_chunk_sec = float(getattr(args, "waxal_twi_chunk_max_sec", 20.0))
    max_ctc_cer = float(getattr(args, "waxal_twi_max_ctc_cer", 0.45))
    target_rms_dbfs = float(getattr(args, "waxal_twi_target_rms_dbfs", -24.0))
    min_chunk_sec = float(getattr(args, "min_sec", 1.0))
    target_sr = MEL["target_sample_rate"]

    wav_dir.mkdir(parents=True, exist_ok=True)

    clips_seen = 0
    excluded_ids_hit: list[str] = []
    chunks_written = 0
    chunks_dropped_cer = 0
    chunks_dropped_dur = 0
    align_failed = 0
    raw_secs_total = 0.0
    kept_secs_total = 0.0
    chunk_durs: list[float] = []
    chunk_cers: list[float] = []
    per_speaker_secs: dict[str, float] = {}

    def _record_chunking_stats() -> None:
        stats["chunking"] = {
            "clips_seen": int(clips_seen),
            "excluded_ids": sorted(excluded_ids_hit),
            "chunks_written": int(chunks_written),
            "chunks_dropped_cer": int(chunks_dropped_cer),
            "chunks_dropped_dur": int(chunks_dropped_dur),
            "align_failed": int(align_failed),
            "hours_raw": round(raw_secs_total / 3600.0, 4),
            "hours_kept": round(kept_secs_total / 3600.0, 4),
            "median_chunk_sec": round(float(np.median(chunk_durs)), 3) if chunk_durs else None,
            "max_chunk_sec": round(float(np.max(chunk_durs)), 3) if chunk_durs else None,
            "mean_ctc_cer": round(float(np.mean(chunk_cers)), 4) if chunk_cers else None,
            "per_speaker_hours": {
                str(spk): round(sec / 3600.0, 4) for spk, sec in sorted(per_speaker_secs.items())
            },
        }

    try:
        for shard_idx, fpath in enumerate(parquet_files):
            pf = pq.ParquetFile(str(fpath))
            schema_cols = set(pf.schema_arrow.names)
            text_col = next((c for c in ("text", "transcription", "sentence") if c in schema_cols), None)
            if text_col is None or "audio" not in schema_cols:
                raise ValueError(f"{fpath}: expected text & audio columns, found {pf.schema_arrow.names}")
            cols = [c for c in ("id", "speaker_id", text_col, "audio") if c in schema_cols]
            row_idx = 0
            for rg in range(pf.num_row_groups):
                batch = pf.read_row_group(rg, columns=cols).to_pydict()
                n = len(batch[text_col])
                for k in range(n):
                    cur_row = row_idx
                    row_idx += 1
                    stats["rows_seen"] += 1
                    clips_seen += 1

                    raw_id = batch["id"][k] if "id" in batch else f"twi_s{shard_idx}_{cur_row:05d}"
                    clip_id = str(raw_id) if raw_id is not None else f"twi_s{shard_idx}_{cur_row:05d}"
                    spk_id = str(batch["speaker_id"][k]) if "speaker_id" in batch and batch["speaker_id"][k] is not None else "unknown"

                    if clip_id in W.EXCLUDED_WAXAL_TWI_IDS:
                        excluded_ids_hit.append(clip_id)
                        stats["dropped_source_filter"] += 1
                        continue

                    raw_text = str(batch[text_col][k] or "")
                    cleaned_full = W.clean_waxal_text(raw_text, keep_newlines=False)

                    # Enforce zero-leakage check on BOTH raw text and cleaned full text
                    if excl is not None:
                        hit = excl.check(raw_text) or excl.check(cleaned_full)
                        if hit is not None:
                            stats["dropped_leakage"] += 1
                            stats["leakage_by_match_type"][hit["match_type"]] += 1
                            for sname in hit["sources"]:
                                stats["leakage_by_source"][sname] += 1
                            continue

                    if not cleaned_full or not is_latin_text(cleaned_full):
                        stats["dropped_empty_or_non_latin"] += 1
                        continue

                    audio = batch["audio"][k]
                    if not audio:
                        stats["dropped_undecodable"] += 1
                        stats["first_decode_error"] = stats["first_decode_error"] or "empty audio column"
                        continue
                    try:
                        wav_native, sr_native = _decode_audio_native(audio)
                    except Exception as e:  # noqa: BLE001
                        stats["dropped_undecodable"] += 1
                        stats["first_decode_error"] = stats["first_decode_error"] or repr(e)[:200]
                        continue

                    raw_secs_total += float(len(wav_native) / sr_native)
                    chunks, cstats = W.chunk_and_clean_waxal_clip(
                        wav_native,
                        sr_native,
                        raw_text,
                        clip_id,
                        aligner,
                        target_sr=target_sr,
                        max_chunk_sec=max_chunk_sec,
                        min_chunk_sec=min_chunk_sec,
                        max_ctc_cer=max_ctc_cer,
                        target_rms_dbfs=target_rms_dbfs,
                    )
                    chunks_dropped_cer += int(cstats.get("n_dropped_cer", 0))
                    chunks_dropped_dur += int(cstats.get("n_dropped_dur", 0))
                    stats["dropped_duration"] += int(cstats.get("n_dropped_dur", 0))
                    if cstats.get("align_failed"):
                        align_failed += 1
                        continue

                    for ch in chunks:
                        ctext = normalize(ch["text"])
                        if not _check_text_filters(ctext, excl, drop_fante, stats):
                            continue
                        cdur = float(ch["dur"])
                        safe_cid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(ch["chunk_id"]))
                        path = wav_dir / f"waxal_twi_{safe_cid}.flac"
                        tmp = path.with_name(path.name + ".tmp.flac")
                        sf.write(str(tmp), ch["wav"], target_sr)
                        os.replace(tmp, path)

                        chunks_written += 1
                        kept_secs_total += cdur
                        chunk_durs.append(cdur)
                        chunk_cers.append(float(ch["ctc_cer"]))
                        per_speaker_secs[spk_id] = per_speaker_secs.get(spk_id, 0.0) + cdur
                        stats["kept"] += 1
                        yield path.resolve().as_posix(), ctext, cdur
    finally:
        _record_chunking_stats()


def hf_rows(name: str, wav_dir: Path, args, stats: dict | None = None,
            excl: ExclusionIndex | None = None, drop_fante: bool = False):
    """Stream a Hugging Face dataset, writing kept clips as 24 kHz mono FLAC files."""
    if stats is None:
        stats = _new_source_stats()
    src = HF_SOURCES[name]
    if name == "waxal_twi" and getattr(args, "waxal_twi_clean_chunk", False):
        yield from waxal_twi_clean_rows(wav_dir, args, stats=stats, excl=excl, drop_fante=drop_fante)
        return
    if src.get("kind") == "parquet":
        yield from waxal_aka_asr_rows(wav_dir, args, stats=stats, excl=excl, drop_fante=drop_fante)
        return

    import soundfile as sf
    from datasets import Audio, load_dataset

    keep = src.get("keep", lambda r: True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    def stream(split, start):
        # decode=False: read the raw bytes with soundfile, no torchcodec/FFmpeg needed.
        ds = load_dataset(src["repo"], src["config"], split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        return enumerate(ds.skip(start) if start else ds, start)

    def rows_with_retry(split, retries=5):
        # Long streams over the network do drop; resume from the next unread row.
        nxt, tries = 0, 0
        while True:
            try:
                for i, r in stream(split, nxt):
                    nxt = i + 1
                    yield i, r
                return
            except (ConnectionError, OSError) as e:
                tries += 1
                if tries > retries:
                    raise
                print(f"  {name}/{split}: stream dropped ({e}); retry {tries}/{retries} from row {nxt}")
                time.sleep(2 ** tries)

    target_sr = MEL["target_sample_rate"]
    for split in src["splits"]:
        for i, r in rows_with_retry(split):
            stats["rows_seen"] += 1
            text = normalize(r[src["text"]] or "")
            if not _check_text_filters(text, excl, drop_fante, stats):
                continue
            if not keep(r):
                stats["dropped_source_filter"] += 1
                continue
            if not r["audio"].get("bytes"):
                stats["dropped_undecodable"] += 1
                continue
            try:
                wav, dur = decode_and_resample_audio(r["audio"], target_sr=target_sr)
            except Exception as e:  # noqa: BLE001
                stats["dropped_undecodable"] += 1
                stats["first_decode_error"] = stats["first_decode_error"] or repr(e)[:200]
                continue
            if not args.min_sec <= dur <= args.max_sec:
                stats["dropped_duration"] += 1
                continue
            # FLAC: lossless and about half the size of WAV (~20 GB saved on the full Twi set).
            path = wav_dir / f"{name}_{split}_{i:07d}.flac"
            tmp = path.with_name(path.name + ".tmp.flac")
            sf.write(str(tmp), wav, target_sr)
            os.replace(tmp, path)
            stats["kept"] += 1
            yield path.resolve().as_posix(), text, dur


def missing_symbols(texts, vocab) -> list[str]:
    have = set(vocab)
    return sorted({c for t in texts for c in t} - have)


def fold_map(symbols, vocab) -> dict[str, str]:
    """symbol -> its letter without diacritics, for symbols whose stripped form is in vocab."""
    have, out = set(vocab), {}
    for c in symbols:
        base = "".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x))
        if base and base != c and all(x in have for x in base):
            out[c] = base
    return out


# ---------------------------------------------------------------------------
# Drive backup. Checkpoints are written to the VM's local disk (fast, and Drive
# never sees the old copies). Every --backup-every minutes, and at the start of each
# epoch, model_last.pt is copied to --backup-dir, alternating between two slot files.
# Each copy goes to a temp file next to the slot and is renamed over it only once
# complete, so a VM that dies mid-copy leaves the slot's previous checkpoint intact.
# ---------------------------------------------------------------------------
BACKUP_SLOTS = ("model_backup_a.pt", "model_backup_b.pt")
SMALL_FILES = ("vocab.txt", "ref.wav", "ref.txt", "sources.json", "train_summary.json", "probe_projection.json")


def is_complete_ckpt(path: Path) -> bool:
    import zipfile

    try:
        return zipfile.is_zipfile(path) and any(n.endswith("data.pkl") for n in zipfile.ZipFile(path).namelist())
    except OSError:
        return False


def replace_atomically(src: Path, dst: Path):
    """Copy src to a temp file beside dst, then rename it over dst (dst is never half-written)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)  # a leftover .tmp from a dead VM is simply overwritten
    try:
        os.replace(tmp, dst)
    except OSError:
        # In case the Drive mount refuses to rename over an existing file: the other
        # slot still holds a complete checkpoint during this short gap.
        dst.unlink(missing_ok=True)
        os.replace(tmp, dst)


def write_json_atomic(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def restore_from_backup(voice: Path, backup: Path | None) -> Path | None:
    """On a fresh VM, bring the voice's small files and newest good checkpoint back.
    Returns the restored checkpoint path (or existing local model_*.pt), else None."""
    if not backup or not backup.exists():
        local = sorted(voice.glob("model_*.pt"))
        return local[0] if local else None
    voice.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        if (backup / name).exists() and not (voice / name).exists():
            shutil.copy2(backup / name, voice / name)
    local = sorted(voice.glob("model_*.pt"))
    if local:
        return local[0]  # this VM already has (newer) local progress
    # model_last.pt: written there directly by older versions of this script.
    found = [backup / n for n in (*BACKUP_SLOTS, "model_last.pt") if (backup / n).exists()]
    good = [f for f in sorted(found, key=lambda f: f.stat().st_mtime, reverse=True) if is_complete_ckpt(f)]
    if good:
        print(f"Restoring {good[0]} -> {voice / 'model_last.pt'} ...")
        shutil.copyfile(good[0], voice / "model_last.pt")
        return voice / "model_last.pt"
    return None


class DriveBackup:
    SNAPSHOT_NAME = ".backup_snapshot.pt"

    def __init__(self, voice: Path, backup: Path, every_min: float):
        self.voice, self.backup, self.every = voice, backup, every_min * 60
        self.last, self.thread = time.time(), None
        backup.mkdir(parents=True, exist_ok=True)
        # Clean up any stale snapshot from an earlier interrupted run; dot-prefix ensures
        # f5-tts's `model_*.pt` glob never mistakes it for a numbered checkpoint.
        (self.voice / self.SNAPSHOT_NAME).unlink(missing_ok=True)
        # Always write the older (or missing) rotating slot first so a resumed session
        # never overwrites its newest backup before the alternate slot has a newer copy.
        mtimes = [(backup / n).stat().st_mtime if (backup / n).exists() else -1.0 for n in BACKUP_SLOTS]
        self.slot = 0 if mtimes[0] <= mtimes[1] else 1

    def maybe(self, now=False, block=False):
        """Back up if the interval has passed, or right away with now=True."""
        import threading

        if self.thread and self.thread.is_alive():
            if not now:
                return
            self.thread.join()
        if not now and time.time() - self.last < self.every:
            return
        src = self.voice / "model_last.pt"
        if not src.exists():
            return
        # Hard-link snapshot: the next local save replaces model_last.pt with a new
        # file, so this copy source stays intact while it uploads in the background.
        # Leading dot keeps it invisible to f5-tts's `model_*.pt` checkpoint rotation.
        snap = self.voice / self.SNAPSHOT_NAME
        snap.unlink(missing_ok=True)
        os.link(src, snap)
        dst = self.backup / BACKUP_SLOTS[self.slot]
        self.slot, self.last = 1 - self.slot, time.time()

        def copy():
            replace_atomically(snap, dst)
            snap.unlink(missing_ok=True)
            for name in SMALL_FILES:
                if (self.voice / name).exists():
                    replace_atomically(self.voice / name, self.backup / name)
            print(f"Backed up model_last.pt to {dst}", flush=True)

        self.thread = threading.Thread(target=copy, daemon=True)
        self.thread.start()
        if block:
            self.thread.join()


# ---------------------------------------------------------------------------
# Budget monitor, probe projection and CU/wall-clock caps
# ---------------------------------------------------------------------------
class _StopTraining(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def estimate_updates_per_epoch(durations: list[float], batch_frames: int, grad_accum: int,
                               sr: int = MEL["target_sample_rate"], hop: int = MEL["hop_length"]) -> int:
    """Rough estimate of optimizer updates/epoch before the F5 DynamicBatchSampler runs."""
    total_frames = sum(max(0.0, float(d)) * sr / hop for d in durations)
    batches = max(1, math.ceil(total_frames / max(1, int(batch_frames))))
    return max(1, math.ceil(batches / max(1, int(grad_accum))))


class BudgetMonitor:
    """Tracks optimizer update rate, elapsed wall clock and CU spend during training;
    raises `_StopTraining` on probe completion, --max-minutes, or --cu-cap."""

    def __init__(
        self,
        cu_cap: float = 40.0,
        cu_per_hour: float = 9.6,
        cu_spent_before: float = 0.0,
        cu_reserve: float = 1.5,
        max_minutes: float = 0.0,
        probe_updates: int = 0,
        updates_per_epoch: int = 0,
        planned_epochs: int = 1,
        start_update: int = 0,
        clock=None,
    ):
        self.cu_cap = float(cu_cap or 0.0)
        self.cu_per_hour = float(cu_per_hour or 0.0)
        self.cu_spent_before = float(cu_spent_before or 0.0)
        self.cu_reserve = float(cu_reserve or 0.0)
        self.max_minutes = float(max_minutes or 0.0)
        self.probe_updates = int(probe_updates or 0)
        self.updates_per_epoch = int(updates_per_epoch or 0)
        self.planned_epochs = int(planned_epochs or 1)
        self.start_update = int(start_update or 0)
        self.current_update = self.start_update
        self.updates_this_run = 0
        self.clock = clock or time.monotonic
        self.t_start = self.clock()
        self.last_step_t: float | None = None
        self.step_times: list[float] = []

    def set_updates_per_epoch(self, n: int):
        if n and n > 0:
            self.updates_per_epoch = int(n)

    def elapsed_seconds(self) -> float:
        return max(0.0, self.clock() - self.t_start)

    def elapsed_minutes(self) -> float:
        return self.elapsed_seconds() / 60.0

    def cu_elapsed_this_run(self) -> float:
        return (self.elapsed_seconds() / 3600.0) * self.cu_per_hour if self.cu_per_hour > 0 else 0.0

    def cu_total(self) -> float:
        return self.cu_spent_before + self.cu_elapsed_this_run()

    def steady_sec_per_update(self) -> float | None:
        if not self.step_times:
            return None
        # Drop warmup steps when enough samples exist (first few steps include CUDA compile/alloc).
        drop = 5 if len(self.step_times) > 5 else (1 if len(self.step_times) > 2 else 0)
        steady = self.step_times[drop:]
        return float(sum(steady) / len(steady)) if steady else None

    def on_update(self) -> int:
        now = self.clock()
        if self.last_step_t is not None:
            self.step_times.append(max(0.0, now - self.last_step_t))
        self.last_step_t = now
        self.updates_this_run += 1
        self.current_update = self.start_update + self.updates_this_run

        if self.probe_updates > 0 and self.updates_this_run >= self.probe_updates:
            raise _StopTraining(f"probe_complete ({self.updates_this_run} updates)")
        if self.max_minutes > 0 and self.elapsed_minutes() >= self.max_minutes:
            raise _StopTraining(f"max_minutes ({self.elapsed_minutes():.2f} >= {self.max_minutes:.2f} min)")
        if self.cu_cap > 0 and self.cu_per_hour > 0 and (self.cu_total() + self.cu_reserve) >= self.cu_cap:
            raise _StopTraining(
                f"cu_cap ({self.cu_total():.2f} spent + {self.cu_reserve:.2f} reserve >= {self.cu_cap:.2f} CU)"
            )
        return self.current_update

    def projection(self, stop_reason: str = "completed", gpu_name: str = "") -> dict:
        spu = self.steady_sec_per_update()
        ups = (1.0 / spu) if (spu and spu > 0) else None
        hours_per_epoch = (spu * self.updates_per_epoch / 3600.0) if (spu and self.updates_per_epoch) else None
        cu_per_epoch = (hours_per_epoch * self.cu_per_hour) if (hours_per_epoch and self.cu_per_hour > 0) else None
        cu_planned = (cu_per_epoch * self.planned_epochs) if cu_per_epoch is not None else None
        cu_now = self.cu_total()
        avail_cu = max(0.0, self.cu_cap - cu_now - self.cu_reserve) if self.cu_cap > 0 else None
        epochs_within_cap = (avail_cu / cu_per_epoch) if (avail_cu is not None and cu_per_epoch and cu_per_epoch > 0) else None
        return {
            "stop_reason": stop_reason,
            "gpu_name": gpu_name,
            "start_update": self.start_update,
            "end_update": self.current_update,
            "updates_this_run": self.updates_this_run,
            "updates_per_epoch": self.updates_per_epoch,
            "planned_epochs": self.planned_epochs,
            "probe_updates": self.probe_updates,
            "steady_sec_per_update": round(spu, 4) if spu is not None else None,
            "steady_updates_per_sec": round(ups, 3) if ups is not None else None,
            "projected_hours_per_epoch": round(hours_per_epoch, 4) if hours_per_epoch is not None else None,
            "projected_cu_per_epoch": round(cu_per_epoch, 3) if cu_per_epoch is not None else None,
            "projected_cu_for_planned_epochs": round(cu_planned, 2) if cu_planned is not None else None,
            "projected_epochs_within_remaining_cu": round(epochs_within_cap, 2) if epochs_within_cap is not None else None,
            "cu_cap": self.cu_cap,
            "cu_per_hour": self.cu_per_hour,
            "cu_spent_before": round(self.cu_spent_before, 3),
            "cu_reserve": self.cu_reserve,
            "cu_elapsed_this_run": round(self.cu_elapsed_this_run(), 3),
            "cu_total_est": round(cu_now, 3),
            "max_minutes": self.max_minutes,
            "elapsed_minutes": round(self.elapsed_minutes(), 2),
        }


def write_metadata_csv(csv_path: Path, rows: list[tuple[str, str, float]]) -> Path:
    """Write F5-TTS pipe-delimited metadata.csv with proper CSV quoting (csv.QUOTE_MINIMAL)
    so transcripts containing straight quotes `\"` never cause csv.reader to swallow rows."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["audio_file", "text"])
        for a, t, _ in rows:
            clean_t = " ".join(str(t).replace("|", ",").split())
            writer.writerow([a, clean_t])
    return csv_path


def _updates_from_batches(batches_per_epoch: int | None, grad_accum: int) -> int | None:
    if isinstance(batches_per_epoch, int) and batches_per_epoch > 0:
        return math.ceil(batches_per_epoch / max(1, int(grad_accum)))
    return None


def make_epoch_aware_tqdm(tqdm_cls, monitor: BudgetMonitor, grad_accum: int):
    """Wrap tqdm so epoch bars update `monitor.updates_per_epoch` without double-dividing
    when f5-tts passes positional `range(updates_per_epoch)` with `unit='update'`."""
    def epoch_aware_tqdm(*a, **kw):
        if str(kw.get("desc", "")).startswith("Epoch"):
            total = kw.get("total")
            if total is None and a:
                try:
                    total = len(a[0])
                except TypeError:
                    total = None
            if isinstance(total, int) and total > 0:
                if kw.get("unit") == "update":
                    monitor.set_updates_per_epoch(total)
                else:
                    monitor.set_updates_per_epoch(math.ceil(total / max(1, int(grad_accum))))
        return tqdm_cls(*a, **kw)

    return epoch_aware_tqdm


def clamp_warmup_updates(warmup: int, total_updates: int) -> int:
    """Guard F5-TTS LinearLR against `warmup >= total_updates` or `< 2` total updates."""
    total_u = int(total_updates)
    if total_u < 2:
        raise ValueError(
            f"Planned training has only {total_u} total update(s); LinearLR requires >= 2 updates. "
            "Increase --epochs or reduce --batch-frames / --grad-accum."
        )
    w = int(warmup)
    if w >= total_u:
        w = min(w, max(1, total_u // 5))
    return max(1, min(w, total_u - 1))


def build_extension_scheduler(
    optimizer,
    remaining_updates: int,
    warmup: int,
    *,
    linear_lr_cls=None,
    sequential_lr_cls=None,
):
    """Build LR scheduler for extended training without LinearLR(total_iters=0) crashes."""
    if linear_lr_cls is None or sequential_lr_cls is None:
        from torch.optim.lr_scheduler import LinearLR, SequentialLR

        linear_lr_cls = linear_lr_cls or LinearLR
        sequential_lr_cls = sequential_lr_cls or SequentialLR

    rem = int(remaining_updates)
    if rem <= 1:
        return linear_lr_cls(optimizer, 1.0, 1e-8, total_iters=1), 0, 1

    warm = max(1, min(int(warmup), rem // 10))
    warm = min(warm, rem - 1)
    decay = rem - warm
    sched = sequential_lr_cls(
        optimizer,
        [
            linear_lr_cls(optimizer, 1e-8, 1.0, total_iters=warm),
            linear_lr_cls(optimizer, 1.0, 1e-8, total_iters=decay),
        ],
        milestones=[warm],
    )
    return sched, warm, decay


def make_load_with_schedule_check(
    trainer,
    orig_load,
    monitor: BudgetMonitor,
    grad_accum: int,
    safe_warmup: int,
    lr: float,
    *,
    linear_lr_cls=None,
    sequential_lr_cls=None,
):
    """Wrap `trainer.load_checkpoint` to capture exact `batches_per_epoch -> updates_per_epoch`,
    record actual start update in `monitor`, and safely rebuild the LR schedule when extending."""

    def total_updates(sched):
        inner = getattr(sched, "scheduler", sched)  # unwrap accelerate's wrapper
        if hasattr(inner, "_milestones") and hasattr(inner, "_schedulers"):
            return inner._milestones[0] + inner._schedulers[1].total_iters
        return int(getattr(inner, "total_iters", 0))

    def load_with_schedule_check(*a, **kw):  # newer f5-tts passes batches_per_epoch
        bpe = kw.get("batches_per_epoch")
        if bpe is None and a and isinstance(a[0], int):
            bpe = a[0]
        exact_upe = _updates_from_batches(bpe, grad_accum)
        if exact_upe is not None:
            monitor.set_updates_per_epoch(exact_upe)

        planned = total_updates(trainer.scheduler)
        start = orig_load(*a, **kw)
        monitor.start_update = int(start or 0)
        monitor.current_update = monitor.start_update
        if start and total_updates(trainer.scheduler) != planned and start < planned:
            remaining = planned - start
            opt = trainer.optimizer
            sched, warm, decay = build_extension_scheduler(
                opt,
                remaining,
                safe_warmup,
                linear_lr_cls=linear_lr_cls,
                sequential_lr_cls=sequential_lr_cls,
            )
            trainer.scheduler = trainer.accelerator.prepare_scheduler(sched)
            peak = opt.param_groups[0].get("initial_lr", lr)
            print(f"Extending training: update {start} -> {planned}; new LR schedule "
                  f"(warm-up {warm}, peak {peak:g}, decay over {decay} updates).", flush=True)
        return start

    return load_with_schedule_check


def _patch_torchaudio_soundfile() -> None:
    """Monkeypatch `torchaudio.load` with `soundfile.read` so CustomDataset.__getitem__
    never fails on torchcodec CUDA-coupling errors."""
    try:
        import soundfile as sf
        import torch
        import torchaudio

        def _sf_load(path, frame_offset: int = 0, num_frames: int = -1, *args, **kwargs):
            start = max(0, int(frame_offset or 0))
            stop = (start + int(num_frames)) if (num_frames is not None and int(num_frames) > 0) else None
            data, sr = sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=True)
            return torch.from_numpy(data.T.copy()), int(sr)

        torchaudio.load = _sf_load
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Subcommand: prepare
# ---------------------------------------------------------------------------
def cmd_prepare(args):
    import soundfile as sf
    from f5_tts.train.datasets.prepare_csv_wavs import prepare_csv_wavs_dir, save_prepped_dataset

    out_dir = Path(args.out or config.dataset.tts_data_dir / f"f5_{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fresh VM resuming a run: restore the voice's vocab first so the vocab check below sees it.
    restore_from_backup(MODEL_DIR_F5 / args.name, Path(args.backup_dir) if args.backup_dir else None)

    args.out_dir = out_dir

    # Strict zero-leakage exclusion index (WAXAL v1 aka-test-00000 + eval_sentences_30 + twi_tts_eval_220).
    excl = None
    if not args.no_leakage_check:
        excl = build_stage3_exclusions(
            waxal_test_file=args.waxal_aka_test_file,
            eval_30_path=args.exclude_eval_30,
            eval_220_path=args.exclude_eval_220,
            extra_files=args.exclude_file,
            load_waxal_test=not args.no_exclude_waxal_test,
            min_sentence_chars=args.min_exclude_sentence_chars,
        )
        print(f"Leakage exclusion active: {excl.source_counts}", flush=True)

    restore_log = []  # (stem, tier, kept) per BibleTTS clip, with --bibletts-text-from
    sources = []
    for p in args.input:
        src_name = "folder:" + str(p)
        st = _new_source_stats()
        df = should_drop_fante(src_name, args.drop_fante)
        sources.append((src_name, lambda p=p, st=st, df=df: folder_rows(Path(p), args, restore_log, st, excl, df),
                        FOLDER_LICENSE, st, df))
    for name in args.source:
        lic = HF_SOURCES[name]["license"]
        if args.commercial_only and "NC" in lic:
            print(f"Skipping {name} ({lic}) because of --commercial-only")
            continue
        st = _new_source_stats()
        df = should_drop_fante(name, args.drop_fante)
        sources.append((name, lambda n=name, st=st, df=df: hf_rows(n, out_dir / "wavs", args, st, excl, df),
                        lic, st, df))
    if not sources:
        sys.exit("error: give at least one --input folder or --source dataset.")

    rows, summary = [], []
    totals = Counter()
    for name, rows_fn, lic, st, df in sources:
        print(f"Reading {name} (drop_fante={df}) ...", flush=True)
        got = []
        for row in rows_fn():
            got.append(row)
            if args.limit and len(got) >= args.limit:  # per source
                break
        rows += got
        final_st = _finalize_source_stats(st)
        hours = round(sum(d for *_, d in got) / 3600, 2)
        summary.append(dict(source=name, license=lic, clips=len(got), hours=hours,
                            drop_fante=df, filter_stats=final_st))
        totals["rows_seen"] += st["rows_seen"]
        totals["dropped_leakage"] += st["dropped_leakage"]
        totals["dropped_fante"] += st["dropped_fante"]
        totals["dropped_duration"] += st["dropped_duration"]
        totals["dropped_undecodable"] += st["dropped_undecodable"]
        totals["kept"] += len(got)
        print(
            f"  {name}: kept {len(got)} clips ({hours} h) from {st['rows_seen']} rows | "
            f"dropped: leakage={st['dropped_leakage']} {dict(st['leakage_by_source'])}, "
            f"fante={st['dropped_fante']}, dur={st['dropped_duration']}, "
            f"undecodable={st['dropped_undecodable']}, empty/non-latin={st['dropped_empty_or_non_latin']}",
            flush=True,
        )
    if not rows:
        sys.exit(f"error: no usable clips between {args.min_sec}-{args.max_sec}s in any source.")

    print(
        f"Prepare totals: kept={totals['kept']} clips ({sum(d for *_, d in rows) / 3600:.2f} h) | "
        f"leakage_dropped={totals['dropped_leakage']} | fante_dropped={totals['dropped_fante']} | "
        f"duration_dropped={totals['dropped_duration']} | undecodable={totals['dropped_undecodable']}",
        flush=True,
    )

    if restore_log:
        with open(out_dir / "bibletts_restore.csv", "w", encoding="utf-8") as f:
            f.write("stem,tier,kept\n")
            f.writelines(f"{s},{t},{k}\n" for s, t, k in restore_log)
        counts = {"tier": dict(Counter(t for _, t, _ in restore_log)),
                  "kept": dict(Counter(k for *_, k in restore_log)),
                  "text_from": str(args.bibletts_text_from),
                  "text_license": "CC-BY-SA-4.0 (Biblica Open Contemporary Bible, eBible.org)"}
        for s in summary:
            if s["source"].startswith("folder:"):
                s["bibletts_restore"] = counts
        print(f"BibleTTS text restore: {counts['tier']} -> {counts['kept']}")

    if args.vocab_from:
        # Training continues from a checkpoint whose text embedding is sized for this vocab.
        # Fold diacritics to known base letters first (ã -> a) so vocab stays compact.
        base_vocab = read_vocab(Path(args.vocab_from))
        fold = fold_map(missing_symbols([t for _, t, _ in rows], base_vocab), base_vocab)
        if fold:
            table = str.maketrans(fold)
            n = sum(any(c in fold for c in t) for _, t, _ in rows)
            rows = [(a, t.translate(table), d) for a, t, d in rows]
            print(f"Folded symbols missing from {args.vocab_from}: {fold} ({n} rows)")

    csv_path = out_dir / "metadata.csv"
    write_metadata_csv(csv_path, rows)

    result, durations, _ = prepare_csv_wavs_dir(str(csv_path))
    if len(result) != len(rows):
        raise RuntimeError(
            f"Arrow dataset row count mismatch after prepare_csv_wavs_dir: "
            f"expected {len(rows)} rows from metadata.csv, got {len(result)} "
            f"(diff={len(rows) - len(result)}). Check metadata.csv quoting and audio files."
        )
    arrow_clips = len(result)
    arrow_hours = round(sum(float(d) for d in durations) / 3600.0, 3)

    # Empty symbol set: F5 writes vocab.txt without an encoding (breaks on Windows),
    # and we write our own below anyway.
    save_prepped_dataset(out_dir, result, durations, set(), is_finetune=False)

    # Overwrite the dataset-only vocab with pretrained vocab + anything new. If this voice
    # already has training checkpoints, reuse ITS vocab so they still load when training
    # resumes (the text embedding size must match).
    voice = MODEL_DIR_F5 / args.name
    resuming = (voice / "vocab.txt").exists() and any(voice.glob("model_*.pt"))
    if args.vocab_from:
        vocab = read_vocab(Path(args.vocab_from))
        extra = missing_symbols([t for _, t, _ in rows], vocab)
        if extra and not args.grow_vocab:
            sys.exit(f"error: symbols {extra} are not in {args.vocab_from} and could not be folded "
                     "(pass --grow-vocab to append them and expand the text embedding on --init-ckpt).")
    else:
        vocab = read_vocab(voice / "vocab.txt" if resuming else pretrained_vocab_path())
        extra = missing_symbols([t for _, t, _ in rows], vocab)
        if resuming and extra:
            print(f"Keeping {voice}/vocab.txt for resume; unseen symbols {extra} map to 'unknown'.")
            extra = []
    with open(out_dir / "vocab.txt", "w", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in vocab + extra))
    print(f"Vocab size: {len(vocab) + len(extra)} (new symbols added: {extra or 'none'})")

    # Record verified Arrow counts in both sources.json and prep_stats.json.
    for s in summary:
        s["dataset_arrow_clips"] = arrow_clips
        s["dataset_arrow_hours"] = arrow_hours
    if len(summary) == 1:
        summary[0]["arrow_clips"] = arrow_clips
        summary[0]["arrow_hours"] = arrow_hours

    chunking_summary = next(
        (s["filter_stats"]["chunking"] for s in summary if "chunking" in s.get("filter_stats", {})),
        None,
    )

    # Record what the voice was trained on: the strictest license applies to the model.
    write_json_atomic(out_dir / "sources.json", summary)
    prep_stats_obj = {
        "name": args.name,
        "total_clips": arrow_clips,
        "total_hours": arrow_hours,
        "arrow_clips": arrow_clips,
        "arrow_hours": arrow_hours,
        "vocab_size": len(vocab) + len(extra),
        "vocab_added": extra,
        "exclusion_sources": excl.source_counts if excl else {},
        "totals": dict(totals),
        "sources": summary,
    }
    if chunking_summary is not None:
        prep_stats_obj["chunking"] = chunking_summary
    write_json_atomic(out_dir / "prep_stats.json", prep_stats_obj)

    # Reference clip (sets the output voice): from the FIRST source that produced
    # clips, closest to 8 s, so list your cleanest single-speaker source first.
    first_n = next(s["clips"] for s in summary if s["clips"])
    ref_audio, ref_text, _ = min(rows[:first_n], key=lambda r: abs(r[2] - 8))
    data, sr = sf.read(ref_audio)
    sf.write(out_dir / "ref.wav", data, sr)
    (out_dir / "ref.txt").write_text(ref_text, encoding="utf-8")
    print(f"Prepared {arrow_clips} clips ({arrow_hours:.2f} h verified in Arrow) in {out_dir}")


# ---------------------------------------------------------------------------
# Checkpoint initialization & embedding growth
# ---------------------------------------------------------------------------
def expand_embeddings(src: str, dst: Path, n_new: int):
    """Copy the pretrained safetensors checkpoint, growing the text embedding by n_new rows."""
    import torch
    from safetensors.torch import load_file, save_file

    sd = load_file(src, device="cpu")
    old = sd[EMBED_KEY]
    sd[EMBED_KEY] = torch.cat([old, torch.randn(n_new, old.size(1)) * old.std()])
    save_file(sd, str(dst))


def _load_ckpt_cpu(src: Path) -> dict:
    import torch

    if src.suffix == ".safetensors":
        from safetensors.torch import load_file

        return {"ema_model_state_dict": load_file(str(src), device="cpu")}
    try:
        return torch.load(src, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(src, map_location="cpu", weights_only=False)


def init_from_checkpoint(
    src: Path,
    dst: Path,
    n_vocab: int,
    old_vocab: list[str] | None = None,
    new_vocab: list[str] | None = None,
    seed: int = 42,
) -> dict:
    """Warm-start a new run from another voice's trained weights (e.g. F5 v2 model_backup_a.pt):
    - Keeps ONLY its EMA weights (what inference uses), saved as a pretrained_* file so F5
      begins cleanly at epoch 0 / update 0 with a fresh optimizer and LR schedule.
    - Preserves text-embedding rows identically when sizes match; grows the text embedding
      cleanly when the new vocab appends extra symbols (verifying vocab prefix alignment if
      old_vocab & new_vocab are provided). Refuses to shrink.
    """
    import torch

    ck = _load_ckpt_cpu(Path(src))
    if "ema_model_state_dict" in ck:
        ema = dict(ck["ema_model_state_dict"])
    elif "model_state_dict" in ck:
        ema = {f"ema_model.{k}" if not k.startswith("ema_model.") else k: v
               for k, v in ck["model_state_dict"].items()}
    else:
        ema = dict(ck)

    if EMBED_KEY not in ema:
        sys.exit(f"error: {src} does not contain expected embedding key {EMBED_KEY!r}")

    old_embed = ema[EMBED_KEY]
    old_rows = int(old_embed.shape[0])
    target_rows = int(n_vocab) + 1  # F5's text embedding has one extra row (index-0 filler)
    if old_vocab is not None and len(old_vocab) + 1 != old_rows:
        sys.exit(
            f"error: init vocab has {len(old_vocab)} symbols (needs {len(old_vocab) + 1} rows) "
            f"but {src} has {old_rows} text-embedding rows."
        )
    if old_vocab is not None and new_vocab is not None:
        if len(new_vocab) < len(old_vocab) or new_vocab[: len(old_vocab)] != old_vocab:
            sys.exit(
                f"error: dataset vocab ({len(new_vocab)} symbols) does not preserve the "
                f"init checkpoint's vocab prefix ({len(old_vocab)} symbols). "
                "Re-run `prepare` with --vocab-from <init_vocab.txt> [--grow-vocab]."
            )
    if old_rows > target_rows:
        sys.exit(
            f"error: {src} has {old_rows} text-embedding rows; this vocab only has {target_rows} "
            "(cannot shrink). Prepare with --vocab-from that voice's vocab.txt."
        )
    grown = target_rows - old_rows
    if grown > 0:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        std = float(old_embed.float().std()) or 0.02
        extra_rows = torch.randn((grown, old_embed.shape[1]), generator=gen, dtype=old_embed.dtype) * std
        ema[EMBED_KEY] = torch.cat([old_embed, extra_rows], dim=0)
    # Reset EMA internal step counter so update/epoch counters start cleanly at 0.
    if "step" in ema:
        ema["step"] = torch.tensor(0)

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ema_model_state_dict": ema}, f"{dst}.tmp")
    os.replace(f"{dst}.tmp", dst)
    print(
        f"Warm-started from {src} (EMA weights, {old_rows} -> {target_rows} embedding rows, "
        f"grown={grown}, epoch/update reset to 0) -> {dst}",
        flush=True,
    )
    return {"old_rows": old_rows, "new_rows": target_rows, "grown": grown}


def resolve_train_start_mode(
    ckpt_dir: Path,
    backup_dir: Path | None,
    init_ckpt: Path | None,
    resume: bool,
) -> str:
    """Decide cleanly between mid-run `--resume`, fresh `--init-ckpt` warm-start, or
    fresh `pretrained` start so `--init-ckpt` and `--resume` never confuse each other."""
    if resume:
        restored = restore_from_backup(ckpt_dir, backup_dir)
        if restored is not None or any(ckpt_dir.glob("model_*.pt")):
            return "resume"
        if init_ckpt is not None:
            print(f"[train] --resume set but no round checkpoint in {ckpt_dir} or {backup_dir}; "
                  f"warm-starting from --init-ckpt {init_ckpt}", flush=True)
            return "init_ckpt"
        sys.exit(
            f"error: --resume requested but no complete checkpoint found in {ckpt_dir}"
            + (f" or {backup_dir}" if backup_dir else "")
            + ". Pass --init-ckpt for a first run or remove --resume."
        )

    # Not --resume: never silently continue an older round checkpoint.
    if any(ckpt_dir.glob("model_*.pt")):
        sys.exit(
            f"error: {ckpt_dir} already contains model_*.pt checkpoints. "
            "Pass --resume to continue that run, or choose a fresh --out directory."
        )
    if init_ckpt is not None:
        return "init_ckpt"
    return "pretrained"


def _gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------
# Subcommand: train
# ---------------------------------------------------------------------------
def cmd_train(args):
    import torch
    from cached_path import cached_path
    from datasets import Dataset
    from f5_tts.model import CFM, DiT, Trainer
    from f5_tts.model.dataset import CustomDataset

    data_dir = Path(args.data or config.dataset.tts_data_dir / f"f5_{args.name}")
    ckpt_dir = Path(args.out or MODEL_DIR_F5 / args.name)
    if not (data_dir / "raw.arrow").exists():
        sys.exit(f"error: {data_dir} has no raw.arrow — run `prepare` first.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backup = Path(args.backup_dir) if args.backup_dir else None
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else None

    mode = resolve_train_start_mode(ckpt_dir, backup, init_ckpt, resume=args.resume)
    vocab = read_vocab(data_dir / "vocab.txt")

    if mode == "init_ckpt":
        if not init_ckpt or not init_ckpt.exists():
            sys.exit(f"error: --init-ckpt not found: {init_ckpt}")
        # Remove any stale pretrained_* files so F5 loads this exact warm-start file.
        for stale in ckpt_dir.glob("pretrained_*"):
            stale.unlink(missing_ok=True)
        init_vocab_path = Path(args.init_vocab) if args.init_vocab else (init_ckpt.parent / "vocab.txt")
        old_vocab = read_vocab(init_vocab_path) if init_vocab_path.exists() else None
        init_from_checkpoint(init_ckpt, ckpt_dir / "pretrained_init.pt", len(vocab),
                             old_vocab=old_vocab, new_vocab=vocab)
    elif mode == "pretrained":
        if not any(ckpt_dir.glob("pretrained_*")):
            n_new = len(vocab) - len(read_vocab(pretrained_vocab_path()))
            src = str(cached_path(PRETRAINED_CKPT))
            dst = ckpt_dir / "pretrained_model_1250000.safetensors"
            if n_new > 0:
                expand_embeddings(src, dst, n_new)
            else:
                shutil.copy2(src, dst)
    else:
        print(f"[train] resuming from existing round checkpoint in {ckpt_dir}", flush=True)

    # Ship what inference needs next to the checkpoints.
    for name in ("vocab.txt", "ref.wav", "ref.txt", "sources.json"):
        if (data_dir / name).exists():
            shutil.copy2(data_dir / name, ckpt_dir / name)

    durations = json.loads((data_dir / "duration.json").read_text(encoding="utf-8"))["duration"]
    est_upe = estimate_updates_per_epoch(durations, args.batch_frames, args.grad_accum)
    safe_warmup = clamp_warmup_updates(args.warmup, est_upe * max(1, int(args.epochs)))
    if safe_warmup != args.warmup:
        print(
            f"[train] Clamped --warmup from {args.warmup} to {safe_warmup} "
            f"(estimated total updates: {est_upe * args.epochs})",
            flush=True,
        )

    model = CFM(
        transformer=DiT(**DIT_CFG, text_num_embeds=len(vocab), mel_dim=MEL["n_mel_channels"]),
        mel_spec_kwargs=MEL,
        vocab_char_map={c: i for i, c in enumerate(vocab)},
    )
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    trainer = Trainer(
        model, args.epochs, args.lr,
        num_warmup_updates=safe_warmup,
        save_per_updates=args.save_every,
        last_per_updates=args.save_every // 4 or 1,
        keep_last_n_checkpoints=args.keep_checkpoints,
        checkpoint_path=str(ckpt_dir),
        batch_size_per_gpu=args.batch_frames,
        batch_size_type="frame",
        max_samples=64,
        grad_accumulation_steps=args.grad_accum,
        logger=args.logger,
        wandb_project="ghana-f5-tts",
        wandb_run_name=args.name,
        accelerate_kwargs={"mixed_precision": "bf16" if bf16 else "no"},
        ema_kwargs=dict(beta=args.ema_beta),
    )

    monitor = BudgetMonitor(
        cu_cap=args.cu_cap,
        cu_per_hour=args.cu_per_hour,
        cu_spent_before=args.cu_spent_before,
        cu_reserve=args.cu_reserve,
        max_minutes=args.max_minutes,
        probe_updates=args.probe_updates,
        updates_per_epoch=est_upe,
        planned_epochs=args.epochs,
        start_update=0,
    )

    # Write checkpoints to a temp file and rename into place, so stopping training mid-save
    # (a 5 GB write, slow on Drive) can never leave a half-written model_last.pt behind.
    save = trainer.accelerator.save
    drive = DriveBackup(ckpt_dir, backup, args.backup_every) if backup else None

    import f5_tts.model.trainer as f5_trainer

    tqdm_cls = f5_trainer.tqdm
    f5_trainer.tqdm = make_epoch_aware_tqdm(tqdm_cls, monitor, args.grad_accum)

    def atomic_save(obj, f, **kw):
        save(obj, f"{f}.tmp", **kw)
        os.replace(f"{f}.tmp", f)
        if drive and str(f).endswith("model_last.pt"):
            drive.maybe()

    trainer.accelerator.save = atomic_save

    # Continuing a finished run with more --epochs: adjust LR schedule if planned length changed,
    # capture exact batches_per_epoch -> updates_per_epoch, and record actual start update.
    trainer.load_checkpoint = make_load_with_schedule_check(
        trainer, trainer.load_checkpoint, monitor, args.grad_accum, safe_warmup, args.lr
    )

    # Hook ema_model.update (called once per synced optimizer update by F5 Trainer)
    # to measure real step/s and enforce --probe-updates, --max-minutes and --cu-cap.
    orig_ema_update = trainer.ema_model.update

    def monitored_ema_update(*a, **kw):
        res = orig_ema_update(*a, **kw)
        monitor.on_update()
        return res

    trainer.ema_model.update = monitored_ema_update

    _patch_torchaudio_soundfile()
    dataset = CustomDataset(Dataset.from_file(str(data_dir / "raw.arrow")), durations=durations, **MEL)
    stop_reason = "completed"
    try:
        trainer.train(dataset, num_workers=args.workers, resumable_with_seed=666)
    except _StopTraining as st:
        stop_reason = st.reason
        print(f"[train] clean stop at update {monitor.current_update}: {stop_reason}", flush=True)
        if trainer.is_main:
            trainer.save_checkpoint(monitor.current_update, last=True)
    finally:
        f5_trainer.tqdm = tqdm_cls

    summary = monitor.projection(stop_reason=stop_reason, gpu_name=_gpu_name())
    summary["mode"] = mode
    summary["init_ckpt"] = str(init_ckpt) if init_ckpt else None
    summary["data_dir"] = str(data_dir)
    summary["ckpt_dir"] = str(ckpt_dir)
    write_json_atomic(ckpt_dir / "train_summary.json", summary)
    if args.probe_updates > 0:
        write_json_atomic(ckpt_dir / "probe_projection.json", summary)
        print(f"[probe] {json.dumps(summary, indent=2)}", flush=True)
    else:
        print(f"[train] summary: {json.dumps(summary, indent=2)}", flush=True)

    if drive:
        drive.maybe(now=True, block=True)  # final atomic Drive backup (model + summaries)
    print(f"Done ({stop_reason}). Checkpoints in {ckpt_dir} (inference loads model_last.pt).")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="Audio folders / HF datasets -> F5 dataset")
    pp.add_argument("--input", action="append", default=[],
                    help="Folder of audio + same-name .txt files, e.g. extracted BibleTTS (repeatable)")
    pp.add_argument("--source", action="append", default=[], choices=sorted(HF_SOURCES),
                    help="Hugging Face dataset to load (repeatable)")
    pp.add_argument("--commercial-only", action="store_true",
                    help="Drop non-commercial (NC) sources")
    pp.add_argument("--name", default="twi", help="Dataset/voice name (default: twi)")
    pp.add_argument("--out", help="Output dir (default: data/processed/tts/f5_<name>)")
    pp.add_argument("--min-sec", type=float, default=1.0)
    pp.add_argument("--max-sec", type=float, default=30.0)
    pp.add_argument("--backup-dir", help="Drive folder with this voice's backups (restores its vocab on resume)")
    pp.add_argument("--limit", type=int, default=0,
                    help="Max clips per source (0 = all); use ~200 for a smoke run")
    pp.add_argument("--bibletts-text-from",
                    help="eBible VPL text (e.g. twiasante_vpl.txt): give each --input BibleTTS clip its verse "
                         "with ɛ/ɔ and punctuation restored (see restore_bible_text)")
    pp.add_argument("--bibletts-unmatched", choices=["drop", "stripped"], default="drop",
                    help="Clips whose verse can't be matched word for word: drop (default) or keep the stripped text")
    pp.add_argument("--bibletts-keep-digits", action="store_true",
                    help="Keep restored verses with numerals (default: drop; the audio reads them as Twi words)")
    pp.add_argument("--copy-folder-audio", action="store_true",
                    help="Write 24 kHz FLAC copies of restored BibleTTS clips into <out>/wavs (self-contained dataset)")
    pp.add_argument("--vocab-from",
                    help="Use this vocab.txt (e.g. the voice you will --init-ckpt from); foldable diacritics are "
                         "mapped to base letters")
    pp.add_argument("--grow-vocab", action="store_true",
                    help="With --vocab-from, append remaining unseen symbols instead of failing (for --init-ckpt)")
    pp.add_argument("--drop-fante", action=argparse.BooleanOptionalAction, default=None,
                    help="Filter Fante rows using high-precision lexical markers (default: enabled for "
                         "waxal_aka_asr, disabled for other sources)")
    pp.add_argument("--waxal-aka-train-files", nargs="*",
                    help="Override WAXAL v1 aka-train parquet paths (local files for offline/smoke tests)")
    pp.add_argument("--waxal-aka-test-file",
                    help="Override WAXAL v1 aka-test-00000.parquet path for leakage exclusion")
    pp.add_argument("--waxal-twi-clean-chunk", action="store_true", default=False,
                    help="Clean & CTC-forced-align chunk google/WaxalNLP twi_tts (<=20s, click trim, -24 dBFS)")
    pp.add_argument("--waxal-twi-chunk-max-sec", type=float, default=20.0,
                    help="Max padded chunk duration in seconds for --waxal-twi-clean-chunk (default: 20.0)")
    pp.add_argument("--waxal-twi-max-ctc-cer", type=float, default=0.45,
                    help="Max greedy romanized CTC CER to keep a chunk (default: 0.45)")
    pp.add_argument("--waxal-twi-target-rms-dbfs", type=float, default=-24.0,
                    help="Target active speech RMS in dBFS for --waxal-twi-clean-chunk (default: -24.0)")
    pp.add_argument("--waxal-twi-align-device", type=str, default="auto",
                    help="Device for MMSForcedAligner during --waxal-twi-clean-chunk (default: auto)")
    pp.add_argument("--waxal-twi-files", nargs="*",
                    help="Override google/WaxalNLP twi_tts parquet paths (local files for offline/smoke tests)")
    pp.add_argument("--exclude-eval-30", default=str(DEFAULT_EVAL_30_PATH),
                    help="Path to 30 tone-gate sentences JSON for leakage exclusion")
    pp.add_argument("--exclude-eval-220", default=str(DEFAULT_EVAL_220_PATH),
                    help="Path to 220 voice-eval sentences TSV for leakage exclusion")
    pp.add_argument("--exclude-file", action="append", default=[],
                    help="Additional exclusion text file (.json/.tsv/.csv/.parquet/.txt; repeatable)")
    pp.add_argument("--min-exclude-sentence-chars", type=int, default=25,
                    help="Minimum normalized sentence length for constituent-sentence leakage exclusion (default: 25)")
    pp.add_argument("--no-exclude-waxal-test", action="store_true",
                    help="Skip downloading WAXAL aka-test-00000.parquet when --waxal-aka-test-file is unset")
    pp.add_argument("--no-leakage-check", action="store_true",
                    help="Disable leakage exclusion checks (non-Twi / debugging only)")

    tp = sub.add_parser("train", help="Fine-tune F5TTS_v1_Base")
    tp.add_argument("--name", default="twi")
    tp.add_argument("--data", help="Prepared dataset dir (default: data/processed/tts/f5_<name>)")
    tp.add_argument("--out", help="Checkpoint dir (default: models/tts_f5/<name>)")
    tp.add_argument("--epochs", type=int, default=20)
    tp.add_argument("--lr", type=float, default=1e-5)
    tp.add_argument("--warmup", type=int, default=1000, help="Warmup updates")
    tp.add_argument("--batch-frames", type=int, default=4000,
                    help="Mel frames per GPU batch (~4000 fits 24 GB; ~8000 fits A100)")
    tp.add_argument("--grad-accum", type=int, default=2)
    tp.add_argument("--save-every", type=int, default=2000, help="Save a numbered checkpoint every N updates")
    tp.add_argument("--keep-checkpoints", type=int, default=0,
                    help="Numbered checkpoints to keep besides model_last.pt (0 = none; each ~5 GB)")
    tp.add_argument("--backup-dir", help="Back up checkpoints here (e.g. a Drive folder); atomic rotating slots")
    tp.add_argument("--backup-every", type=float, default=30.0,
                    help="Minutes between Drive backups (default 30, not more often; final backup on stop/done)")
    tp.add_argument("--ema-beta", type=float, default=0.999,
                    help="EMA decay per EMA update (one every 10 updates); averages over about 10/(1-beta) updates")
    tp.add_argument("--init-ckpt", "--init-from", dest="init_ckpt",
                    help="Warm-start from another voice's checkpoint (EMA weights) at update 0 / epoch 0 with a "
                         "fresh optimizer & LR schedule (e.g. F5 v2 model_backup_a.pt), growing vocab if needed")
    tp.add_argument("--init-vocab",
                    help="Optional vocab.txt for --init-ckpt to verify prefix alignment (default: alongside --init-ckpt)")
    tp.add_argument("--resume", action="store_true",
                    help="Resume mid-run from newest local/Drive round checkpoint (distinct from --init-ckpt; "
                         "if combined with --init-ckpt and no round checkpoint exists yet, warm-starts from --init-ckpt)")
    tp.add_argument("--cu-cap", type=float, default=40.0,
                    help="Stop training cleanly with final atomic backup before exceeding this CU cap (0 = off)")
    tp.add_argument("--cu-per-hour", type=float, default=9.6,
                    help="Colab CU billing rate per GPU hour (default: 9.6 for A100-40GB; L4: 2.73; A100-80GB: 13.1)")
    tp.add_argument("--cu-spent-before", type=float, default=0.0,
                    help="CU already spent earlier in this run/session (included in --cu-cap accounting)")
    tp.add_argument("--cu-reserve", type=float, default=1.5,
                    help="CU held back for final Drive backup and post-training eval (default: 1.5)")
    tp.add_argument("--max-minutes", type=float, default=0.0,
                    help="Optional wall-clock limit in minutes for this run (0 = off)")
    tp.add_argument("--probe-updates", type=int, default=0,
                    help="Stop after N optimizer updates, save checkpoint, and write probe_projection.json (e.g. 50)")
    tp.add_argument("--workers", type=int, default=4)
    tp.add_argument("--logger", choices=["wandb", "tensorboard"], default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    (cmd_prepare if args.cmd == "prepare" else cmd_train)(args)


if __name__ == "__main__":
    main()
