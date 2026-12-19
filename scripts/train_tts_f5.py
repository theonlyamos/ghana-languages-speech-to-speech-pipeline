#!/usr/bin/env python
"""
train_tts_f5.py — fine-tune F5-TTS (v1 Base) into a natural Twi (or Ewe) voice.

Two steps:

  prepare  Audio/text folders (e.g. BibleTTS) and/or Hugging Face datasets
           (WAXAL, Loud Lounge, Twi Multi-Speaker; see HF_SOURCES) -> one F5
           dataset (raw.arrow, duration.json, vocab.txt), a reference clip
           (ref.wav / ref.txt) and sources.json listing each source's license.
  train    Fine-tune the pretrained F5TTS_v1_Base checkpoint on that dataset.

The pretrained F5 vocab already contains the open e/o and eng letters used in
Twi/Ewe. Any other character in your data (e.g. tone-marked vowels) is appended to the vocab and the text embedding is
grown to match, so no symbol is silently mapped to "unknown".

Examples:
  python scripts/train_tts_f5.py prepare --name twi --input data/raw/bibletis/asante_twi \
      --source waxal_twi --source loud_lounge --source twi_multispeaker
  python scripts/train_tts_f5.py train --name twi --epochs 20
  python scripts/infer.py --task speak --text "Maakye, wo ho te sen?" --output twi.wav

Needs: pip install f5-tts   (and a CUDA GPU with ~24 GB for training)
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from importlib.resources import files
from pathlib import Path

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


def pretrained_vocab_path() -> Path:
    # The Emilia vocab the pretrained model was trained with; shipped in the wheel.
    return Path(str(files("f5_tts").joinpath("infer/examples/vocab.txt")))


def read_vocab(path: Path) -> list:
    # One symbol per line; F5 reads line[:-1], so index 0 must be the space.
    with open(path, encoding="utf-8") as f:
        return [line[:-1] for line in f]


# Look-alikes typed in place of the Twi/Ewe letters (seen in the HF transcripts), and
# curly quotes; mapped so each sound has one symbol, matching what users will type.
LOOKALIKES = str.maketrans({
    "ε": "ɛ", "Ε": "Ɛ", "ϵ": "ɛ",          # Greek epsilon -> open e
    "ͻ": "ɔ", "ↄ": "ɔ", "Ↄ": "Ɔ", "ᴐ": "ɔ",  # reversed c / small-cap o -> open o
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "ʼ": "'",  # modifier apostrophe (n'ani etc. in the eBible Twi text)
})


def normalize(text: str) -> str:
    # NFC so "e" + combining accent and the precomposed letter are the same symbol.
    return " ".join(unicodedata.normalize("NFC", text).translate(LOOKALIKES).split())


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


# Hugging Face sources, by name. "keep" filters rows before any audio is decoded.
# Multi-speaker data is fine: F5 is a voice-cloning model, so the output voice
# comes from the reference clip, while extra speakers teach it Twi rhythm/prosody.
HF_SOURCES = {
    # Studio voice actors, phonetically balanced scripts (Google WAXAL, Univ. of Ghana).
    "waxal_twi": dict(repo="google/WaxalNLP", config="twi_tts", text="text",
                      splits=("train", "validation", "test"), license="CC-BY-4.0"),
    "waxal_fante": dict(repo="google/WaxalNLP", config="fat_tts", text="text",
                        splits=("train", "validation", "test"), license="CC-BY-4.0"),
    "waxal_ewe": dict(repo="google/WaxalNLP", config="ewe_tts", text="text",
                      splits=("train", "validation", "test"), license="CC-BY-4.0"),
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


def folder_rows(root: Path, args, log=None):
    """Clips from an audio + .txt folder. With --bibletts-text-from, each clip's text is
    replaced by its restored eBible verse; `log` collects one (stem, tier, kept) per clip."""
    import soundfile as sf

    verses = read_vpl(Path(args.bibletts_text_from)) if getattr(args, "bibletts_text_from", None) else None
    if verses is None:
        for audio, text in find_pairs(root):
            dur = sf.info(str(audio)).duration
            if args.min_sec <= dur <= args.max_sec:
                yield audio.resolve().as_posix(), text, dur
        return

    wav_dir = Path(args.out_dir) / "wavs" / "bibletts" if args.copy_folder_audio else None
    for audio in sorted(p for ext in ("*.flac", "*.wav") for p in root.rglob(ext)):
        txt = audio.with_suffix(".txt")
        if not txt.exists():
            continue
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
        if text and not args.min_sec <= dur <= args.max_sec:
            text, keep = None, "drop_duration"
        if log is not None:
            log.append((audio.stem, tier, keep))
        if not text:
            continue
        path = audio.resolve().as_posix()
        if wav_dir is not None:
            path = copy_resampled(audio, wav_dir / f"{audio.stem}.flac")
        yield path, text, dur


def copy_resampled(src: Path, dst: Path) -> str:
    """24 kHz mono FLAC copy (F5's rate; a third of BibleTTS's 48 kHz size), so the
    prepared folder is self-contained and can be moved to Drive."""
    import soundfile as sf
    import torch
    import torchaudio

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.mean(axis=1))
        if sr != MEL["target_sample_rate"]:
            wav = torchaudio.functional.resample(wav, sr, MEL["target_sample_rate"])
        sf.write(f"{dst}.tmp.flac", wav.numpy(), MEL["target_sample_rate"])
        os.replace(f"{dst}.tmp.flac", dst)
    return dst.resolve().as_posix()


def hf_rows(name: str, wav_dir: Path, args):
    """Stream a Hugging Face dataset, writing kept clips as 24 kHz mono FLAC files."""
    import io

    import soundfile as sf
    import torch
    import torchaudio
    from datasets import Audio, load_dataset

    src = HF_SOURCES[name]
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

    for split in src["splits"]:
        for i, r in rows_with_retry(split):
            text = normalize(r[src["text"]] or "")
            if not text or not is_latin_text(text) or not keep(r) or not r["audio"].get("bytes"):
                continue
            data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            dur = len(data) / sr
            if not args.min_sec <= dur <= args.max_sec:
                continue
            wav = torch.from_numpy(data.mean(axis=1))
            if sr != MEL["target_sample_rate"]:  # F5 trains at 24 kHz; also halves disk vs 48 kHz
                wav = torchaudio.functional.resample(wav, sr, MEL["target_sample_rate"])
            # FLAC: lossless and about half the size of WAV (~20 GB saved on the full Twi set).
            path = wav_dir / f"{name}_{split}_{i:07d}.flac"
            sf.write(path, wav.numpy(), MEL["target_sample_rate"])
            yield path.resolve().as_posix(), text, dur


def missing_symbols(texts, vocab) -> list:
    have = set(vocab)
    return sorted({c for t in texts for c in t} - have)


def fold_map(symbols, vocab) -> dict:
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
# epoch, model_last.pt is copied
# to --backup-dir, alternating between two slot files. Each copy goes to a temp file
# next to the slot and is renamed over it only once complete, so a VM that dies
# mid-copy leaves the slot's previous checkpoint intact (overwriting the slot in place
# left it half-written on a death). The cost: each replaced 5 GB copy goes to the
# Drive trash, where it uses quota for 30 days (in-place overwrites kept the same
# amount as old revisions). Two slots mean one is always complete as well.
# ---------------------------------------------------------------------------
BACKUP_SLOTS = ("model_backup_a.pt", "model_backup_b.pt")
SMALL_FILES = ("vocab.txt", "ref.wav", "ref.txt", "sources.json")


def is_complete_ckpt(path: Path) -> bool:
    import zipfile

    try:
        return zipfile.is_zipfile(path) and any(n.endswith("data.pkl") for n in zipfile.ZipFile(path).namelist())
    except OSError:
        return False


def replace_atomically(src: Path, dst: Path):
    """Copy src to a temp file beside dst, then rename it over dst (dst is never half-written)."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)  # a leftover .tmp from a dead VM is simply overwritten
    try:
        os.replace(tmp, dst)
    except OSError:
        # In case the Drive mount refuses to rename over an existing file: the other
        # slot still holds a complete checkpoint during this short gap.
        dst.unlink(missing_ok=True)
        os.replace(tmp, dst)


def restore_from_backup(voice: Path, backup: Path):
    """On a fresh VM, bring the voice's small files and newest good checkpoint back."""
    if not backup or not backup.exists():
        return
    voice.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        if (backup / name).exists() and not (voice / name).exists():
            shutil.copy2(backup / name, voice / name)
    if any(voice.glob("model_*.pt")):
        return  # this VM already has (newer) local progress
    # model_last.pt: written there directly by older versions of this script.
    found = [backup / n for n in (*BACKUP_SLOTS, "model_last.pt") if (backup / n).exists()]
    good = [f for f in sorted(found, key=lambda f: f.stat().st_mtime, reverse=True) if is_complete_ckpt(f)]
    if good:
        print(f"Restoring {good[0]} -> {voice / 'model_last.pt'} ...")
        shutil.copyfile(good[0], voice / "model_last.pt")


class DriveBackup:
    def __init__(self, voice: Path, backup: Path, every_min: float):
        self.voice, self.backup, self.every = voice, backup, every_min * 60
        self.last, self.slot, self.thread = time.time(), 0, None
        backup.mkdir(parents=True, exist_ok=True)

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
        snap = self.voice / "model_backup_snapshot.pt"
        snap.unlink(missing_ok=True)
        os.link(src, snap)
        dst = self.backup / BACKUP_SLOTS[self.slot]
        self.slot, self.last = 1 - self.slot, time.time()

        def copy():
            replace_atomically(snap, dst)
            snap.unlink(missing_ok=True)
            for name in SMALL_FILES:
                if (self.voice / name).exists():
                    shutil.copyfile(self.voice / name, self.backup / name)
            print(f"Backed up model_last.pt to {dst}")

        self.thread = threading.Thread(target=copy, daemon=True)
        self.thread.start()
        if block:
            self.thread.join()


def cmd_prepare(args):
    import soundfile as sf
    from f5_tts.train.datasets.prepare_csv_wavs import prepare_csv_wavs_dir, save_prepped_dataset

    out_dir = Path(args.out or config.dataset.tts_data_dir / f"f5_{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fresh VM resuming a run: restore the voice's vocab first so the vocab check below sees it.
    restore_from_backup(MODEL_DIR_F5 / args.name, Path(args.backup_dir) if args.backup_dir else None)

    args.out_dir = out_dir
    restore_log = []  # (stem, tier, kept) per BibleTTS clip, with --bibletts-text-from
    sources = [("folder:" + str(p), lambda p=p: folder_rows(Path(p), args, restore_log), FOLDER_LICENSE)
               for p in args.input]
    for name in args.source:
        lic = HF_SOURCES[name]["license"]
        if args.commercial_only and "NC" in lic:
            print(f"Skipping {name} ({lic}) because of --commercial-only")
            continue
        sources.append((name, lambda n=name: hf_rows(n, out_dir / "wavs", args), lic))
    if not sources:
        sys.exit("error: give at least one --input folder or --source dataset.")

    rows, summary = [], []
    for name, rows_fn, lic in sources:
        print(f"Reading {name} ...")
        got = []
        for row in rows_fn():
            got.append(row)
            if args.limit and len(got) >= args.limit:  # per source
                break
        rows += got
        summary.append(dict(source=name, license=lic, clips=len(got),
                            hours=round(sum(d for *_, d in got) / 3600, 2)))
        print(f"  {len(got)} clips, {summary[-1]['hours']} h")
    if not rows:
        sys.exit(f"error: no usable clips between {args.min_sec}-{args.max_sec}s in any source.")

    if restore_log:
        from collections import Counter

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
        # F5 maps a symbol it doesn't know to index 0, the SPACE, so unseen letters would
        # become word breaks: fold them to a known base letter (ã -> a) or stop.
        base_vocab = read_vocab(Path(args.vocab_from))
        fold = fold_map(missing_symbols([t for _, t, _ in rows], base_vocab), base_vocab)
        if fold:
            table = str.maketrans(fold)
            n = sum(any(c in fold for c in t) for _, t, _ in rows)
            rows = [(a, t.translate(table), d) for a, t, d in rows]
            print(f"Folded symbols missing from {args.vocab_from}: {fold} ({n} rows)")

    csv_path = out_dir / "metadata.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        # F5's reader splits on "|" with no escaping, so keep it out of the text.
        f.write("audio_file|text\n")
        f.writelines(f"{a}|{t.replace('|', ',')}\n" for a, t, _ in rows)

    result, durations, _ = prepare_csv_wavs_dir(str(csv_path))
    # Empty symbol set: F5 writes vocab.txt without an encoding (breaks on Windows),
    # and we write our own below anyway.
    save_prepped_dataset(out_dir, result, durations, set(), is_finetune=False)

    # Overwrite the dataset-only vocab with pretrained vocab + anything new. If this voice
    # already has training checkpoints, reuse ITS vocab so they still load when training
    # resumes (the text embedding size must match).
    voice = MODEL_DIR_F5 / args.name
    resuming = (voice / "vocab.txt").exists() and any(voice.glob("model_*.pt"))
    if args.vocab_from:
        vocab, resuming = read_vocab(Path(args.vocab_from)), True
    else:
        vocab = read_vocab(voice / "vocab.txt" if resuming else pretrained_vocab_path())
    extra = missing_symbols([t for _, t, _ in rows], vocab)
    if args.vocab_from and extra:
        sys.exit(f"error: symbols {extra} are not in {args.vocab_from} and could not be folded.")
    if resuming and extra:
        print(f"Keeping {voice}/vocab.txt for resume; unseen symbols {extra} map to 'unknown'.")
        extra = []
    with open(out_dir / "vocab.txt", "w", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in vocab + extra))
    print(f"New symbols added to vocab: {extra or 'none'}")

    # Record what the voice was trained on: the strictest license applies to the model.
    (out_dir / "sources.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reference clip (sets the output voice): from the FIRST source that produced
    # clips, closest to 8 s, so list your cleanest single-speaker source first.
    # (Empty sources add no rows, so that source's clips start at rows[0].)
    first_n = next(s["clips"] for s in summary if s["clips"])
    ref_audio, ref_text, _ = min(rows[:first_n], key=lambda r: abs(r[2] - 8))
    data, sr = sf.read(ref_audio)
    sf.write(out_dir / "ref.wav", data, sr)
    (out_dir / "ref.txt").write_text(ref_text, encoding="utf-8")
    print(f"Prepared {len(rows)} clips ({sum(d for *_, d in rows) / 3600:.1f} h) in {out_dir}")


def expand_embeddings(src: str, dst: Path, n_new: int):
    """Copy the pretrained checkpoint, growing the text embedding by n_new rows."""
    import torch
    from safetensors.torch import load_file, save_file

    sd = load_file(src, device="cpu")
    old = sd[EMBED_KEY]
    sd[EMBED_KEY] = torch.cat([old, torch.randn(n_new, old.size(1)) * old.std()])
    save_file(sd, str(dst))


def init_from_checkpoint(src: Path, dst: Path, n_vocab: int):
    """Start a new run from another voice's trained weights: keep only its EMA weights (what
    inference uses), saved as a pretrained_* file, so F5 begins at update 0 with a fresh
    optimizer and LR schedule instead of resuming that run's finished schedule."""
    import torch

    ema = torch.load(src, map_location="cpu", weights_only=True)["ema_model_state_dict"]
    rows = ema[EMBED_KEY].shape[0]
    if rows != n_vocab + 1:  # F5's text embedding has one extra row (index-0 filler)
        sys.exit(f"error: {src} has {rows} text-embedding rows; this vocab needs {n_vocab + 1}. "
                 "Prepare with --vocab-from that voice's vocab.txt.")
    torch.save({"ema_model_state_dict": ema}, f"{dst}.tmp")
    os.replace(f"{dst}.tmp", dst)
    print(f"Initialised from {src} (EMA weights, {rows} embedding rows) -> {dst}")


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
    restore_from_backup(ckpt_dir, backup)

    vocab = read_vocab(data_dir / "vocab.txt")
    n_new = len(vocab) - len(read_vocab(pretrained_vocab_path()))

    # Trainer resumes from model_last.pt, else starts from a pretrained_* file here.
    fresh = not any(ckpt_dir.glob("model_*.pt")) and not any(ckpt_dir.glob("pretrained_*"))
    if fresh and args.init_from:
        init_from_checkpoint(Path(args.init_from), ckpt_dir / "pretrained_init.pt", len(vocab))
    elif fresh:
        src = str(cached_path(PRETRAINED_CKPT))
        dst = ckpt_dir / "pretrained_model_1250000.safetensors"
        if n_new:
            expand_embeddings(src, dst, n_new)
        else:
            shutil.copy2(src, dst)

    # Ship what inference needs next to the checkpoints.
    for name in ("vocab.txt", "ref.wav", "ref.txt", "sources.json"):
        if (data_dir / name).exists():
            shutil.copy2(data_dir / name, ckpt_dir / name)

    model = CFM(
        transformer=DiT(**DIT_CFG, text_num_embeds=len(vocab), mel_dim=MEL["n_mel_channels"]),
        mel_spec_kwargs=MEL,
        vocab_char_map={c: i for i, c in enumerate(vocab)},
    )
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    trainer = Trainer(
        model, args.epochs, args.lr,
        num_warmup_updates=args.warmup,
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
        # F5's default EMA (beta 0.9999, updated every 10 updates) averages over the last
        # ~100k updates, tuned for 1M+ update pre-training. Over a fine-tune of ~10k
        # updates per epoch it lags many epochs behind: after 20 epochs ~14% of the EMA
        # weights (what inference uses) were still the original pretrained model.
        # The EMA's beta isn't saved in checkpoints, so this also applies on resume.
        ema_kwargs=dict(beta=args.ema_beta),
    )
    # Write checkpoints to a temp file and rename into place, so stopping training mid-save
    # (a 5 GB write, slow on Drive) can never leave a half-written model_last.pt behind.
    save = trainer.accelerator.save
    drive = DriveBackup(ckpt_dir, backup, args.backup_every) if backup else None
    new_epoch = [False]

    if drive:
        # F5 opens a fresh "Epoch N/M" progress bar at the start of each epoch; use that
        # to back up the first checkpoint of every epoch as well as on the timer.
        import f5_tts.model.trainer as f5_trainer

        tqdm_cls = f5_trainer.tqdm

        def epoch_aware_tqdm(*a, **kw):
            if str(kw.get("desc", "")).startswith("Epoch"):
                new_epoch[0] = True
            return tqdm_cls(*a, **kw)

        f5_trainer.tqdm = epoch_aware_tqdm

    def atomic_save(obj, f, **kw):
        save(obj, f"{f}.tmp", **kw)
        os.replace(f"{f}.tmp", f)
        if drive and f.endswith("model_last.pt"):
            drive.maybe(now=new_epoch[0])
            new_epoch[0] = False

    trainer.accelerator.save = atomic_save

    # Continuing a finished run with more --epochs: F5 restores the OLD learning-rate
    # schedule from the checkpoint, which had already decayed to ~0, so the extra epochs
    # would learn nothing. When the planned length changed, start a fresh short warm-up
    # and decay over the remaining updates instead.
    orig_load = trainer.load_checkpoint

    def total_updates(sched):
        inner = getattr(sched, "scheduler", sched)  # unwrap accelerate's wrapper
        return inner._milestones[0] + inner._schedulers[1].total_iters

    def load_with_schedule_check(*a, **kw):  # newer f5-tts passes batches_per_epoch
        from torch.optim.lr_scheduler import LinearLR, SequentialLR

        planned = total_updates(trainer.scheduler)
        start = orig_load(*a, **kw)
        if start and total_updates(trainer.scheduler) != planned and start < planned:
            remaining = planned - start
            warm = max(1, min(args.warmup, remaining // 10))
            opt = trainer.optimizer
            sched = SequentialLR(opt, [LinearLR(opt, 1e-8, 1.0, total_iters=warm),
                                       LinearLR(opt, 1.0, 1e-8, total_iters=remaining - warm)],
                                 milestones=[warm])
            trainer.scheduler = trainer.accelerator.prepare_scheduler(sched)
            peak = opt.param_groups[0].get("initial_lr", args.lr)
            print(f"Extending training: update {start} -> {planned}; new LR schedule "
                  f"(warm-up {warm}, peak {peak:g}, decay over {remaining - warm} updates).")
        return start

    trainer.load_checkpoint = load_with_schedule_check

    durations = json.loads((data_dir / "duration.json").read_text(encoding="utf-8"))["duration"]
    dataset = CustomDataset(Dataset.from_file(str(data_dir / "raw.arrow")), durations=durations, **MEL)
    trainer.train(dataset, num_workers=args.workers, resumable_with_seed=666)
    if drive:
        drive.maybe(now=True, block=True)  # the finished model
    print(f"Done. Checkpoints in {ckpt_dir} (inference loads model_last.pt).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="BibleTTS folder -> F5 dataset")
    pp.add_argument("--input", action="append", default=[],
                    help="Folder of audio + same-name .txt files, e.g. extracted BibleTTS (repeatable)")
    pp.add_argument("--source", action="append", default=[], choices=sorted(HF_SOURCES),
                    help="Hugging Face dataset to stream in (repeatable)")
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
                    help="Use this vocab.txt (e.g. the voice you will --init-from); letters missing from it are "
                         "folded to their base letter, anything else stops prepare")

    tp = sub.add_parser("train", help="Fine-tune F5TTS_v1_Base")
    tp.add_argument("--name", default="twi")
    tp.add_argument("--data", help="Prepared dataset dir (default: data/processed/tts/f5_<name>)")
    tp.add_argument("--out", help="Checkpoint dir (default: models/tts_f5/<name>)")
    tp.add_argument("--epochs", type=int, default=20)
    tp.add_argument("--lr", type=float, default=1e-5)
    tp.add_argument("--warmup", type=int, default=1000, help="Warmup updates")
    tp.add_argument("--batch-frames", type=int, default=4000,
                    help="Mel frames per GPU batch (~4000 fits 24 GB; lower if OOM)")
    tp.add_argument("--grad-accum", type=int, default=2)
    tp.add_argument("--save-every", type=int, default=2000, help="Save a numbered checkpoint every N updates")
    tp.add_argument("--keep-checkpoints", type=int, default=0,
                    help="Numbered checkpoints to keep besides model_last.pt (0 = none; each ~5 GB)")
    tp.add_argument("--backup-dir", help="Back up checkpoints here (e.g. a Drive folder); restored on a fresh VM")
    tp.add_argument("--backup-every", type=float, default=30,
                    help="Minutes between backups (default 30); also backs up at the start of each epoch")
    tp.add_argument("--ema-beta", type=float, default=0.999,
                    help="EMA decay per EMA update (one every 10 updates); averages over about "
                         "10/(1-beta) updates. Default 0.999 = ~10k updates (~1 epoch of the "
                         "190 h Twi set). F5's own default, 0.9999, is ~100k.")
    tp.add_argument("--init-from",
                    help="Start from another voice's checkpoint (its EMA weights) at update 0 with a fresh "
                         "optimizer/LR schedule, e.g. .../tts_f5/twi/model_backup_b.pt; needs the same vocab")
    tp.add_argument("--workers", type=int, default=4)
    tp.add_argument("--logger", choices=["wandb", "tensorboard"], default=None)

    args = p.parse_args()
    (cmd_prepare if args.cmd == "prepare" else cmd_train)(args)


if __name__ == "__main__":
    main()
