#!/usr/bin/env python3
"""Fine-tune the Twi ('aka') adapter of facebook/mms-1b-all on WAXAL ASR/aka (Colab-ready).

Only the ~2.2M adapter weights and the CTC head train; the 1B base stays frozen. The WAXAL aka
*test* split is never trained on or used for model selection: the 220-sentence TTS eval texts come
from it. Train rows whose text matches a test transcript or test sentence are dropped as well.

Subcommands
  eval   Score a model on the WAXAL aka test split (full split + the phase-0 200-clip subset).
         With no --adapter this is the baseline: unmodified mms-1b-all with its own aka adapter.
  train  Train the adapter. --probe stops after 100 updates and writes a GPU-hour/CU projection.
         --resume continues from the newest checkpoint (local or Drive), e.g. after a probe or a
         dead Colab VM. Ends with a test eval of the best (dev-selected) adapter.
  make-tiny-model  Build a tiny random model with the same layout (CPU smoke tests only).

Colab features
  - Drive backup of the training state every --backup-every minutes (default 30), to two
    alternating slots in --sync-dir/ckpt, plus the best adapter whenever it improves.
  - Run log: <out>/train.log, events.jsonl and smi.csv (nvidia-smi every 60 s) are copied to
    --sync-dir/logs every 5 min and at exit, so a dead VM still leaves its log on Drive.
  - Batch size defaults by GPU (A100 / L4 / other); --cu-cap stops training early (then saves
    and evaluates) so the run stays inside a compute-unit budget.

See results/asr_mms_aka_prep_2026-12-19/README.md for the data mix, licences and launch commands.
"""
from __future__ import annotations

import argparse
import atexit
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_asr import LOOKALIKES, normalize  # noqa: E402  (same scoring as phase 0)

SR = 16_000
MODEL_ID = "facebook/mms-1b-all"
LANG = "aka"
# Letters that English loanwords and code-switching need but the stock aka vocab lacks.
EXTRA_LETTERS = ["c", "j", "q", "v", "x", "z"]
WAXAL = "google/WaxalNLP"
WAXAL_FILES = {
    "train": [f"data/ASR/aka/aka-train-0000{i}.parquet" for i in range(6)],
    "validation": ["data/ASR/aka/aka-validation-00000.parquet"],
    "test": ["data/ASR/aka/aka-test-00000.parquet"],
}
# Optional extra training sources: name -> (repo, files, text column, audio column, speaker column,
# licence). Only training splits are listed here; their own test splits are never used.
EXTRA_SOURCES = {
    # Ashesi Financial Inclusion Speech Dataset (FISD), Asante Twi, CC BY 4.0. Third-party HF
    # mirror; GATED (manual approval) -> needs HF_TOKEN from an account the owner approved.
    "fisd_asante": ("Lagyamfi/fisd-asanti-twi-100p", ["data/train-00000-of-00001.parquet"],
                    "Transcription", "Audio Filepath", "speakerid", "CC BY 4.0 (FISD)"),
}
GPU_PROFILES = {  # name -> (CU per hour, padded audio seconds per micro-batch, grad accumulation)
    "A100-80": (9.6, 640, 1),
    "A100": (9.6, 320, 2),   # 9.6 CU/h is a single measurement (18 Dec 2026)
    "L4": (2.73, 160, 4),
    "other": (None, 160, 4),
    "cpu": (None, 40, 1),
}
LOG_FILES = ("train.log", "stdout.log", "events.jsonl", "smi.csv", "probe_projection.json", "run_config.json")
_LOG = None
PROC_START = time.time()


# --------------------------------------------------------------------------- logging
def log(msg: str, **event):
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        with open(_LOG / "train.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if event:
            with open(_LOG / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.time(), **event}, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def copy_atomic(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class LogSync:
    """Copy the run's small log/result files to Drive every `every` seconds and at exit."""

    def __init__(self, out: Path, sync_dir: Path | None, every: float = 300):
        self.out, self.dst, self.every = out, (sync_dir / "logs" if sync_dir else None), every
        self._stop = threading.Event()
        if self.dst:
            threading.Thread(target=self._loop, daemon=True).start()
            atexit.register(self.sync)

    def sync(self):
        if not self.dst:
            return
        try:
            for p in self.out.iterdir():
                if p.is_file() and (p.name in LOG_FILES or p.suffix in (".json", ".csv")):
                    copy_atomic(p, self.dst / p.name)
            (self.dst / "logsync_last.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
        except OSError as e:  # Drive hiccups must never kill training
            print(f"[logsync] {e}", flush=True)

    def _loop(self):
        while not self._stop.wait(self.every):
            self.sync()


def start_smi_log(out: Path):
    if not shutil.which("nvidia-smi"):
        return None
    f = open(out / "smi.csv", "a")
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw",
                          "--format=csv", "-l", "60"], stdout=f, stderr=subprocess.DEVNULL)
    atexit.register(p.terminate)
    return p


# --------------------------------------------------------------------------- text
def base_vocab(model_dir_or_id: str) -> list[str]:
    """The stock MMS aka vocabulary, in id order (ids 0-34)."""
    v = json.loads(Path(_model_file(model_dir_or_id, "vocab.json")).read_text(encoding="utf-8"))[LANG]
    return sorted(v, key=v.get)


def build_vocab(base: list[str], extend: bool) -> list[str]:
    """Stock aka ids stay as they are; the extra letters are appended (so old head rows copy over)."""
    return base + [c for c in EXTRA_LETTERS if extend and c not in base]


def to_target(text: str, vocab: list[str]) -> str | None:
    """Training target: same cleaning as compare_asr.normalize (lowercase, look-alikes, no tone
    marks or punctuation), '|' for spaces. None if a letter/digit is still outside the vocab."""
    t = unicodedata.normalize("NFC", text or "")
    t = "".join(LOOKALIKES.get(c, c) for c in t).lower().replace("ʼ", "'")
    t = unicodedata.normalize("NFD", t)
    t = unicodedata.normalize("NFC", "".join(c for c in t if not unicodedata.combining(c)))
    t = re.sub(r"[^\w\s'-]", " ", t).replace("_", " ")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return None
    allowed = set(vocab)
    if any(c != " " and c not in allowed for c in t):
        return None
    if any(c.isdigit() for c in t):  # spoken numbers written as digits can't be learned reliably
        return None
    return t.replace(" ", "|")


def encode(target: str, vocab: list[str]) -> list[int]:
    ids = {c: i for i, c in enumerate(vocab)}
    return [ids[c] for c in target]


def ctc_decode(ids, vocab: list[str]) -> str:
    """Greedy CTC: collapse repeats, drop <pad> (the blank) and special tokens, '|' -> space."""
    out, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev and vocab[i] not in ("<pad>", "<s>", "</s>", "<unk>"):
            out.append(" " if vocab[i] == "|" else vocab[i])
        prev = i
    return re.sub(r"\s+", " ", "".join(out)).strip()


def sentences(text: str, min_chars: int = 25) -> list[str]:
    """Normalized sentence-sized pieces (as used to pick the TTS eval texts)."""
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text or ""):
        n = normalize(s)
        if len(n) >= min_chars:
            out.append(n)
    return out


def test_blocklist(test_texts: list[str]) -> tuple[set, set]:
    full = {normalize(t) for t in test_texts if normalize(t)}
    sents = {s for t in test_texts for s in sentences(t)}
    return full, sents


def leaks_test(text: str, full: set, sents: set) -> bool:
    n = normalize(text)
    return n in full or any(s in sents for s in sentences(text))


# --------------------------------------------------------------------------- data
def _model_file(model: str, name: str) -> str:
    if Path(model).is_dir():
        return str(Path(model) / name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(model, name)


def fetch(repo: str, files: list[str]) -> list[str]:
    from huggingface_hub import hf_hub_download
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:  # older huggingface_hub
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    try:
        return [hf_hub_download(repo, f, repo_type="dataset") for f in files]
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise SystemExit(f"{repo} is gated or private: request access on huggingface.co/datasets/{repo} with "
                         f"the account whose token is in HF_TOKEN, or drop it from --sources. ({type(e).__name__})")


def decode_bytes(audio) -> np.ndarray:
    """Audio struct (bytes or path) -> mono float32 at 16 kHz (WAXAL aka is 44.1 kHz stereo MP3)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio, dict):
        src = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio.get("path")
    else:
        src = audio
    wav, sr = sf.read(src, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g)
    return np.asarray(wav, dtype=np.float32)


def _decode_row(args):
    i, audio = args
    try:
        return i, decode_bytes(audio), ""
    except Exception as e:  # noqa: BLE001 - record and skip undecodable clips
        return i, None, repr(e)[:200]


def build_cache(name: str, files: list[str], text_col: str, audio_col: str, spk_col: str | None,
                cache: Path, workers: int, limit: int = 0) -> list[dict]:
    """Decode every clip once into <cache>/<name>.int16 (16 kHz) + <name>.json row index."""
    import pyarrow.parquet as pq
    from multiprocessing import Pool

    idx_path, pcm_path = cache / f"{name}.json", cache / f"{name}.int16"
    if idx_path.exists() and pcm_path.exists():
        return json.loads(idx_path.read_text(encoding="utf-8"))["rows"]
    cache.mkdir(parents=True, exist_ok=True)
    rows, offset, pos, stats = [], 0, 0, {"undecodable": 0, "first_error": ""}
    tmp = pcm_path.with_name(pcm_path.name + ".tmp")
    with open(tmp, "wb") as pcm:
        for fpath in files:
            pf = pq.ParquetFile(fpath)
            cols = [c for c in ("id", text_col, audio_col, spk_col) if c and c in pf.schema_arrow.names]
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=cols).to_pydict()
                n = len(t[text_col])
                jobs = [(k, t[audio_col][k]) for k in range(n)]
                with Pool(workers) as pool:
                    for k, wav, err in pool.imap(_decode_row, jobs, chunksize=4):
                        pos += 1
                        if wav is None:
                            stats["undecodable"] += 1
                            stats["first_error"] = stats["first_error"] or err
                            continue
                        pcm16 = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
                        pcm.write(pcm16.tobytes())
                        ident = t["id"][k] if "id" in t else f"{Path(fpath).stem}:{rg}:{k}"
                        rows.append({"id": str(ident), "text": str(t[text_col][k] or ""),
                                     "speaker": str(t[spk_col][k]) if spk_col and spk_col in t else "",
                                     "pos": pos - 1, "offset": offset, "length": len(pcm16),
                                     "dur": len(pcm16) / SR})
                        offset += len(pcm16)
                        if limit and len(rows) >= limit:
                            break
                if limit and len(rows) >= limit:
                    break
            if limit and len(rows) >= limit:
                break
    os.replace(tmp, pcm_path)
    # n_total counts undecodable rows too, so row positions match the parquet (phase-0 subset)
    write_json(idx_path, {"rows": rows, "n_total": pos, **stats})
    log(f"[cache] {name}: {len(rows)} clips, {sum(r['dur'] for r in rows) / 3600:.2f} h, "
        f"{stats['undecodable']} undecodable {stats['first_error']}", cache=name, clips=len(rows), **stats)
    return rows


class Clips:
    """Rows + their int16 PCM (memory-mapped, so DataLoader workers share it)."""

    def __init__(self, rows: list[dict], pcm_path: Path):
        self.rows, self.path, self._pcm = rows, pcm_path, None

    def wav(self, i: int) -> np.ndarray:
        if self._pcm is None:
            self._pcm = np.memmap(self.path, dtype=np.int16, mode="r")
        r = self.rows[i]
        return self._pcm[r["offset"]: r["offset"] + r["length"]].astype(np.float32) / 32767.0


def source_files(name: str, split: str, args) -> tuple[list[str], str, str, str | None]:
    if name == "waxal":
        override = {"train": args.train_files, "validation": args.dev_files, "test": args.test_files}[split]
        return (override or fetch(WAXAL, WAXAL_FILES[split])), "transcription", "audio", "speaker_id"
    repo, files, tcol, acol, scol, _ = EXTRA_SOURCES[name]
    return fetch(repo, files), tcol, acol, scol


def load_split(name: str, split: str, args) -> Clips:
    files, tcol, acol, scol = source_files(name, split, args)
    limit = {"train": args.limit_train, "validation": args.limit_dev, "test": args.limit_test}[split]
    cache = Path(args.cache)
    key = f"{name}_{split}" + (f"_lim{limit}" if limit else "")
    rows = build_cache(key, files, tcol, acol, scol, cache, args.workers, limit)
    for i, r in enumerate(rows):
        r["source"], r["idx"] = name, i
    clips = Clips(rows, cache / f"{key}.int16")
    clips.n_total = json.loads((cache / f"{key}.json").read_text(encoding="utf-8"))["n_total"]
    return clips


def phase0_subset_ids(test: Clips, n: int = 200, seed: int = 0) -> list[str]:
    """The clips compare_asr.py scored in phase 0 (seed-0 permutation of test rows, 0.5-30 s)."""
    by_pos = {r["pos"]: r for r in test.rows}
    order = np.random.default_rng(seed).permutation(getattr(test, "n_total", len(test.rows)))
    out = []
    for i in order:
        r = by_pos.get(int(i))  # None = undecodable row, skipped by phase 0 as well
        if r and r["text"].strip() and 0.5 <= r["dur"] <= 30:
            out.append(r["id"])
        if len(out) >= n:
            break
    return out


def make_batches(durs: list[float], batch_seconds: float, seed: int, max_items: int = 64) -> list[list[int]]:
    """Length-bucketed batches whose padded size (n * longest clip) stays under batch_seconds,
    in a seeded random order (same seed -> same batches, so a resumed epoch can skip ahead)."""
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(0, 1.0, len(durs))  # mix similar lengths between epochs
    order = sorted(range(len(durs)), key=lambda i: durs[i] + jitter[i])
    batches, cur, longest = [], [], 0.0
    for i in order:
        d = max(durs[i], 0.1)
        if cur and (max(longest, d) * (len(cur) + 1) > batch_seconds or len(cur) >= max_items):
            batches.append(cur)
            cur, longest = [], 0.0
        cur.append(i)
        longest = max(longest, d)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


# --------------------------------------------------------------------------- model
def gpu_profile(name: str, total_gb: float) -> str:
    if not name:
        return "cpu"
    if "A100" in name:
        return "A100-80" if total_gb > 60 else "A100"
    if "L4" in name:
        return "L4"
    return "other"


def load_model(model_id: str, vocab: list[str], adapter_dir: str | None, device: str):
    """mms-1b-all with its aka adapter; head resized to `vocab` (new letters start from the
    English head rows); then the fine-tuned adapter from adapter_dir if given."""
    import torch
    from safetensors.torch import load_file
    from transformers import Wav2Vec2ForCTC

    try:
        model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang=LANG, ignore_mismatched_sizes=True,
                                               attn_implementation="sdpa")
    except (ValueError, ImportError, TypeError):
        model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang=LANG, ignore_mismatched_sizes=True)
    base = base_vocab(model_id)
    if vocab != base:
        old = model.lm_head
        head = torch.nn.Linear(old.in_features, len(vocab))
        with torch.no_grad():
            head.weight[: len(base)] = old.weight
            head.bias[: len(base)] = old.bias
            eng = load_file(_model_file(model_id, "adapter.eng.safetensors"))
            eng_vocab = json.loads(Path(_model_file(model_id, "vocab.json")).read_text(encoding="utf-8"))["eng"]
            for i, c in enumerate(vocab[len(base):], start=len(base)):
                j = eng_vocab.get(c)
                if j is not None:
                    head.weight[i] = eng["lm_head.weight"][j]
                    head.bias[i] = eng["lm_head.bias"][j]
                else:
                    head.weight[i].normal_(0, 0.02)
                    head.bias[i] = old.bias.min()
        model.lm_head = head
        model.config.vocab_size = len(vocab)
    if adapter_dir:
        sd = load_file(str(Path(adapter_dir) / "adapter.aka_ft.safetensors"))
        expected = set(model._get_adapters())
        if set(sd) != expected:
            raise SystemExit(f"{adapter_dir}: adapter keys do not match this model "
                             f"(missing {sorted(expected - set(sd))[:3]}, extra {sorted(set(sd) - expected)[:3]})")
        model.load_state_dict(sd, strict=False)
    model.config.ctc_zero_infinity = True
    model.config.ctc_loss_reduction = "mean"  # as in mms-1b-all; per-token loss, batch-size independent
    model.config.pad_token_id = 0
    return model.to(device)


def save_adapter(model, vocab: list[str], dest: Path, meta: dict):
    from safetensors.torch import save_file

    dest.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().float().cpu().contiguous() for k, v in model._get_adapters().items()}
    save_file(sd, str(dest / "adapter.aka_ft.safetensors.tmp"))
    os.replace(dest / "adapter.aka_ft.safetensors.tmp", dest / "adapter.aka_ft.safetensors")
    write_json(dest / "vocab.json", {LANG: {c: i for i, c in enumerate(vocab)}})
    write_json(dest / "adapter_meta.json", meta)


def featurize(wavs: list[np.ndarray]):
    """Wav2Vec2FeatureExtractor for mms-1b-all: per-clip zero mean / unit variance, zero pad."""
    import torch

    n = max(len(w) for w in wavs)
    x = torch.zeros(len(wavs), n)
    mask = torch.zeros(len(wavs), n, dtype=torch.long)
    for i, w in enumerate(wavs):
        w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)
        x[i, : len(w)] = torch.from_numpy(w)
        mask[i, : len(w)] = 1
    return x, mask


def autocast(device: str):
    import contextlib

    import torch
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------- eval
def transcribe(model, clips: Clips, idx: list[int], vocab: list[str], device: str, batch_seconds: float):
    import torch

    model.eval()
    durs = [clips.rows[i]["dur"] for i in idx]
    hyps, t0 = {}, time.time()
    for b in make_batches(durs, batch_seconds, seed=0, max_items=32):
        ids = [idx[k] for k in b]
        x, mask = featurize([clips.wav(i) for i in ids])
        with torch.inference_mode():
            logits = model(x.to(device), attention_mask=mask.to(device)).logits
        lengths = model._get_feat_extract_output_lengths(mask.sum(-1)).tolist()
        for i, lg, n in zip(ids, logits.argmax(-1).cpu(), lengths):
            hyps[i] = ctc_decode(lg[: int(n)].tolist(), vocab)
    return [hyps[i] for i in idx], time.time() - t0


def score(clips: Clips, idx: list[int], hyps: list[str]) -> dict:
    import jiwer

    refs = [normalize(clips.rows[i]["text"]) for i in idx]
    hn = [normalize(h) for h in hyps]
    keep = [k for k, r in enumerate(refs) if r]
    if not keep:
        return {"clips": 0}
    r, h = [refs[k] for k in keep], [hn[k] for k in keep]
    return {"clips": len(keep), "WER": 100 * jiwer.wer(r, h), "CER": 100 * jiwer.cer(r, h),
            "audio_h": sum(clips.rows[idx[k]]["dur"] for k in keep) / 3600}


def eval_test(model, vocab, test: Clips, device: str, args, tag: str, out: Path) -> dict:
    import pandas as pd

    idx = [i for i, r in enumerate(test.rows) if 0.5 <= r["dur"] <= args.max_dur]
    hyps, secs = transcribe(model, test, idx, vocab, device, args.eval_batch_seconds)
    sub = set(phase0_subset_ids(test))
    sub_k = [k for k, i in enumerate(idx) if test.rows[i]["id"] in sub]
    res = {"tag": tag, "split": "WAXAL aka v1 test", "seconds": secs,
           "full": score(test, idx, hyps),
           "phase0_200": score(test, [idx[k] for k in sub_k], [hyps[k] for k in sub_k])}
    pd.DataFrame([{"id": test.rows[i]["id"], "dur": test.rows[i]["dur"], "ref": test.rows[i]["text"],
                   "hyp": h, "ref_n": normalize(test.rows[i]["text"]), "hyp_n": normalize(h)}
                  for i, h in zip(idx, hyps)]).to_csv(out / f"test_{tag}.csv", index=False)
    write_json(out / f"test_{tag}.json", res)
    log(f"[eval] {tag}: full WER {res['full'].get('WER', float('nan')):.2f} CER {res['full'].get('CER', float('nan')):.2f} "
        f"({res['full']['clips']} clips) | phase0-200 WER {res['phase0_200'].get('WER', float('nan')):.2f} "
        f"| {secs:.0f} s", eval=tag, **{f"full_{k}": v for k, v in res["full"].items()})
    return res


# --------------------------------------------------------------------------- setup
def resolve_device(args) -> tuple[str, str, float]:
    import torch
    if args.device == "cpu" or not torch.cuda.is_available():
        return "cpu", "", 0.0
    p = torch.cuda.get_device_properties(0)
    return "cuda", p.name, p.total_memory / 2**30


def setup_run(args) -> tuple[Path, LogSync]:
    global _LOG
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _LOG = out
    sync = LogSync(out, Path(args.sync_dir) if args.sync_dir else None, args.log_sync_every)
    start_smi_log(out)
    return out, sync


def cmd_eval(args):
    out, sync = setup_run(args)
    device, gpu, mem = resolve_device(args)
    vocab = (json.loads((Path(args.adapter) / "vocab.json").read_text(encoding="utf-8"))[LANG]
             if args.adapter else None)
    vocab = sorted(vocab, key=vocab.get) if vocab else base_vocab(args.model)
    test = load_split("waxal", "test", args)
    t0 = time.time()
    model = load_model(args.model, vocab, args.adapter, device)
    tag = args.tag or ("baseline_mms1b_aka" if not args.adapter else "ft_" + Path(args.adapter).name)
    res = eval_test(model, vocab, test, device, args, tag, out)
    res.update({"gpu": gpu or "cpu", "wall_s": time.time() - t0, "adapter": args.adapter, "model": args.model})
    write_json(out / f"test_{tag}.json", res)
    sync.sync()


# --------------------------------------------------------------------------- train
class Checkpointer:
    """Training state: <out>/ckpt/last.pt locally; every `every_min` minutes also copied to
    <sync_dir>/ckpt/state_{a,b}.pt (alternating, atomic) so a VM death loses at most that long."""

    def __init__(self, out: Path, sync_dir: Path | None, every_min: float):
        self.local = out / "ckpt" / "last.pt"
        self.remote = sync_dir / "ckpt" if sync_dir else None
        self.every, self.last, self.slot = every_min * 60, time.time(), 0
        if self.remote:  # write the older (or missing) slot first, never over the newest backup
            age = [(self.remote / n).stat().st_mtime if (self.remote / n).exists() else -1.0
                   for n in ("state_a.pt", "state_b.pt")]
            self.slot = 0 if age[0] <= age[1] else 1

    def candidates(self) -> list[Path]:
        c = [self.local]
        if self.remote:
            c += [self.remote / "state_a.pt", self.remote / "state_b.pt"]
        return [p for p in c if p.exists()]

    def newest(self):
        import torch
        best = None
        for p in self.candidates():
            try:
                st = torch.load(p, map_location="cpu", weights_only=True)
            except Exception as e:  # noqa: BLE001 - half-written slot: try the other one
                log(f"[ckpt] unreadable {p}: {e}")
                continue
            if best is None or st["update"] > best[1]["update"]:
                best = (p, st)
        return best

    def save(self, state: dict, force_remote: bool = False) -> bool:
        import torch
        self.local.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.local.with_name("last.pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.local)
        if self.remote and (force_remote or time.time() - self.last >= self.every):
            dst = self.remote / ("state_a.pt", "state_b.pt")[self.slot]
            try:
                copy_atomic(self.local, dst)
                self.slot, self.last = 1 - self.slot, time.time()
                log(f"[backup] update {state['update']} -> {dst}", backup=str(dst), update=state["update"])
                return True
            except OSError as e:
                log(f"[backup] FAILED {dst}: {e}")
        return False

    def due(self) -> bool:
        return bool(self.remote) and time.time() - self.last >= self.every


def cu_projection(sec_per_update: float, updates_total: int, rate: float | None, eval_h: float) -> dict:
    train_h = sec_per_update * updates_total / 3600
    d = {"sec_per_update": sec_per_update, "updates_total": updates_total,
         "train_hours": train_h, "eval_hours": eval_h, "gpu_hours": train_h + eval_h}
    if rate:
        d.update({"cu_per_hour": rate, "cu_train_plus_eval": (train_h + eval_h) * rate})
    return d


def cmd_train(args):
    import torch

    out, sync = setup_run(args)
    device, gpu, mem = resolve_device(args)
    prof = gpu_profile(gpu, mem)
    rate, bs_default, acc_default = GPU_PROFILES[prof]
    rate = args.cu_rate or rate
    batch_seconds = args.batch_seconds or bs_default
    accum = args.grad_accum or acc_default
    torch.manual_seed(args.seed)
    log(f"[setup] device={device} gpu={gpu or 'cpu'} ({mem:.0f} GB) profile={prof} cu/h={rate} "
        f"batch_seconds={batch_seconds} grad_accum={accum}", gpu=gpu, profile=prof)

    vocab = build_vocab(base_vocab(args.model), not args.stock_vocab)
    # ---- data: test split only for hygiene checks (and the final eval), never for training
    test = load_split("waxal", "test", args)
    full, sents = test_blocklist([r["text"] for r in test.rows])
    test_speakers = {r["speaker"] for r in test.rows if r["speaker"]}
    train_parts, mix = [], {}
    for name in ["waxal"] + [s for s in args.sources.split(",") if s and s != "waxal"]:
        if name not in ("waxal", *EXTRA_SOURCES):
            raise SystemExit(f"unknown source {name}; choose from waxal,{','.join(EXTRA_SOURCES)}")
        part = load_split(name, "train", args)
        st = {"rows": len(part.rows), "too_long_or_short": 0, "test_text_overlap": 0,
              "test_speaker_overlap": 0, "untargetable": 0}
        keep = []
        for r in part.rows:
            if not 0.5 <= r["dur"] <= args.max_dur:
                st["too_long_or_short"] += 1
            elif leaks_test(r["text"], full, sents):
                st["test_text_overlap"] += 1
            elif name == "waxal" and r["speaker"] in test_speakers:
                st["test_speaker_overlap"] += 1
            elif (tgt := to_target(r["text"], vocab)) is None:
                st["untargetable"] += 1
            else:
                r["target"] = tgt
                keep.append(r)
        st["kept"], st["kept_hours"] = len(keep), sum(r["dur"] for r in keep) / 3600
        mix[name] = st
        train_parts.append((part, keep))
        log(f"[data] {name}: {st}", data=name, **st)
    items = [(part, r) for part, keep in train_parts for r in keep]
    if not items:
        raise SystemExit("no training clips left after filtering")
    dev = load_split("waxal", "validation", args)
    dev_idx = [i for i, r in enumerate(dev.rows) if 0.5 <= r["dur"] <= args.max_dur and normalize(r["text"])]
    dev_idx = sorted(np.random.default_rng(1).permutation(dev_idx)[: args.dev_n].tolist())

    # ---- model: base frozen, adapters + head trainable
    model = load_model(args.model, vocab, None, device)
    model.freeze_base_model()
    adapter = model._get_adapters()
    for p in adapter.values():
        p.requires_grad = True
    n_train = sum(p.numel() for p in adapter.values())
    if args.grad_ckpt and device == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    durs = [r["dur"] for _, r in items]
    ck = Checkpointer(out, Path(args.sync_dir) if args.sync_dir else None, args.backup_every)
    found = ck.newest() if args.resume else None
    model.train()
    if found:  # keep the batch layout the checkpoint was trained with (it may come from a preflight)
        batch_seconds, accum = found[1]["cfg"]["batch_seconds"], found[1]["cfg"]["grad_accum"]
    elif device == "cuda":
        batch_seconds, accum = preflight(model, opt, items, durs, vocab, device, batch_seconds, accum)
    n_batches = len(make_batches(durs, batch_seconds, args.seed))
    upe = math.ceil(n_batches / accum)
    total_updates = args.max_updates or upe * args.epochs
    warmup = min(args.warmup, max(total_updates // 10, 1))

    def lr_lambda(u):  # linear warmup, then linear decay to 0 at total_updates
        return (u + 1) / warmup if u < warmup else max(0.0, (total_updates - u) / max(total_updates - warmup, 1))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    stop_at = min(total_updates, args.probe_updates) if args.probe else total_updates
    cfg = {"vocab": vocab, "batch_seconds": batch_seconds, "grad_accum": accum, "seed": args.seed,
           "lr": args.lr, "warmup": warmup, "total_updates": total_updates, "sources": args.sources,
           "n_items": len(items)}
    write_json(out / "run_config.json", {**cfg, "gpu": gpu, "profile": prof, "cu_rate": rate, "mix": mix,
                                          "trainable_params": n_train, "updates_per_epoch": upe,
                                          "dev_clips": len(dev_idx), "args": vars(args)})
    log(f"[setup] {len(items)} clips ({sum(durs) / 3600:.2f} h), {n_batches} batches/epoch, "
        f"{upe} updates/epoch, plan {total_updates} updates, stop at {stop_at}; trainable {n_train:,}")

    update, epoch, batch_pos, best_wer, train_secs = 0, 0, 0, float("inf"), 0.0
    if found:
        p, st = found
        if st["cfg"] != cfg:
            diff = [k for k in cfg if st["cfg"].get(k) != cfg[k]]
            raise SystemExit(f"checkpoint {p} was made with different settings ({diff}); "
                             "pass the same options or use a new --out/--sync-dir")
        model.load_state_dict(st["adapter"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        update, epoch, batch_pos, best_wer = st["update"], st["epoch"], st["batch_pos"], st["best_wer"]
        train_secs = st.get("train_secs", 0.0)
        best_src = Path(args.sync_dir) / "best_adapter" if args.sync_dir else None
        if best_src and best_src.exists() and not (out / "best_adapter").exists():
            shutil.copytree(best_src, out / "best_adapter")
        log(f"[resume] {p}: update {update}, epoch {epoch}, batch {batch_pos}, best dev WER {best_wer}")

    def state():
        return {"adapter": {k: v.detach().cpu() for k, v in model._get_adapters().items()},
                "opt": opt.state_dict(), "sched": sched.state_dict(), "update": update, "epoch": epoch,
                "batch_pos": batch_pos, "best_wer": best_wer, "cfg": cfg, "train_secs": train_secs}

    def dev_eval(label):
        nonlocal best_wer
        hyps, secs = transcribe(model, dev, dev_idx, vocab, device, args.eval_batch_seconds)
        s = score(dev, dev_idx, hyps)
        improved = update > 0 and s.get("WER", 1e9) < best_wer
        log(f"[dev] {label} update {update}: WER {s.get('WER', float('nan')):.2f} CER {s.get('CER', float('nan')):.2f} "
            f"({s['clips']} clips, {secs:.0f} s){' *best*' if improved else ''}", dev=label, update=update, **s)
        if improved:
            best_wer = s["WER"]
            save_adapter(model, vocab, out / "best_adapter",
                         {"update": update, "dev": s, "base_model": args.model, "cfg": cfg})
            if args.sync_dir:
                try:
                    shutil.copytree(out / "best_adapter", Path(args.sync_dir) / "best_adapter", dirs_exist_ok=True)
                except OSError as e:
                    log(f"[backup] best_adapter copy failed: {e}")
        model.train()
        return s

    if update == 0 and args.eval_at_start:
        dev_eval("start")

    t_start, cu_spent0 = PROC_START, args.cu_spent_before  # CU clock includes data prep and model load
    step_times, stop_reason = [], "planned updates done"
    eval_reserve_h = args.eval_reserve_h
    model.train()
    while update < stop_at:
        batches = make_batches(durs, batch_seconds, args.seed + epoch)
        while batch_pos < len(batches) and update < stop_at:
            t0 = time.time()
            group = batches[batch_pos: batch_pos + accum]
            secs_audio = sum(durs[i] for b in group for i in b)
            loss_sum = 0.0
            for b in group:
                loss = forward_loss(model, [items[i] for i in b], vocab, device)
                # weight each micro-batch by its audio share so long and short batches count fairly
                (loss * sum(durs[i] for i in b) / secs_audio).backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            batch_pos += len(group)
            update += 1
            dt = time.time() - t0
            train_secs += dt
            step_times.append(dt)
            if update % args.log_every == 0 or update == stop_at:
                spu = float(np.mean(step_times[-50:]))
                cu_now = cu_spent0 + (time.time() - t_start) / 3600 * (rate or 0)
                mem_gb = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
                log(f"[train] upd {update}/{stop_at} ep {epoch} loss {loss_sum / len(group):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {spu:.2f} s/upd {secs_audio / dt:.0f} audio-s/s "
                    f"mem {mem_gb:.1f} GB cu~{cu_now:.2f}",
                    update=update, loss=loss_sum / len(group), sec_per_update=spu, cu=cu_now)
            if args.eval_every and update % args.eval_every == 0 and update < stop_at:
                dev_eval("periodic")
            if ck.due():
                ck.save(state())
            if args.cu_cap and rate:
                cu_now = cu_spent0 + (time.time() - t_start) / 3600 * rate
                if cu_now + eval_reserve_h * rate >= args.cu_cap:
                    stop_reason = f"CU cap: {cu_now:.2f} spent + {eval_reserve_h * rate:.2f} eval reserve >= {args.cu_cap}"
                    stop_at = update
                    break
        if batch_pos >= len(batches):
            epoch, batch_pos = epoch + 1, 0
    log(f"[train] stopped at update {update}: {stop_reason}", stop=stop_reason, update=update)
    dev_eval("end")  # before the final save, so a resume knows the best dev WER
    ck.save(state(), force_remote=True)

    steady = step_times[5:] or step_times
    spu = float(np.mean(steady)) if steady else 0.0
    eval_h = args.eval_reserve_h + (total_updates // max(args.eval_every, 1)) * args.dev_eval_h
    proj = cu_projection(spu, total_updates, rate, eval_h)
    proj.update({"gpu": gpu or "cpu", "profile": prof, "updates_per_epoch": upe, "epochs": args.epochs,
                 "updates_done": update, "train_hours_measured": train_secs / 3600,
                 "batch_seconds": batch_seconds, "grad_accum": accum})
    write_json(out / ("probe_projection.json" if args.probe else "train_summary.json"), proj)
    log(f"[projection] {spu:.2f} s/update x {total_updates} updates = {proj['train_hours']:.2f} h train "
        f"+ {eval_h:.2f} h eval" + (f" = {proj['cu_train_plus_eval']:.1f} CU at {rate} CU/h" if rate else ""))

    if not args.probe and not args.no_final_eval:
        best = out / "best_adapter"
        adapter_dir = str(best) if best.exists() else None
        if adapter_dir is None:
            save_adapter(model, vocab, out / "last_adapter", {"update": update, "cfg": cfg})
            adapter_dir = str(out / "last_adapter")
        del model, opt
        if device == "cuda":
            torch.cuda.empty_cache()
        final = load_model(args.model, vocab, adapter_dir, device)
        eval_test(final, vocab, test, device, args, "finetuned_" + Path(adapter_dir).name, out)
        if args.sync_dir:
            shutil.copytree(adapter_dir, Path(args.sync_dir) / Path(adapter_dir).name, dirs_exist_ok=True)
    sync.sync()


def preflight(model, opt, items, durs, vocab, device, batch_seconds, accum):
    """The largest padded batch must fit in GPU memory: halve it (doubling accumulation) on OOM."""
    import torch

    big = sorted(range(len(items)), key=lambda i: -durs[i])
    for _ in range(4):
        k = max(1, int(batch_seconds // max(durs[big[0]], 0.1)))
        try:
            forward_loss(model, [items[i] for i in big[:k]], vocab, device).backward()
            opt.zero_grad(set_to_none=True)
            log(f"[preflight] {k} x {durs[big[0]]:.1f} s fits; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            return batch_seconds, accum
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            batch_seconds, accum = batch_seconds / 2, accum * 2
            log(f"[preflight] OOM -> batch_seconds {batch_seconds}, grad_accum {accum}")
    raise SystemExit("still OOM after 3 halvings; lower --max-dur or --batch-seconds")


def forward_loss(model, batch, vocab, device):
    import torch

    wavs = [part.wav(r["idx"]) for part, r in batch]
    x, mask = featurize(wavs)
    labels = [encode(r["target"], vocab) for _, r in batch]
    n = max(len(lab) for lab in labels)
    lab = torch.full((len(labels), n), -100, dtype=torch.long)
    for i, seq in enumerate(labels):
        lab[i, : len(seq)] = torch.tensor(seq)
    with autocast(device):
        return model(x.to(device), attention_mask=mask.to(device), labels=lab.to(device)).loss


# --------------------------------------------------------------------------- tiny model (CPU smoke)
def cmd_make_tiny(args):
    """Tiny random Wav2Vec2ForCTC with the mms-1b-all layout (layer-norm conv stack, stable layer
    norm, attention adapters) plus fake aka/eng adapter files, so the real code path runs on CPU."""
    import torch
    from safetensors.torch import save_file
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    vocab_all = json.loads(Path(_model_file(MODEL_ID, "vocab.json")).read_text(encoding="utf-8"))
    shutil.copyfile(_model_file(MODEL_ID, "vocab.json"), dest / "vocab.json")
    shutil.copyfile(_model_file(MODEL_ID, "preprocessor_config.json"), dest / "preprocessor_config.json")
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16,) * 7, conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2),
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, feat_extract_norm="layer",
                         do_stable_layer_norm=True, adapter_attn_dim=8, vocab_size=len(vocab_all[LANG]),
                         layerdrop=0.0, mask_time_prob=0.05)
    torch.manual_seed(0)
    model = Wav2Vec2ForCTC(cfg)
    model.save_pretrained(dest)
    for lang in (LANG, "eng"):
        model.lm_head = torch.nn.Linear(cfg.hidden_size, len(vocab_all[lang]))
        save_file({k: v.detach().clone().contiguous() for k, v in model._get_adapters().items()},
                  str(dest / f"adapter.{lang}.safetensors"))
    print(f"tiny model in {dest}")


# --------------------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", default="/content/asr_aka", help="Local run folder (logs, results, adapters)")
        p.add_argument("--sync-dir", help="Drive folder for log sync, backups and the best adapter")
        p.add_argument("--cache", default="/content/asr_cache", help="Decoded 16 kHz audio cache")
        p.add_argument("--model", default=MODEL_ID)
        p.add_argument("--device", default="auto", choices=["auto", "cpu"])
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        p.add_argument("--max-dur", type=float, default=30.0)
        p.add_argument("--eval-batch-seconds", type=float, default=400.0)
        p.add_argument("--log-sync-every", type=float, default=300.0, help="Seconds between log syncs")
        p.add_argument("--train-files", nargs="*", help="Override WAXAL train parquet files (smoke tests)")
        p.add_argument("--dev-files", nargs="*", help="Override WAXAL validation parquet files")
        p.add_argument("--test-files", nargs="*", help="Override WAXAL test parquet files")
        p.add_argument("--limit-train", type=int, default=0)
        p.add_argument("--limit-dev", type=int, default=0)
        p.add_argument("--limit-test", type=int, default=0)

    pe = sub.add_parser("eval", help="WER/CER on the WAXAL aka test split (baseline if no --adapter)")
    common(pe)
    pe.add_argument("--adapter", help="Fine-tuned adapter folder (from train); omit for the baseline")
    pe.add_argument("--tag")
    pe.set_defaults(func=cmd_eval)

    pt = sub.add_parser("train", help="Fine-tune the aka adapter")
    common(pt)
    pt.add_argument("--sources", default="waxal", help="Comma list: waxal[,fisd_asante]")
    pt.add_argument("--stock-vocab", action="store_true", help="Keep the stock 35-symbol aka vocab")
    pt.add_argument("--epochs", type=int, default=4)
    pt.add_argument("--max-updates", type=int, default=0, help="Override the planned number of updates")
    pt.add_argument("--probe", action="store_true", help="Stop after --probe-updates and write a projection")
    pt.add_argument("--probe-updates", type=int, default=100)
    pt.add_argument("--resume", action="store_true", help="Continue from the newest local/Drive checkpoint")
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--warmup", type=int, default=100)
    pt.add_argument("--batch-seconds", type=float, default=0, help="Padded audio s per micro-batch (0 = by GPU)")
    pt.add_argument("--grad-accum", type=int, default=0, help="Micro-batches per update (0 = by GPU)")
    pt.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--dev-n", type=int, default=150, help="Validation clips for model selection")
    pt.add_argument("--eval-every", type=int, default=300, help="Updates between dev evals (0 = off)")
    pt.add_argument("--no-eval-at-start", dest="eval_at_start", action="store_false")
    pt.add_argument("--log-every", type=int, default=10)
    pt.add_argument("--backup-every", type=float, default=30.0, help="Minutes between Drive backups")
    pt.add_argument("--cu-cap", type=float, default=0, help="Stop training before this many CU (0 = off)")
    pt.add_argument("--cu-rate", type=float, default=0, help="CU per hour (default: A100 9.6, L4 2.73)")
    pt.add_argument("--cu-spent-before", type=float, default=0, help="CU already used this session (setup)")
    pt.add_argument("--eval-reserve-h", type=float, default=0.15, help="GPU hours kept for the final test eval")
    pt.add_argument("--dev-eval-h", type=float, default=0.02, help="GPU hours per dev eval (projection only)")
    pt.add_argument("--no-final-eval", action="store_true")
    pt.set_defaults(func=cmd_train)

    pm = sub.add_parser("make-tiny-model", help="Tiny random model for CPU smoke tests")
    pm.add_argument("dest")
    pm.set_defaults(func=cmd_make_tiny)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
