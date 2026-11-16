#!/usr/bin/env python
"""
train_tts_tiny.py — train a tiny Twi voice with the tiny-voca recipe (tiny_voca/).

The model has ~4.5M parameters. With the default "source_filter" head it is
~18 MB and can run in a browser (ONNX); with the "vocos" head it predicts mels
for the pretrained Vocos vocoder, which sounds more natural (+13.5M parameters).

Steps (each is resumable; the notebook train_tts_tiny.ipynb runs them in order):

  data      BibleTTS folder and/or Hugging Face sources -> 24 kHz FLAC clips and
            train/validation/test JSONL manifests (split by sentence)
  prepare   acoustic features: waveform, mel, pitch, energy (parallel, CPU)
  annotate  letter durations by forced alignment with MMS-1B (Akan adapter, GPU)
  train     train the model (chunks of --chunk-minutes, backed up after each one)
  speak     text -> wav with a trained checkpoint
  evaluate  read held-out sentences, transcribe them with MMS-1B, report CER
  export    ONNX for the browser (source_filter head only)

Examples:
  python scripts/train_tts_tiny.py data --name twi --input data/raw/bibletis/asante_twi --max-hours 30
  python scripts/train_tts_tiny.py prepare --name twi
  python scripts/train_tts_tiny.py annotate --name twi
  python scripts/train_tts_tiny.py train --name twi --head vocos --steps 60000
  python scripts/train_tts_tiny.py speak --name twi --text "Maakye, wo ho te sɛn?" --output twi.wav
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SAMPLE_RATE = 24000
SPLITS = ("train", "validation", "test")
DATA_ROOT = REPO_ROOT / "data" / "processed" / "tiny"
RUNS_ROOT = REPO_ROOT / "models" / "tts_tiny"


def data_dir(name):
    return DATA_ROOT / name


def run(cmd):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([str(c) for c in cmd], check=True, cwd=REPO_ROOT, env=env)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _resample_one(job):
    """Worker: read one clip, mix to mono, resample to 24 kHz, write FLAC."""
    import numpy as np
    import soundfile as sf
    import soxr

    source, target = job
    try:
        if not Path(target).exists():
            wave, sr = sf.read(source, dtype="float32", always_2d=True)
            wave = wave.mean(axis=1)
            if sr != SAMPLE_RATE:
                wave = soxr.resample(wave, sr, SAMPLE_RATE, quality="HQ")
            peak = float(np.abs(wave).max()) if wave.size else 0.0
            if peak > 0.99:                       # resampling can overshoot a little
                wave = wave * (0.99 / peak)
            sf.write(target + ".tmp.flac", wave, SAMPLE_RATE)
            os.replace(target + ".tmp.flac", target)
        return sf.info(target).duration
    except Exception as error:  # noqa: BLE001 - reported per clip
        return f"{type(error).__name__}: {error}"


def usable_text(text):
    """Twi text the model can learn from: no digits (spoken numbers would not match
    the written ones) and no letters outside the Twi alphabet."""
    from tiny_voca.text import NothingToPronounce, phonemize

    if any(ch.isdigit() for ch in text):
        return False
    try:
        return not phonemize(text).unknown
    except (NothingToPronounce, ValueError):
        return False


def cmd_data(args):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from train_tts_f5 import HF_SOURCES, find_pairs, hf_rows

    out = data_dir(args.name)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    if (out / "train.jsonl").exists() and not args.force:
        print(f"{out} already has manifests (use --force to rebuild).")
        return
    rows, voices = [], []
    budget = args.max_hours * 3600 if args.max_hours else float("inf")

    # 1. Folders of audio + same-name .txt (BibleTTS). One voice per folder.
    for index, folder in enumerate(args.input or []):
        voice = args.voice_names[index] if index < len(args.voice_names) else ("twi" if index == 0 else f"voice{index}")
        import soundfile as sf

        pairs = [(a, t) for a, t in find_pairs(Path(folder)) if usable_text(t)]
        random.Random(0).shuffle(pairs)
        jobs, planned = [], 0.0
        for audio, text in pairs:          # pick clips up to the hour budget before resampling
            dur = sf.info(str(audio)).duration
            if not args.min_sec <= dur <= args.max_sec:
                continue
            key = hashlib.sha1(str(audio.resolve()).encode()).hexdigest()[:16]
            jobs.append((str(audio), str(audio_dir / f"{voice}_{key}.flac"), text, f"{voice}_{key}"))
            planned += dur
            if planned >= budget:
                break
        print(f"{folder}: {len(jobs)} clips with usable text; resampling to 24 kHz FLAC ...", flush=True)
        total = 0.0
        with ProcessPoolExecutor(args.workers or os.cpu_count()) as pool:
            for (source, target, text, ident), dur in zip(jobs, pool.map(_resample_one, [(j[0], j[1]) for j in jobs], chunksize=16)):
                if isinstance(dur, str) or not args.min_sec <= dur <= args.max_sec:
                    continue
                rows.append({"id": ident, "text": text, "voice_id": voice, "audio": os.path.relpath(target, out),
                             "duration": round(dur, 3), "source_license": "CC-BY-SA-4.0 (BibleTTS)"})
                total += dur
        voices.append(voice)
        print(f"  {voice}: {sum(r['voice_id'] == voice for r in rows)} clips, {total / 3600:.1f} h", flush=True)

    # 2. Hugging Face sources (already written as 24 kHz FLAC by hf_rows). One voice per source.
    for name in args.source or []:
        voice = name
        total = 0.0
        for path, text, dur in hf_rows(name, audio_dir / name, args):
            if not usable_text(text):
                continue
            ident = f"{name}_{Path(path).stem}"
            rows.append({"id": ident, "text": text, "voice_id": voice, "audio": os.path.relpath(path, out),
                         "duration": round(dur, 3), "source_license": HF_SOURCES[name]["license"]})
            total += dur
            if total >= budget:
                break
        voices.append(voice)
        print(f"  {voice}: {total / 3600:.1f} h", flush=True)
    if not rows:
        raise SystemExit("No usable clips found.")

    # 3. Split by sentence, so a validation/test sentence never appears in training.
    def bucket(text):
        return int(hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest(), 16) % 10000

    held = sorted({bucket(r["text"]) for r in rows})
    random.Random(1).shuffle(held)
    per = max(1, round(len(held) * args.held_out_fraction))
    val_b, test_b = set(held[:per]), set(held[per:2 * per])
    split_rows = {s: [] for s in SPLITS}
    for r in rows:
        b = bucket(r["text"])
        split_rows["validation" if b in val_b else "test" if b in test_b else "train"].append(r)
    for split, items in split_rows.items():
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps({**r, "split": split}, ensure_ascii=False) + "\n")
    from tiny_voca.config import Config

    config = Config(speakers=tuple(voices))
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    summary = {s: {"clips": len(v), "hours": round(sum(r["duration"] for r in v) / 3600, 2)} for s, v in split_rows.items()}
    (out / "summary.json").write_text(json.dumps({"voices": voices, "splits": summary}, indent=2) + "\n")
    print(json.dumps({"voices": voices, "splits": summary}, indent=2))


# ---------------------------------------------------------------------------
# prepare / annotate
# ---------------------------------------------------------------------------
def cmd_prepare(args):
    out = data_dir(args.name)
    for split in SPLITS:
        meta = out / "features" / f"{split}.preparation.json"
        if meta.exists() and json.loads(meta.read_text()).get("complete"):
            print(f"{split}: features already prepared")
            continue
        run([sys.executable, "-m", "tiny_voca.prepare", "--inputs", out / f"{split}.jsonl", "--output", out / "features",
             "--split", split, "--config", out / "config.json", "--workers", args.workers] + (["--resume"] if meta.exists() else []))


def cmd_annotate(args):
    out = data_dir(args.name)
    ann = out / "annotations"
    meta = ann / "annotations.json"
    if meta.exists() and json.loads(meta.read_text()).get("complete"):
        print("annotations already complete")
    else:
        cmd = [sys.executable, "-m", "tiny_voca.annotate", "--features", out / "features", "--output", ann,
               "--dataset-revision", args.name, "--config", out / "config.json", "--device", args.device]
        if args.limit:
            cmd += ["--limit", args.limit]
        if meta.exists():
            cmd.append("--resume")
        run(cmd)
    summary = json.loads((ann / "summary.json").read_text())
    for split, s in summary["splits"].items():
        print(f"{split:<11} accepted {s['accepted']:>6} ({s['accepted_hours']} h), rejected {s['rejected']:>5} {s['rejection_reasons']}")
    if args.backup_dir:
        backup_data(args.name, Path(args.backup_dir))


def backup_data(name, backup_dir):
    """One uncompressed tar of features + annotations on Drive, so a fresh VM can
    resume training without redoing data/prepare/annotate (which must be byte-identical)."""
    out = data_dir(name)
    backup_dir.mkdir(parents=True, exist_ok=True)
    target = backup_dir / "data.tar"
    print(f"Backing up prepared data to {target} ...", flush=True)
    with tarfile.open(str(target) + ".tmp", "w") as tar:
        for item in ("config.json", "summary.json", "features", "annotations", *[f"{s}.jsonl" for s in SPLITS]):
            if (out / item).exists():
                tar.add(out / item, arcname=item)
    os.replace(str(target) + ".tmp", target)
    print(f"  {target.stat().st_size / 1e9:.1f} GB")


def restore_data(name, backup_dir):
    out = data_dir(name)
    meta = out / "annotations" / "annotations.json"
    if meta.exists() and json.loads(meta.read_text()).get("complete"):
        return True
    source = Path(backup_dir) / "data.tar" if backup_dir else None
    if not source or not source.exists():
        return False
    print(f"Restoring prepared data from {source} ...", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source) as tar:
        tar.extractall(out, filter="data")
    # The annotations record where the features were; point them at this VM's copy.
    data = json.loads(meta.read_text())
    data["acoustic_root"] = str((out / "features").resolve())
    meta.write_text(json.dumps(data, indent=2))
    return True


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
RUN_FILES = ("last.pt", "inference.pt", "config.json", "recipe.json", "metrics.jsonl")


def backup_run(run_dir, backup):
    backup.mkdir(parents=True, exist_ok=True)
    for name in RUN_FILES:
        if (run_dir / name).exists():
            shutil.copyfile(run_dir / name, backup / (name + ".tmp"))
            os.replace(backup / (name + ".tmp"), backup / name)


def cmd_train(args):
    from tiny_voca.config import Config

    run_dir = RUNS_ROOT / args.name / args.head
    backup = Path(args.backup_dir) / f"run_{args.head}" if args.backup_dir else None
    if backup and not (run_dir / "last.pt").exists() and (backup / "last.pt").exists():
        print(f"Restoring the run from {backup} ...")
        run_dir.mkdir(parents=True, exist_ok=True)
        for name in RUN_FILES:
            if (backup / name).exists():
                shutil.copyfile(backup / name, run_dir / name)
    if not restore_data(args.name, args.backup_dir):
        meta = data_dir(args.name) / "annotations" / "annotations.json"
        if not meta.exists():
            raise SystemExit("No annotated data on this VM or in the backup: run data, prepare and annotate first.")
    out = data_dir(args.name)
    base = json.loads((out / "config.json").read_text())
    config = Config.from_dict({**base, "head": args.head})
    config_path = out / f"model_config_{args.head}.json"
    config_path.write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    ann = out / "annotations"
    common = ["--train", ann / "train.jsonl", "--validation", ann / "validation.jsonl", "--output", run_dir,
              "--config", config_path, "--steps", args.steps, "--batch-frames", args.batch_frames,
              "--max-seconds", args.chunk_minutes * 60, "--save-every", args.save_every, "--device", args.device]
    if args.head == "source_filter":
        common += ["--gan-start", args.gan_start]
    while True:
        last = run_dir / "last.pt"
        step = 0
        if last.exists():
            import torch

            step = torch.load(last, map_location="cpu", weights_only=True)["step"]
            if step >= args.steps:
                print(f"Training finished at step {step}.")
                break
        run([sys.executable, "-m", "tiny_voca.train", *common, *(["--resume", last] if last.exists() else [])])
        if backup:
            backup_run(run_dir, backup)
            print(f"Backed up step checkpoint to {backup}", flush=True)
    if backup:
        backup_run(run_dir, backup)


# ---------------------------------------------------------------------------
# speak / evaluate / export
# ---------------------------------------------------------------------------
def checkpoint_path(args):
    if getattr(args, "checkpoint", None):
        return Path(args.checkpoint)
    path = RUNS_ROOT / args.name / args.head / "inference.pt"
    saved = Path(args.backup_dir) / f"run_{args.head}" / "inference.pt" if args.backup_dir else None
    # The Drive copy is newer when training continued on another VM.
    if saved and saved.exists() and (not path.exists() or saved.stat().st_mtime > path.stat().st_mtime):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(saved, path)
    if not path.exists():
        raise SystemExit(f"No trained model at {path}")
    return path


def cmd_speak(args):
    cmd = [sys.executable, "-m", "tiny_voca.infer", "--checkpoint", checkpoint_path(args), "--text", args.text,
           "--output", args.output, "--speed", args.speed, "--pitch-range", args.pitch_range, "--device", args.device]
    if args.voice:
        cmd += ["--voice", args.voice]
    run(cmd)


def cmd_evaluate(args):
    """Synthesize held-out test sentences and score them with MMS-1B (Akan): character error rate."""
    import jiwer
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    from tiny_voca.infer import load_model, speak_text

    model = load_model(checkpoint_path(args), args.device)
    from tiny_voca.data import wave_float

    # Annotated test rows: their recordings are in the feature files (the clips
    # themselves are not part of the Drive backup).
    ann = data_dir(args.name) / "annotations"
    rows = [json.loads(line) for line in (ann / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    features = Path(json.loads((ann / "annotations.json").read_text())["acoustic_root"])
    random.Random(0).shuffle(rows)
    rows = rows[:args.count]
    processor = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="aka")
    asr = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="aka", ignore_mismatched_sizes=True).to(args.device).eval()

    def transcribe(wave, sr):
        audio = resample_poly(wave, 2, 3) if sr == 24000 else wave
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            ids = asr(**inputs).logits.argmax(-1)[0]
        return processor.decode(ids)

    def norm(text):
        from tiny_voca.text import normalize_text

        return " ".join("".join(c for c in normalize_text(text).lower() if c.isalpha() or c.isspace()).split())

    out_dir = RUNS_ROOT / args.name / args.head / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    refs, hyps_tts, hyps_rec = [], [], []
    for i, r in enumerate(rows):
        wave, _ = speak_text(model, r["text"], r["speaker"])
        wave = wave.numpy()
        sf.write(out_dir / f"{i:03d}.wav", wave, SAMPLE_RATE)
        recorded = wave_float(torch.load(features / r["path"], map_location="cpu", weights_only=True)["wave"]).numpy()
        sr = SAMPLE_RATE
        refs.append(norm(r["text"]))
        hyps_tts.append(norm(transcribe(wave, SAMPLE_RATE)))
        hyps_rec.append(norm(transcribe(recorded, sr)))
    result = {"sentences": len(refs), "cer_tiny_voice": round(jiwer.cer(refs, hyps_tts), 4),
              "cer_recordings": round(jiwer.cer(refs, hyps_rec), 4)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("The recordings' CER is the ASR's own error on this voice: the closer the tiny voice gets to it, the better.")


def cmd_export(args):
    output = Path(args.output or RUNS_ROOT / args.name / args.head / f"{args.name}.onnx")
    run([sys.executable, "-m", "tiny_voca.export", "--checkpoint", checkpoint_path(args), "--output", output])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def named(parser):
        parser.add_argument("--name", default="twi", help="Voice name: data/processed/tiny/<name>, models/tts_tiny/<name>")
        parser.add_argument("--backup-dir", help="Drive folder for backups, e.g. /content/drive/MyDrive/ghana_tiny/<name>")
        return parser

    def with_head(parser, default="vocos"):
        parser.add_argument("--head", choices=("source_filter", "vocos"), default=default,
                            help="vocos: more natural, PyTorch only; source_filter: smallest, exports to ONNX for browsers")
        return parser

    d = named(sub.add_parser("data", help="build 24 kHz clips and train/validation/test manifests"))
    d.add_argument("--input", action="append", help="Folder of audio + same-name .txt (BibleTTS); one voice per folder")
    d.add_argument("--voice-names", nargs="*", default=[], help="Names for the --input voices (default twi, voice1, ...)")
    d.add_argument("--source", action="append", help="Hugging Face source from train_tts_f5.HF_SOURCES; one voice per source")
    d.add_argument("--max-hours", type=float, default=0, help="Hours per voice (0 = all)")
    d.add_argument("--min-sec", type=float, default=1.0)
    d.add_argument("--max-sec", type=float, default=20.0)
    d.add_argument("--held-out-fraction", type=float, default=0.02, help="Share of sentences for validation, and again for test")
    d.add_argument("--workers", type=int, default=0)
    d.add_argument("--force", action="store_true")
    d.set_defaults(func=cmd_data)

    pr = named(sub.add_parser("prepare", help="acoustic features (CPU, parallel)"))
    pr.add_argument("--workers", type=int, default=0)
    pr.set_defaults(func=cmd_prepare)

    a = named(sub.add_parser("annotate", help="letter durations by forced alignment (GPU)"))
    a.add_argument("--device", default="cuda")
    a.add_argument("--limit", type=int, default=0, help="Only the first N clips per split (smoke test)")
    a.set_defaults(func=cmd_annotate)

    t = with_head(named(sub.add_parser("train", help="train (resumable, backed up every chunk)")))
    t.add_argument("--steps", type=int, default=60000)
    t.add_argument("--batch-frames", type=int, default=9000)
    t.add_argument("--gan-start", type=int, default=8000)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--device", default="cuda")
    t.add_argument("--chunk-minutes", type=float, default=30, help="Back up to Drive after each chunk of this length")
    t.set_defaults(func=cmd_train)

    s = with_head(named(sub.add_parser("speak", help="text -> wav")))
    s.add_argument("--text", required=True)
    s.add_argument("--output", default="outputs/tiny_sample.wav")
    s.add_argument("--voice")
    s.add_argument("--checkpoint")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--pitch-range", type=float, default=1.0)
    s.add_argument("--device", default="cpu")
    s.set_defaults(func=cmd_speak)

    e = with_head(named(sub.add_parser("evaluate", help="CER of synthesized test sentences (MMS-1B Akan ASR)")))
    e.add_argument("--count", type=int, default=50)
    e.add_argument("--checkpoint")
    e.add_argument("--device", default="cuda")
    e.set_defaults(func=cmd_evaluate)

    x = with_head(named(sub.add_parser("export", help="ONNX export (source_filter head)")), "source_filter")
    x.add_argument("--checkpoint")
    x.add_argument("--output")
    x.set_defaults(func=cmd_export)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
