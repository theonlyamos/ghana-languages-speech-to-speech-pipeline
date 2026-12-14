#!/usr/bin/env python3
"""Phase 0: CosyVoice 3 streaming zero-shot TTS latency on one GPU (English).

Run inside its own Python 3.10 venv (torch 2.3.1, transformers 4.51.3, onnxruntime-gpu
1.18.0, CosyVoice's requirements.txt): CosyVoice's pins clash with NeMo and F5-TTS.
See phase0_full_duplex_colab.ipynb section E for the install.

For each English sentence it calls inference_zero_shot(..., stream=True) with an English
reference clip and its transcript, and measures time to first audio (cold = first
sentence, warm = the rest), full real-time factor and peak VRAM. WAVs and
<out>/cosyvoice3/results.json are written atomically; results.json records the device,
GPU name, whether it is an L4, and CosyVoice's active text normalizer (text_frontend:
"wetext", "ttsfrd", "" for none, or null if the model has no frontend). Any validation,
load, synthesis or save failure (including a sentence that yields no audio) is written
to results.json as {"status": "error", "stage", "error", "traceback", "versions"} and
the script exits with code 1. --require-cuda makes a CPU-only run an error instead of a slow "ok".

Example:
  /content/cv3venv/bin/python scripts/phase0_cosyvoice3.py --cosyvoice-repo /content/CosyVoice \\
      --model-dir /content/Fun-CosyVoice3-0.5B-2512 --out /content/drive/MyDrive/ghana_sts/phase0 --quick \\
      --en-ref basic_ref_en.wav --en-ref-text "Some call me nature, others call me mother nature."
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
SENTENCES = [
    "Good morning, and welcome to the interpreter test.",
    "Please tell me where the nearest clinic is located.",
    "The market opens early on Saturday, so we should leave before seven.",
    "I would like to send some money to my mother in Kumasi.",
    "Thank you for waiting; your appointment is confirmed for tomorrow afternoon.",
]


def resolve_out(out, quick: bool, exact_out: bool = False) -> Path:
    root = Path(out)
    return root if exact_out else root / ("quick" if quick else "full")


def write_json_atomic(path: Path, obj) -> Path:
    if not obj:
        raise ValueError(f"refusing to write an empty result to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)
    return path


def versions() -> dict:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for n in ("torch", "torchaudio", "transformers", "onnxruntime-gpu", "onnxruntime", "numpy"):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    try:
        import torch
        out["cuda_available"] = torch.cuda.is_available()
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        out["torch_cuda"] = torch.version.cuda
    except Exception as e:  # torch missing or broken is itself a diagnostic
        out["torch_import_error"] = repr(e)
    return out


def device_info() -> dict:
    """Where the run happened: device "cuda"/"cpu", GPU name (None without CUDA), is_l4."""
    try:
        import torch
        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else None
    except Exception:  # torch missing/broken: recorded in versions()
        return {"device": None, "gpu_name": None, "is_l4": False}
    return {"device": "cuda" if cuda else "cpu", "gpu_name": name, "is_l4": "L4" in (name or "")}


def prompt_text(transcript: str) -> str:
    """CosyVoice 3 zero-shot prompt format: system prompt, <|endofprompt|>, then the transcript."""
    t = transcript.strip()
    return t if "<|endofprompt|>" in t else PROMPT_PREFIX + t


def load_model(repo: Path, model_dir: str):
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "third_party" / "Matcha-TTS"))
    try:
        from cosyvoice.cli.cosyvoice import AutoModel
        return AutoModel(model_dir=model_dir)
    except ImportError:
        from cosyvoice.cli.cosyvoice import CosyVoice3
        return CosyVoice3(model_dir)


def save_wav(path: Path, wav, sr: int):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.wav")
    try:
        import soundfile as sf
        sf.write(tmp, np.asarray(wav, dtype=np.float32), sr)
    except ImportError:
        import torch
        import torchaudio
        torchaudio.save(str(tmp), torch.as_tensor(wav).reshape(1, -1), sr)
    os.replace(tmp, path)


def run(args, out: Path, state: dict) -> dict:
    import torch

    cuda = torch.cuda.is_available()
    dev = device_info()

    def sync():
        if cuda:
            torch.cuda.synchronize()

    state["stage"] = "validate"
    if not args.en_ref or not Path(args.en_ref).is_file() or Path(args.en_ref).stat().st_size == 0:
        raise FileNotFoundError(f"English reference clip not found or empty: {args.en_ref!r} (pass --en-ref)")
    if not args.en_ref_text or not args.en_ref_text.strip():
        raise ValueError("--en-ref-text is required (the exact transcript of --en-ref)")
    if args.require_cuda and not cuda:
        raise RuntimeError("--require-cuda: CUDA is not available in this venv (torch "
                           f"{torch.__version__}, CUDA build {torch.version.cuda})")

    state["stage"] = "load"
    t0 = time.perf_counter()
    model = load_model(Path(args.cosyvoice_repo), args.model_dir)
    load_secs = time.perf_counter() - t0
    # "wetext", "ttsfrd", "" (CosyVoice found no text normalizer) or None (no frontend attribute).
    text_frontend = getattr(getattr(model, "frontend", None), "text_frontend", None)
    sr = int(model.sample_rate)
    ptext = prompt_text(args.en_ref_text)

    state["stage"] = "synth"
    sents = SENTENCES[: 2 if args.quick else 5]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, text in enumerate(sents):
        state["stage"] = "synth"
        chunks, n_yields, ttfa = [], 0, None
        sync()
        t = time.perf_counter()
        for j in model.inference_zero_shot(text, ptext, args.en_ref, stream=True):
            sync()
            n_yields += 1
            chunk = j["tts_speech"].reshape(-1).float().cpu()
            if chunk.numel() == 0:
                continue
            if ttfa is None:  # time to the first chunk that actually carries audio
                ttfa = time.perf_counter() - t
            chunks.append(chunk)
        sync()
        secs = time.perf_counter() - t
        if not chunks:
            raise RuntimeError(f"sentence {i} produced no audio ({n_yields} chunks, all empty): {text!r}")
        wav = torch.cat(chunks).numpy()
        audio = len(wav) / sr
        name = f"en_{i:02d}.wav"
        state["stage"] = "save"
        save_wav(out / "cosyvoice3" / name, wav, sr)
        rows.append({"i": i, "text": text, "ttfa_secs": ttfa, "run_secs": secs, "audio_secs": audio,
                     "rtf": secs / audio, "chunks": len(chunks), "empty_chunks": n_yields - len(chunks),
                     "wav": name})
        print(f"[cosyvoice3] {i}: TTFA {ttfa:.3f}s, {audio:.2f}s audio in {secs:.2f}s")

    warm = [r["ttfa_secs"] for r in rows[1:] if r["ttfa_secs"] is not None]
    run_secs = sum(r["run_secs"] for r in rows)
    audio_secs = sum(r["audio_secs"] for r in rows)
    return {"status": "ok", "stage": "done", **dev, "model_dir": args.model_dir, "sample_rate": sr, "load_secs": load_secs,
            "text_frontend": text_frontend, "prompt_text": ptext, "en_ref": args.en_ref, "rows": rows,
            "ttfa_cold_secs": rows[0]["ttfa_secs"] if rows else None,
            "ttfa_warm_mean_secs": sum(warm) / len(warm) if warm else None,
            "run_secs": run_secs, "audio_secs": audio_secs, "rtf": run_secs / audio_secs if audio_secs else None,
            # torch allocations only; onnxruntime's CUDA arena is not counted.
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cosyvoice-repo", default="/content/CosyVoice", help="recursive clone of FunAudioLLM/CosyVoice")
    ap.add_argument("--model-dir", default="/content/Fun-CosyVoice3-0.5B-2512",
                    help="snapshot_download of FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
    ap.add_argument("--out", default="phase0_out")
    ap.add_argument("--quick", action="store_true", help="2 sentences instead of 5; writes to <out>/quick")
    ap.add_argument("--exact-out", action="store_true")
    ap.add_argument("--en-ref", default=None, help="English reference wav")
    ap.add_argument("--en-ref-text", default=None, help="its exact transcript")
    ap.add_argument("--force", action="store_true", help="re-run even if results.json says ok")
    ap.add_argument("--require-cuda", action="store_true",
                    help="fail (stage validate) if CUDA is unavailable instead of timing on CPU")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = resolve_out(args.out, args.quick, args.exact_out)
    res_path = out / "cosyvoice3" / "results.json"
    if not args.force and res_path.exists():
        try:
            existing = json.loads(res_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, dict) and existing.get("status") == "ok":
            print(f"[cosyvoice3] already done: {res_path}")
            return 0
    state = {"stage": "import"}
    try:
        res = run(args, out, state)
    except BaseException as e:  # noqa: BLE001 - every failure must leave a diagnostic
        if isinstance(e, KeyboardInterrupt):
            raise
        res = {"status": "error", "stage": state["stage"], "error": repr(e)[:2000],
               "traceback": traceback.format_exc()[-8000:]}
        print(f"[cosyvoice3] FAILED at {state['stage']}: {e!r}", file=sys.stderr)
    for k, v in device_info().items():
        res.setdefault(k, v)
    res["versions"] = versions()
    res["quick"] = bool(args.quick)
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json_atomic(res_path, res)
    print(f"[cosyvoice3] {res['status']} -> {res_path}")
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
