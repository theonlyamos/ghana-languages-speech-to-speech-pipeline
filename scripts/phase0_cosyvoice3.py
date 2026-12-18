#!/usr/bin/env python3
"""Phase 0: CosyVoice 3 streaming zero-shot TTS latency on one GPU (English).

Run inside its own Python 3.10 venv (torch 2.3.1, transformers 4.51.3, onnxruntime-gpu
1.18.0, CosyVoice's requirements.txt): CosyVoice's pins clash with NeMo and F5-TTS.
See phase0_full_duplex_colab.ipynb section E for the install.

It calls inference_zero_shot(..., stream=True) with an English reference clip and its
transcript. Timing: one COLD call (sentence 0, the first synthesis after loading, so it
pays CUDA/cuDNN/TensorRT/vLLM warm-up), then a WARM pass over every sentence. Per call it
records time to first audio (ttfa), every chunk's arrival time and length, the smallest
playback start delay that never stalls (gapless_start_secs), the real-time factor and the
text-normalizer time; ttfa_warm_* and rtf are warm-pass only. Peak VRAM is torch's.

Speed options (see CosyVoice's vllm_example.py; defaults are the fast, safe ones):
  --fp16          autocast the LLM and flow (CosyVoice3(fp16=True)).
  --load-trt      TensorRT flow-decoder estimator (built from the bundled ONNX on first
                  use and cached as flow.decoder.estimator.<fp>.mygpu.plan; the build
                  time is in trt_build_secs, not in any ttfa).
  --load-vllm     vLLM for the LLM (needs a venv with vllm; see the notebook).
  hop reset       CosyVoice2/3Model.tts() doubles self.token_hop_len after every streamed
                  chunk (25 -> 50 -> 100 tokens) and never resets it, so after the first
                  sentence every call waits for 100 tokens (4 s of audio) + lookahead before
                  its first chunk: short sentences came out as ONE chunk with ttfa ~ total
                  time. The script resets it to --token-hop-len (25, the trained chunk size)
                  before every call; --no-hop-reset keeps the upstream behaviour.
  speaker cache   the reference clip's speech tokens, mel and speaker embedding are
                  extracted once (add_zero_shot_spk) instead of on every call;
                  --no-spk-cache turns it off. WAVs and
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
import subprocess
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


def gapless_start_secs(arrivals) -> float | None:
    """Smallest playback start delay (from the request) that never stalls.

    arrivals: [(arrival_secs, chunk_audio_secs), ...] in order. Chunk k must have arrived
    by the time playback reaches it, i.e. start + audio_before_k >= arrival_k.
    """
    need, before = None, 0.0
    for t, dur in arrivals:
        need = t - before if need is None else max(need, t - before)
        before += dur
    return need


def warm_stats(rows) -> dict:
    """Aggregate warm-pass rows: ttfa mean/p50/max, gapless start mean/max, rtf (sum/sum)."""
    import statistics

    ttfa = [r["ttfa_secs"] for r in rows if r.get("ttfa_secs") is not None]
    gap = [r["gapless_start_secs"] for r in rows if r.get("gapless_start_secs") is not None]
    run = sum(r["run_secs"] for r in rows)
    audio = sum(r["audio_secs"] for r in rows)
    return {"ttfa_warm_mean_secs": statistics.fmean(ttfa) if ttfa else None,
            "ttfa_warm_p50_secs": statistics.median(ttfa) if ttfa else None,
            "ttfa_warm_max_secs": max(ttfa) if ttfa else None,
            "gapless_start_warm_mean_secs": statistics.fmean(gap) if gap else None,
            "gapless_start_warm_max_secs": max(gap) if gap else None,
            "warm_run_secs": run, "warm_audio_secs": audio, "rtf": run / audio if audio else None}


def repo_commit(repo) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def versions() -> dict:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for n in ("torch", "torchaudio", "transformers", "onnxruntime-gpu", "onnxruntime", "numpy", "tensorrt",
              "tensorrt-cu12", "vllm"):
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


def trt_plan_path(model_dir: str, fp16: bool) -> Path:
    """Where CosyVoice3(load_trt=True) caches its TensorRT engine (built from the ONNX if missing)."""
    return Path(model_dir) / f"flow.decoder.estimator.{'fp16' if fp16 else 'fp32'}.mygpu.plan"


def load_model(repo: Path, model_dir: str, fp16: bool = False, load_trt: bool = False, load_vllm: bool = False):
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "third_party" / "Matcha-TTS"))
    if load_vllm:
        # Keep vLLM's engine in this process, so the model registration below is the one it sees.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import ModelRegistry
        from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
        ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)
    from cosyvoice.cli.cosyvoice import CosyVoice3
    return CosyVoice3(model_dir, load_trt=load_trt, load_vllm=load_vllm, fp16=fp16)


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


def run(args, out_dir: Path, state: dict) -> dict:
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
    plan = trt_plan_path(args.model_dir, args.fp16)
    plan_cached = plan.is_file() and plan.stat().st_size > 0
    t0 = time.perf_counter()
    model = load_model(Path(args.cosyvoice_repo), args.model_dir, fp16=args.fp16, load_trt=args.load_trt,
                       load_vllm=args.load_vllm)
    load_secs = time.perf_counter() - t0
    # "wetext", "ttsfrd", "" (CosyVoice found no text normalizer) or None (no frontend attribute).
    frontend = getattr(model, "frontend", None)
    text_frontend = getattr(frontend, "text_frontend", None)
    sr = int(model.sample_rate)
    ptext = prompt_text(args.en_ref_text)
    inner = getattr(model, "model", None)
    hop_reset = (not args.no_hop_reset) and hasattr(inner, "token_hop_len")

    spk_id, spk_secs = "", None
    if not args.no_spk_cache and hasattr(model, "add_zero_shot_spk"):
        state["stage"] = "spk_cache"
        t0 = time.perf_counter()
        norm = frontend.text_normalize(ptext, split=False) if hasattr(frontend, "text_normalize") else ptext
        model.add_zero_shot_spk(norm, args.en_ref, "en_ref")
        spk_secs = time.perf_counter() - t0
        spk_id = "en_ref"

    try:
        from cosyvoice.utils.common import set_all_random_seed
    except ImportError:
        set_all_random_seed = None

    def synth(i: int, text: str, phase: str) -> dict:
        state["stage"] = "synth"
        if set_all_random_seed is not None:
            set_all_random_seed(args.seed + i)
        norm_secs = None
        if hasattr(frontend, "text_normalize"):  # diagnostic only, outside the timed call
            t0 = time.perf_counter()
            frontend.text_normalize(text, split=True)
            norm_secs = time.perf_counter() - t0
        if hop_reset:
            inner.token_hop_len = args.token_hop_len
        kw = {"zero_shot_spk_id": spk_id} if spk_id else {}
        chunks, arrivals, n_yields, ttfa = [], [], 0, None
        sync()
        t = time.perf_counter()
        # Chunks come back as CPU tensors (CosyVoice calls .cpu(), which waits for the GPU), so
        # their arrival times are real; no device-wide sync inside the loop (it would also wait
        # on the LLM thread's stream).
        for j in model.inference_zero_shot(text, ptext, args.en_ref, stream=True, **kw):
            now = time.perf_counter() - t
            n_yields += 1
            chunk = j["tts_speech"].reshape(-1).float().cpu()
            if chunk.numel() == 0:
                continue
            if ttfa is None:  # time to the first chunk that actually carries audio
                ttfa = now
            chunks.append(chunk)
            arrivals.append((now, chunk.numel() / sr))
        sync()
        secs = time.perf_counter() - t
        if not chunks:
            raise RuntimeError(f"sentence {i} produced no audio ({n_yields} chunks, all empty): {text!r}")
        wav = torch.cat(chunks).numpy()
        audio = len(wav) / sr
        name = f"en_{i:02d}{'_cold' if phase == 'cold' else ''}.wav"
        state["stage"] = "save"
        save_wav(out_dir / name, wav, sr)
        gap = gapless_start_secs(arrivals)
        print(f"[cosyvoice3] {phase} {i}: TTFA {ttfa:.3f}s, gapless start {gap:.3f}s, {audio:.2f}s audio "
              f"in {secs:.2f}s, {len(chunks)} chunks")
        return {"i": i, "phase": phase, "text": text, "ttfa_secs": ttfa, "gapless_start_secs": gap,
                "run_secs": secs, "audio_secs": audio, "rtf": secs / audio, "chunks": len(chunks),
                "empty_chunks": n_yields - len(chunks), "chunk_arrivals": [[round(a, 4), round(d, 4)] for a, d in arrivals],
                "text_normalize_secs": norm_secs, "wav": name}

    sents = SENTENCES[: 2 if args.quick else 5]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    rows = [synth(0, sents[0], "cold")]
    rows += [synth(i, text, "warm") for i, text in enumerate(sents)]
    warm = warm_stats(rows[1:])
    run_secs = sum(r["run_secs"] for r in rows)
    audio_secs = sum(r["audio_secs"] for r in rows)
    return {"status": "ok", "stage": "done", **dev, "tag": args.tag, "model_dir": args.model_dir,
            "cosyvoice_commit": repo_commit(args.cosyvoice_repo), "sample_rate": sr,
            "settings": {"fp16": args.fp16, "load_trt": args.load_trt, "load_vllm": args.load_vllm,
                         "hop_reset": hop_reset, "token_hop_len": args.token_hop_len if hop_reset else None,
                         "spk_cache": bool(spk_id), "seed": args.seed},
            "load_secs": load_secs, "trt_plan": str(plan) if args.load_trt else None,
            "trt_build_secs_in_load": (load_secs if args.load_trt and not plan_cached else None),
            "spk_cache_secs": spk_secs, "text_frontend": text_frontend, "prompt_text": ptext, "en_ref": args.en_ref,
            "rows": rows, "ttfa_cold_secs": rows[0]["ttfa_secs"], "gapless_start_cold_secs": rows[0]["gapless_start_secs"],
            **warm, "run_secs": run_secs, "audio_secs": audio_secs,
            "rtf_incl_cold": run_secs / audio_secs if audio_secs else None,
            # torch allocations only; onnxruntime's CUDA arena, TensorRT and vLLM's own pools are not all counted.
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1) if cuda else None}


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
    ap.add_argument("--tag", default=None, help="write to <out>/cosyvoice3/<tag>/ (one folder per setting)")
    ap.add_argument("--fp16", action="store_true", help="fp16 autocast for LLM and flow")
    ap.add_argument("--load-trt", action="store_true", help="TensorRT flow-decoder estimator")
    ap.add_argument("--load-vllm", action="store_true", help="vLLM for the LLM (venv must have vllm)")
    ap.add_argument("--token-hop-len", type=int, default=25,
                    help="streaming hop in speech tokens, reset before every call (25 = trained chunk size)")
    ap.add_argument("--no-hop-reset", action="store_true",
                    help="keep CosyVoice's growing token_hop_len across calls (upstream behaviour)")
    ap.add_argument("--no-spk-cache", action="store_true",
                    help="re-extract the reference clip's features on every call")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = resolve_out(args.out, args.quick, args.exact_out)
    res_path = out / "cosyvoice3" / (args.tag or "") / "results.json"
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
        res = run(args, res_path.parent, state)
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
