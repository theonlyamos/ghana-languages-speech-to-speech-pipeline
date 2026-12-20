# English ↔ Twi interpreter demo (plan stage 4)

`scripts/interp_demo.py` is a Gradio app that chains speech recognition → translation → speech in
both directions, one utterance at a time, and shows the transcript, the translation and per-stage
timings (ASR / MT / TTS, plus model loading on the first request).

| direction | ASR | MT | TTS |
|---|---|---|---|
| Twi → English (`tw2en`) | `facebook/mms-1b-all` + stage-1 aka adapter (`MyDrive/ghana_asr/aka_v1/best_adapter`, test WER 37.4) | fine-tuned NLLB-1.3B `MyDrive/ghana_sts/mt/run1/final_bf16`, `aka_Latn → eng_Latn` | Kokoro-82M `af_heart` |
| English → Twi (`en2tw`) | `openai/whisper-small` (or any wav2vec2 CTC model) | same model, `eng_Latn → aka_Latn` | **provisional** Twi voice: F5 Twi v2 (`--tw-tts f5`) or `facebook/mms-tts-aka` (`--tw-tts mms`) |

Model code is reused, not rewritten: the MMS adapter loads through `train_asr_mms.load_model`
(from `interp-asr-prep`), and the translator, Whisper/CTC, Kokoro, F5 and MMS-TTS wrappers come
from `synth_pairs.py` (from `interp-synth-prep`).

Fallbacks: a missing adapter → the stock MMS aka adapter (WER ~57); an MT path that does not load →
`--mt-fallback` (default `facebook/nllb-200-distilled-600M`); missing F5 files → MMS-TTS aka. Each
fallback is logged and shown in the result notes. The UI labels the Twi voice as provisional
because the voice retrain (stage 3) is undecided.

## Launch

On Colab (L4 is enough): open `interp_demo_colab.ipynb`, run the cells in order. It mounts Drive,
checks the model paths, clones the `interp-demo` branch, installs packages and runs

    python scripts/interp_demo.py serve --share --preload

which prints a `gradio.live` link. **The branch must be on GitHub first** (it is local-only now).
Stop the runtime when the demo is over (L4 ≈ 2.73 CU/h).

Locally / any machine:

    python scripts/interp_demo.py serve [--share] [--preload] [--port 7860]
    python scripts/interp_demo.py run --direction tw2en --audio clip.wav --out out.wav
    python scripts/interp_demo.py run --direction en2tw --text "Good morning" --out out.wav

Every model path is a flag and an `INTERP_<NAME>` environment variable (flag > env > default); see
`--help`. Useful ones: `--tw-asr-adapter`, `--mt-model`, `--mt-fallback`, `--en-asr-model`,
`--tw-tts f5|mms`, `--f5-ckpt` (a `.pt`, or a directory: newest `model_*.pt`), `--f5-vocab`,
`--f5-ref-wav`, `--f5-ref-text` (file or text), `--f5-speed` (1.0), `--num-beams` (4),
`--mt-max-new-tokens` (200). The API endpoints are `/tw2en` and `/en2tw` (gradio_client).

## Checks run on CPU (20 Dec 2026)

Machine: 2 cores, 3.8 GB RAM, no GPU. The real models do not fit (mms-1b-all 3.9 GB, NLLB-1.3B), and
the HF cache has no NLLB weights (600M: tokenizer only), so the smoke test
(`scripts/interp_demo_smoke.py`) uses stand-ins that go through the same code:

- Twi ASR: tiny random wav2vec2 in the mms-1b-all layout + an adapter dir written by
  `train_asr_mms.save_adapter` (loads exactly as `best_adapter` will). Output is noise.
- MT: tiny random NLLB with the real NLLB tokenizer, capped at 24 tokens. Output is noise.
- English ASR: `facebook/wav2vec2-base-960h` (real). English TTS: Kokoro `af_heart` (real).
- Twi TTS: `--tw-tts f5` with no F5 files → falls back to MMS-TTS aka (real).
- Inputs: WAXAL Twi clip `tonediag/refs/waxal_s3.wav` (8.2 s, "Wɔwoo me Dwoada nti mehyɛ atade fitaa
  wɔ Dwoada biara."); English clip synthesised with Kokoro `bm_george` ("Good morning. Where is the
  nearest hospital? My child is sick.", 4.6 s).

Results (`results/interp_demo_2026-12-20/cpu_smoke/summary.json`; seconds; Total excludes loading):

| run | ASR | MT | TTS | Total | loading | output audio |
|---|---|---|---|---|---|---|
| tw2en #1 (cold) | 0.02 | 0.07 | 28.25 | 28.81 | asr 0.14, mt 2.15, tts 0.68 | 45.0 s |
| tw2en #2 | 0.01 | 0.06 | 26.96 | 27.03 | – | 45.0 s |
| en2tw #1 (cold) | 1.31 | 0.07 | 1.23 | 2.62 | asr 0.24, tts 0.37 | 4.5 s |
| en2tw #2 | 0.46 | 0.07 | 1.01 | 1.54 | – | 4.5 s |

English ASR got the clip right ("Good morning where is the nearest hospital my child is sick").
The tw2en TTS time is Kokoro reading 24 random NLLB tokens, which it spells out as 45 s of audio
(RTF ≈ 0.6 on this CPU); a real sentence-length translation will be a few seconds. ASR and MT
timings here say nothing about the real 1B models. Output WAVs were noise and were not kept.

The app was also started with `serve` on CPU and called through `gradio_client` on `/en2tw` (typed
text) and `/tw2en` (the WAXAL clip); both returned transcript, translation, audio and the timing table.

Unit tests: `python -m pytest tests/test_interp_demo.py` (fake stage models, no downloads).

## For the GPU run

- Push `interp-demo` (or merge to `main` and set `BRANCH`) before opening the notebook.
- First load reads mms-1b-all (3.9 GB) and Whisper-small from the hub, plus the adapter, NLLB-1.3B and
  F5 from Drive; `--preload` does it before the link is shared.
- Check `MyDrive/ghana_f5/models/tts_f5/twi_v2` holds the v2 checkpoint you want; pass a specific
  `.pt` with `INTERP_F5_CKPT` otherwise (a directory picks the newest `model_*.pt`).
- Not exercised on CPU: Whisper-small (only wav2vec2 was), the F5 Twi backend (only its fallback),
  bf16 autocast on CUDA, and the real fine-tuned adapter/NLLB checkpoints.
