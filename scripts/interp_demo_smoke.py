"""CPU smoke test for scripts/interp_demo.py: both directions end to end, cold (model load) and warm.

The real models (MMS-1B-all 3.9 GB, NLLB-1.3B 2.7 GB, F5 Twi) do not fit a 2-core / 3.8 GB CPU
box, so this builds stand-ins that run the same code paths:

  Twi ASR      tiny random wav2vec2 in the mms-1b-all layout (train_asr_mms make-tiny-model) plus a
               "fine-tuned" adapter dir written by train_asr_mms.save_adapter (extended vocab), so
               TwiASR loads it exactly as it will load MyDrive/ghana_asr/aka_v1/best_adapter
  MT           tiny random NLLB-architecture model with the real NLLB tokenizer
               (synth_make_tiny_nllb.py); output is noise, capped at 24 tokens so the TTS stage
               speaks a sentence-length string instead of 256 random tokens
  English ASR  facebook/wav2vec2-base-960h (real)
  English TTS  Kokoro-82M af_heart (real)
  Twi TTS      --tw-tts f5 with no F5 files -> exercises the fallback to facebook/mms-tts-aka (real)

    python scripts/interp_demo_smoke.py --twi-wav tw.wav --en-wav en.wav --work /tmp/x --out results/...

Without --en-wav, an English clip is synthesised with Kokoro bm_george (a different voice from the
af_heart output voice).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

EN_TEXT = "Good morning. Where is the nearest hospital? My child is sick."


def build_stand_ins(work: Path) -> dict:
    import train_asr_mms as T
    tiny_mms, adapter, tiny_nllb = work / "tiny-mms", work / "tiny-mms-ft" / "best_adapter", work / "tiny-nllb"
    if not (tiny_mms / "config.json").exists():
        T.main(["make-tiny-model", str(tiny_mms)])
    if not (adapter / "adapter.aka_ft.safetensors").exists():
        vocab = T.build_vocab(T.base_vocab(str(tiny_mms)), extend=True)
        T.save_adapter(T.load_model(str(tiny_mms), vocab, None, "cpu"), vocab, adapter, {"smoke": True})
    if not (tiny_nllb / "config.json").exists():
        subprocess.run([sys.executable, str(HERE / "synth_make_tiny_nllb.py"), "--out", str(tiny_nllb)], check=True)
    return {"tw_asr_model": str(tiny_mms), "tw_asr_adapter": str(adapter), "mt_model": str(tiny_nllb)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--twi-wav", required=True)
    p.add_argument("--twi-ref", default="", help="transcript of --twi-wav (reported only)")
    p.add_argument("--en-wav", default="")
    p.add_argument("--work", required=True, help="scratch dir for the tiny models (delete afterwards)")
    p.add_argument("--out", required=True, help="results dir (summary.json + output wavs)")
    p.add_argument("--repeats", type=int, default=2, help="runs per direction; the first includes model loading")
    a = p.parse_args(argv)

    import logging

    import numpy as np
    import soundfile as sf

    import interp_demo as D
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    cfg = D.Config(device="cpu", en_asr_model="facebook/wav2vec2-base-960h", mt_fallback="", num_beams=1,
                   mt_max_new_tokens=24,  # the random tiny NLLB never stops; real NLLB ends at EOS
                   tw_tts="f5", f5_ckpt=str(work / "no-f5"), f5_vocab=str(work / "no-f5" / "vocab.txt"),
                   f5_ref_wav=str(work / "no-f5" / "ref.wav"), **build_stand_ins(work))
    interp = D.Interpreter.from_config(cfg)

    en_wav = a.en_wav
    if not en_wav:
        import synth_pairs as S
        k = S.KokoroTTS("cpu")
        en_wav = str(work / "en_input_bm_george.wav")
        sf.write(en_wav, k.synth([EN_TEXT], ["bm_george"])[0], k.sr)
        del k

    runs = []
    for direction, wav_path, ref in (("tw2en", a.twi_wav, a.twi_ref), ("en2tw", en_wav, "" if a.en_wav else EN_TEXT)):
        audio = D.read_audio(wav_path)
        for i in range(a.repeats):
            r = interp.run(direction, audio=audio)
            s = r.summary() | {"run": i + 1, "input_file": wav_path, "input_reference": ref}
            if r.audio is not None:
                f = out / f"{direction}_run{i + 1}.wav"
                sf.write(f, r.audio, r.sr)
                s["output_file"] = f.name
                s["output_peak"] = round(float(np.abs(r.audio).max()), 3) if len(r.audio) else 0.0
            runs.append(s)
            print(json.dumps(s, ensure_ascii=False))
        r = interp.run(direction, text="Me din de Ama." if direction == "tw2en" else "Thank you very much.")
        runs.append(r.summary() | {"run": "typed-text"})
    import torch
    summary = {"device": "cpu", "torch_threads": torch.get_num_threads(), "config": vars(cfg), "runs": runs}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
