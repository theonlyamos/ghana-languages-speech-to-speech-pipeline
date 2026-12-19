# Twi F5-TTS fine-tune on Colab L4: bucketed speed + intelligibility (2026-12-18)

Checkpoint: `ghana_f5/models/tts_f5/twi/model_backup_b.pt` (EMA, fp16 per f5_tts 1.2.0), the voice's own
`ref.wav` (8.0 s) + `ref.txt`, NFE 32, seed 0. One L4 session (`f5twi`), 07:55-08:30 UTC.
CU balance 988.21 before, 986.70 after: **1.51 CU** used, including about 10 min spent waiting for Drive consent.

## Speed (scripts/phase0_checks.py f5, length-bucketed, 64 WAXAL Akan test sentences)

| B | RTF | audio-h/GPU-h | CU / 100 h audio | pad_waste_frac | mean SM MHz | mean W / limit | peak VRAM MB | 17 Dec RTF (input order) | 17 Dec CU / 100 h |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.311 | 3.22 | 84.8 | 0.000 | 1124 | 72 / 72 | 828 | 0.357 | 97.6 |
| 2 | 0.328 | 3.05 | 89.7 | 0.005 | 1032 | 72 / 72 | 940 | 0.403 | 110.0 |
| 4 | 0.387 | 2.58 | 105.8 | 0.022 | 951 | 72 / 72 | 1163 | 0.523 | 142.7 |
| 8 | 0.452 | 2.21 | 123.4 | 0.049 | 960 | 72 / 72 | 1616 | 0.633 | 172.7 |

- B = 1 is still the fastest per audio-hour. Bucketing removes padding (waste ≤ 5%), but the L4 stays at its
  72 W power cap, so SM clocks drop from ~1120 MHz to ~950 MHz as B grows. Larger batches cost more per frame (ms_per_kframe 1269 → 1757).
- The 17 Dec rows used 16 sentences in input order; this run used 64 sentences. At B = 1 no padding occurs, so
  the 0.357 → 0.311 change at B = 1 comes from the sentence set and run-to-run variation, not from bucketing. The B ≥ 2 gains do include the padding removal.
- The intelligibility run below (B = 1, longer texts: median 158 chars, mean 15 s of audio) reached **RTF 0.203**
  (≈ 55 CU / 100 h audio). Because the 8 s reference is re-processed for every item, longer items cost less per second of audio.
- Table from `../f5/analyze.py` (the `START` line in run.log was renamed to `START twi bucketed` for windowing;
  runner_twi.py now writes that label).

## Intelligibility (griot-nano-1, greedy CTC, compare_asr.normalize)

220 WAXAL Akan **test** transcripts, 89-200 chars (whole rows, so the real recording matches the text), none
containing a sweep sentence; seed 1. Each was synthesized at B = 1 and transcribed with griot-nano-1. The same ASR was run on the WAXAL recording of each transcript.

| audio | WER % | CER % |
|---|---|---|
| F5 Twi synthesis | **41.0** | **11.2** |
| real WAXAL recordings (ceiling) | 35.1 | 11.4 |
| synth, 80-140 chars (n=64) | 42.3 | 11.8 |
| synth, ≥140 chars (n=156) | 40.6 | 11.0 |

- Character error rate equals the real-speech ceiling. WER is 6 points higher. In the samples, many errors are word-boundary
  splits (e.g. `gyinagyina` → `gyi nagyina`), which CER penalises less; this was not quantified. Median per-sentence WER: 40.9 synth vs 33.3 real. 0 synth sentences had WER ≥ 80 %; 3 real ones did.
- For context, griot-nano-1 scored 35.1 / 11.9 on a different 200-clip WAXAL aka test draw in the 17 Dec run.
- No short (< 80 char) sentences were drawn, because WAXAL aka test transcripts are image descriptions and are mostly long.

Files: `out_L4twi/intel/per_sentence.csv` (text, ASR hypotheses, per-sentence WER/CER, durations),
`summary.json`, `samples/*.wav` + `samples/samples.txt` (10 clips: 4 shortest, 2 median, 4 longest, with REF/ASR).

## Caveats
- **`ref.txt` on Drive has every ɛ/ɔ stripped**: it reads "fr Israel nyinaa asahene ne asraad m ntuanofo atemmufo
  amany ne …", although `vocab.txt` contains ɛ/ɔ/Ɛ/Ɔ. F5 therefore conditions on a transcript that does not match `ref.wav`.
  Fixing ref.txt may improve both quality and duration estimates. Not changed here.
- `sources.json` lists `waxal_twi` (793 clips, 3.0 h) among the training data, and its split is not recorded. If it included
  WAXAL aka test rows, some of the "held-out" sentences may have been seen in training.
- The sweep loaded a local copy of `model_backup_b.pt` (copied from Drive). The intelligibility run loaded the same file directly from Drive.

## Files
- `runner_twi.py`: sweep + intelligibility runner with nvidia-smi log; `intelligibility.py`: synthesis + ASR scoring.
- `out_L4twi/`: throughput JSONs, en_to_twi JSON + 1 clip, intel results, `smi.csv`, `run.log`, `setup.log`, `go.log`, `pip.log` (empty);
  `out_L4twi.tar.gz`: the VM tarball, which does not include the en_to_twi wav.
