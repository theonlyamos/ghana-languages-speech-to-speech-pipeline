# Twi F5 v2: final intelligibility eval (session 5, A100, browser notebook)

Model: `twi_v2/model_last.pt` after the full run, **update 62,965 / 62,965** (7 epochs x 8,995).
Same eval as the baseline: 220 WAXAL Twi sentences (64 mid 80-140 chars, 156 long >=140), seed 1,
NFE 32, batch 1, speed 1.0, fixed `ref.txt` (with ɛ/ɔ), ASR `Qlerqly/griot-nano-1` (greedy CTC),
`compare_asr.normalize`. GPU: NVIDIA A100-SXM4-40GB.

| run | WER | CER | WER 80-140 | CER 80-140 | WER >=140 | CER >=140 |
|---|---|---|---|---|---|---|
| **v2, update 62,965 (this run)** | **34.0** | **8.7** | 36.2 | 9.4 | 33.4 | 8.4 |
| baseline: old voice `model_backup_b.pt`, fixed ref, 1.0 | 41.8 | 11.4 | 43.1 | 12.0 | 41.4 | 11.2 |
| real recordings (ASR ceiling) | 35.1 | 11.4 | 36.6 | 12.8 | 34.6 | 11.0 |

Baseline row: `results/.../f5_twi_speed/comparison.md`, commit 3bca2c6 (branch `f5-twi-l4-bucketed-intel`).

- 220/220 sentences synthesised, 0 errors. Synth audio 2,833 s, RTF 0.098, mean trailing silence 0.52 s.
- WER -7.8 pts, CER -2.7 pts vs the baseline. No paired sign test yet: `per_sentence.csv` (257 KB)
  was not copied into the repo; it is on Drive (see below).
- Synth scores slightly better than the real recordings. Most likely the ASR finds clean synthetic
  audio easier, not that the voice beats real speech. Listen to the samples before reading more into it.

## Training finish (from `train_tail_end.log`, end of Drive `train_tail.log`)
`update=62965`, `Saved last checkpoint at update 62965`, backup to Drive `twi_v2/model_backup_a.pt`,
`TRAIN_EXIT 0` at 15:57:39 UTC (3.83 upd/s average over epoch 7). Eval START 15:59:53, ALLDONE 16:06:22 UTC (`eval.log`).

## Cost
- Eval synthesis: 304 s wall on the A100 = ~0.81 CU at 9.59 CU/h. `summary.json` says `est_cu_synth` 0.21
  because the script hardcodes the L4 rate (2.73 CU/h); that number is wrong for this run.
- Run total: see `../cu_log.txt` (session 5 entry).

## Files
- `summary.json`, `samples.txt`, `eval.log`: byte copies from Drive `ghana_f5/logs/twi_v2_session5/eval/`.
- `train_tail_end.log`: last ~800 bytes of Drive `train_tail.log` (id 1FgXYuxpNkX1CL1Qaj6NFoZmnz1fCpVR3), `\r` turned into newlines.
- Left on Drive: `eval/intel/per_sentence.csv` (id 1-KVW6L8mbv99uslIBFrDIo0ZCC9f3kYz), the 10 sample WAVs
  under `eval/intel/samples/`, full `train_tail.log`, `smi.csv`.
- Final model: Drive `ghana_f5/models/tts_f5/twi_v2/model_backup_a.pt` (written ~15:57 UTC 19 Dec).

## Significance against the baseline (added 19 Dec 2026)

Baseline: v1 checkpoint `model_backup_b.pt`, fixed ref.txt, speed 1.0 (`results/phase0_gaps_2026-12-18/f5_twi_reffix/out_reffix/intel/`).
Same 220 sentences, seed 1, NFE 32, griot-nano-1. `intel/per_sentence.csv` is the v2 file copied from Drive.

| metric | baseline | v2 | diff | 95% CI (paired bootstrap, 10k) | sentences better / same / worse | sign test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| WER | 41.8 | 34.0 | -7.7 | [-9.2, -6.3] | 160 / 23 / 37 | 2.0e-19 | 5.1e-19 |
| CER | 11.4 | 8.7 | -2.7 | [-3.2, -2.3] | 167 / 20 / 33 | 9.3e-23 | 6.1e-22 |

The gain is real and holds in both length buckets (`comparison.md`). Output length is unchanged (synth/real 0.688,
2833 s of audio): F5 sets duration from the reference text, so the gain is not from slower speech.
CER ignores tone marks, so tone accuracy still needs a listening check by a Twi speaker.

Reproduce: `python compare_v2.py "baseline=<base intel dir>" "v2=intel" > comparison.md` and
`python bootstrap_v2.py <base intel dir> intel > bootstrap.md` (needs jiwer, scipy).
