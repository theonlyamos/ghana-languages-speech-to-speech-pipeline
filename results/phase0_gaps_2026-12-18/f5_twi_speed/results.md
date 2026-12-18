# Twi F5: fixed ref.txt at slower speeds, intelligibility rerun (Colab L4, 2026-12-18)

**Result:** slowing F5 down does not improve intelligibility. Speed 0.85 restores the old output length (synth/real
0.81) with no change in WER (42.2 vs 41.8 at speed 1.0, p = 0.42). Speed 0.70 matches real-speech length (0.98) but is
clearly **worse** (WER 45.2, p = 0.0005 against speed 1.0). The 15 % shortening caused by the fixed ref.txt was not what kept
WER at ~41; the gap to real recordings (35.1) is in the model. **Recommended default: speed 1.0** (see §4).

## 1. Session, GPU and cost

- **GPU: L4, not A100.** Under the new A100-first rule I requested an A100 twice (09:39 and 09:42 UTC). Both requests got HTTP 503 (no
  capacity). An earlier L4 request at 09:35 also got 503. The L4 request at 09:46 succeeded. So all
  numbers here are L4 numbers, comparable with the earlier L4 runs, and no A100 CU/h rate was measured.
  - The first failed A100 request left a stray CPU assignment (`m-hm-…`, 0.26 CU/h). I stopped it within about a minute, before the retry.
- One session `speed`, 09:47:10 to 10:32:09 UTC (45 min). Drive: the first `drivemount` printed "Credentials propagated", then
  `ValueError: mount failed`, and `/content/drive` really was absent (checked). I restarted the kernel and ran `drivemount` again. It mounted
  using the credentials Amos had already approved (Board post c6a781af), with no second consent link.
- **CU: 984.77 before, 982.88 after the stop = 1.89 CU** (cap 6 CU). At 2.73 CU/h, 45 min should cost about 2.05 CU. The balance
  may not have caught up yet, so treat 1.89 as a lower bound.
- Synthesis-only compute from the runs: 0.49 CU (0.85) and 0.58 CU (0.70), at 2.73 CU/h.

## 2. Setup (same as the earlier runs except speed)

The same 220 WAXAL ASR `aka` test sentences (texts asserted identical across all four runs), seed 1, NFE 32, B = 1, `model_backup_b.pt`,
the fixed `ref.txt` (101 bytes, ɛ/ɔ restored; checked on Drive before the run), griot-nano-1 greedy CTC, `compare_asr.normalize`.
`intelligibility.py` is `../f5_twi_reffix/intelligibility.py` with one change: a `SPEED` argument passed to
`F5Batch.synth(speed=...)`, which goes into `f5_duration_frames(speed=...)` (output frames = ref + ref/ref_bytes × gen_bytes / speed). The
10 listening samples are pinned to the same clip indices as before. The script ran on the VM via `vm_scripts/setup.sh` and
`vm_scripts/queue_speeds.sh`. `compare_speeds.py` produces `comparison.md`. Running it on the two earlier runs alone reproduces
`../f5_twi_reffix/comparison.md` exactly.

## 3. Results (from `comparison.md`)

| run | WER | CER | WER 80–140 ch (n 64) | CER 80–140 | WER ≥140 ch (n 156) | CER ≥140 | mean synth/real duration | trailing silence s | RTF (B=1, L4) |
|---|---|---|---|---|---|---|---|---|---|
| old ref (stripped), speed 1.0 | 41.0 | 11.2 | 42.3 | 11.8 | 40.6 | 11.0 | 0.806 | 0.57 | 0.203 |
| new ref, speed 1.0 | 41.8 | 11.4 | 43.1 | 12.0 | 41.4 | 11.2 | 0.688 | 0.45 | 0.205 |
| new ref, speed 0.85 | 42.2 | 11.6 | 45.0 | 12.7 | 41.3 | 11.2 | 0.810 | 0.61 | 0.195 |
| new ref, speed 0.70 | **45.2** | **12.5** | 46.4 | 13.0 | 44.8 | 12.3 | 0.984 | **1.02** | 0.190 |
| real recordings (ceiling) | 35.1 | 11.4 | 36.5 | 12.8 | 34.6 | 11.0 | 1.000 | | |

No sentence is under 80 characters, so the table has no short bucket. All 220 synthesized in every run (0 errors). Total synthesized audio:
3,317 / 2,833 / 3,334 / 4,049 s.

Paired per-sentence sign tests on WER and CER. "Better" means lower error. Ties are dropped. The test is an exact two-sided binomial.

| run | vs | metric | better | same | worse | mean diff (pts) | median | p |
|---|---|---|---|---|---|---|---|---|
| 0.85 | new ref 1.0 | WER | 88 | 32 | 100 | +0.61 | 0.00 | 0.42 |
| 0.85 | new ref 1.0 | CER | 97 | 23 | 100 | +0.29 | 0.00 | 0.89 |
| 0.70 | new ref 1.0 | WER | 74 | 22 | 124 | +3.30 | +3.33 | **0.0005** |
| 0.70 | new ref 1.0 | CER | 89 | 16 | 115 | +1.06 | +0.56 | 0.080 |
| new ref 1.0 | old | WER | 88 | 27 | 105 | +0.74 | 0.00 | 0.25 |
| new ref 1.0 | old | CER | 91 | 20 | 109 | +0.18 | 0.00 | 0.23 |
| 0.85 | old | WER | 83 | 35 | 102 | +1.35 | 0.00 | 0.19 |
| 0.85 | old | CER | 79 | 35 | 106 | +0.48 | 0.00 | 0.056 |
| 0.70 | old | WER | 69 | 26 | 125 | +4.04 | +3.57 | **0.00007** |
| 0.70 | old | CER | 81 | 16 | 123 | +1.25 | +0.73 | **0.004** |

Notes:
- **0.85 against old** is the cleanest test of the tone letters alone: same output length (0.810 vs 0.806), only the ref text differs.
  WER is 1.35 points worse, not significant (p = 0.19). CER is 0.48 worse (p = 0.056). The fixed transcript gives no measurable gain at equal length.
- **0.70:** the duration ratio is near 1.0, but part of the extra length is silence. Mean trailing silence doubles to 1.02 s, and
  per-sentence WER worsens in 124 of 198 non-tied sentences. Stretching F5's duration beyond what the model learned costs intelligibility.
- RTF falls slightly with slower speed (0.205 → 0.195 → 0.190), because the fixed per-call overhead is spread over more audio. Compute per
  sentence still rises (651 s and 770 s of synth time for 0.85 and 0.70, against about 580 s at 1.0).

Listening samples (same file names as `../f5_twi_reffix/out_reffix/intel/samples/`). Each cell shows WER / CER / length:

| clip | old 1.0 | new 1.0 | new 0.85 | new 0.70 | real length |
|---|---|---|---|---|---|
| 153_89ch | 69 / 12 / 8.8 s | 81 / 14 / 7.5 s | 62 / 13 / 8.8 s | 81 / 18 / 10.8 s | 15.5 s |
| 211_92ch | 25 / 9 / 8.9 s | 35 / 11 / 7.6 s | 40 / 11 / 8.9 s | 25 / 9 / 10.9 s | 16.6 s |
| 041_158ch | 22 / 7 / 15.9 s | 28 / 8 / 13.6 s | 22 / 6 / 16.0 s | 22 / 8 / 19.4 s | 18.3 s |
| 182_157ch | 53 / 15 / 15.5 s | 53 / 13 / 13.3 s | 53 / 11 / 15.6 s | 50 / 12 / 19.0 s | 20.0 s |
| 096_200ch | 46 / 12 / 19.9 s | 41 / 13 / 17.0 s | 37 / 10 / 20.0 s | 39 / 13 / 24.3 s | 27.6 s |

## 4. Recommended default speed: 1.0

- By ASR, 1.0 and 0.85 are indistinguishable (p = 0.42), and 0.70 is significantly worse. Speed 1.0 produces about 15 % less audio, so it costs
  about 15 % less synthesis compute. It also gives the interpreter shorter playback and lower delay.
- Caveat: at 1.0 the voice speaks at 0.69 × the WAXAL speakers' duration, i.e. fast. ASR cannot judge whether listeners find that
  rushed. If a listening check of the samples above finds 1.0 too fast, use **0.85**: same WER, the pacing of the first run. Do not use 0.70.
- The remaining 7-point WER gap to real speech is a model problem. The planned retrain with the eBible-restored BibleTTS text is still the next lever,
  not speed.

## Files
- `intelligibility.py` (speed-aware copy), `compare_speeds.py` → `comparison.md`
- `out_speed/s0.85/intel/` and `out_speed/s0.70/intel/`: `summary.json`, `per_sentence.csv`, `samples/` (10 wavs + `samples.txt`)
- `out_speed/intel_s0.85.log`, `out_speed/intel_s0.70.log`, `out_speed/queue.log`, `out_speed/setup.log`
- `vm_scripts/setup.sh`, `vm_scripts/queue_speeds.sh` (run on the VM)
- Not kept: the other 210 wavs per speed (left on the VM, which is gone). This was as briefed, to save disk.
- The checksums of `summary.json` and `per_sentence.csv` matched between the VM and the local copies before the session was stopped.
