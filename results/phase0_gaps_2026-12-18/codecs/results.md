# Codec tone check on Twi: NanoCodec vs Mimi (Colab L4, 2026-12-18)

`scripts/phase0_checks.py codecs --codec-n 160 --mimi-codebooks 8 --seed 0` on **160 real WAXAL Akan test clips (3,152 s)**:
encode → decode, all metrics at 16 kHz after alignment. F0 is pyin (60–500 Hz) on frames voiced in both signals. The same 160 clips
went through every codec (asserted in `analyze_codecs.py`). This run shared the L4 session with `../f5_twi_reffix` (1.93 CU for the whole session).

| codec | kbps | frames/s | codebooks | SI-SNR dB | log-mel L1 | PESQ-wb | STOI | **F0 corr** | **F0 RMSE cents** | F0 RMSE Hz | voicing err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NanoCodec 22 kHz 1.89 kbps | 1.89 | 21.5 | 8 | **4.04** | **0.539** | **2.62** | **0.883** | **0.947** (med 0.989) | **93.5** (med 56.8) | 9.8 | **0.128** |
| Mimi, 8 codebooks | 1.1 | 12.5 | 8 | 3.39 | 0.734 | 2.03 | 0.814 | 0.942 (med 0.984) | 107.5 (med 60.5) | 11.9 | 0.143 |
| NanoCodec 22 kHz 0.6 kbps | 0.6 | 12.5 | 4 | −7.43 | 0.725 | 1.87 | 0.781 | 0.884 (med 0.963) | 174.1 (med 107.5) | 17.1 | 0.181 |

Paired per clip (how often the first codec is better, of 160):

| pair | F0 corr | F0 RMSE cents | voicing err | SI-SNR | PESQ |
|---|---|---|---|---|---|
| Nano 1.89 vs Mimi-8 | 112 | 107 | 104 | 110 | 160 |
| Mimi-8 vs Nano 0.6 | 124 | 126 | 118 | 159 | 146 |
| Nano 1.89 vs Nano 0.6 | 135 | 134 | 140 | 160 | 160 |

## Verdict
- **NanoCodec 1.89 kbps keeps Twi tone contours best.** It has the highest F0 correlation, the lowest pitch error (94 cents, about one
  semitone) and the fewest voicing errors, and it wins on about two thirds of clips against Mimi. Its lead over Mimi on tone is small
  (F0 corr 0.947 vs 0.942, medians 0.989 vs 0.984), but it uses 72 % more bitrate and 1.7× the frame rate.
- **At the same 12.5 Hz frame rate, Mimi-8 (1.1 kbps) clearly beats NanoCodec 0.6 kbps on tone**: 108 vs 174 cents RMSE, 0.942 vs
  0.884 correlation, better on about 125/160 clips. NanoCodec 0.6 also has a phase/waveform mismatch (SI-SNR −7.4 dB), although its
  log-mel L1 equals Mimi's. Its tone loss is real, not only a waveform-metric artefact.
- For a 12.5 Hz token stream (full-duplex LM), Mimi-8 is the safer choice for tones. Use NanoCodec 1.89 kbps only if the 21.5 Hz
  token rate is affordable.
- Same direction as the 20-clip run on 17 Dec (`../../phase0_full_2026-12-17`). With 160 clips, Mimi's F0 corr is 0.942 (0.919 on 17 Dec) and
  NanoCodec 0.6 is lower (0.884 vs 0.934). The 17 Dec ordering between Mimi and Nano 0.6 on F0 corr was a small-sample effect.

## Caveats
- To save L4 time (pyin is single-threaded, about 8–12 s per clip), Nano 1.89 and Mimi ran as separate processes in parallel with
  Nano 0.6 (`codecs_*.log`). Quality metrics are unaffected. enc/dec RTF (Nano 0.6: 0.006 / 0.011; Nano 1.89: 0.008 / 0.013;
  Mimi: 0.0025 / 0.0021) were measured under that sharing, so treat them as upper bounds.
- F0 metrics cover only frames voiced in both signals. Clip-level tone *categories* (high/low per syllable) were not scored.
- Each codec folder keeps `result.json` (per-clip rows) and one orig/recon pair (`ak_gh_image_0094_…`). The other 159 pairs are not kept.

Files: `*/result.json`, `analyze_codecs.py` → `summary.txt`, `codecs*.log`.
