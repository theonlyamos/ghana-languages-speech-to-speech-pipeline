# F5-TTS batching slowdown (2026-12-18)

## Root cause
- F5 is a non-autoregressive DiT run at fp16 (f5_tts 1.2.0 load_checkpoint). With CFG, one item is already
  2 x (ref + gen) ~ 1-2k tokens x 22 layers x 32 NFE, so an L4 is compute-bound at batch 1: batching cannot add throughput.
- CFM.sample (f5_tts/model/cfm.py:135-145) pads every item to the batch's longest duration, and F5TTS_v1_Base has
  attn_mask_enabled=False, so padded frames cost as much as real ones. The old sweep batched in input order
  (scripts/phase0_checks.py, cmd_f5 `batches = [items[i:i + B] ...]`), so B=16 computed 16 x (ref + longest 9.5 s item).
- Old Twi L4 rows: per-item cost at B=16 was ~1.4x even after accounting for padding (e.g. 47.6 s measured vs ~34.6 s
  predicted from B=1 timings), consistent with the L4's 72 W power cap lowering clocks at full load (smi log not retrieved).
- The reference is re-processed per item (~8.6 s of ref estimated for the Twi voice vs 2-9 s of generated audio).

## Fix (scripts/phase0_checks.py)
- Length-bucketed batches (f5_bucket_batches), default on; --f5-no-bucket keeps the old order (old file names);
  bucketed units get __bucketed suffix.
- Per-batch frames_padded/frames_useful, summary pad_waste_frac and ms_per_kframe, model_dtype, ref_frames; --f5-sweep-n.

## L4 measurement (pretrained F5TTS_v1_Base, bundled 5.3 s English ref, 64 Twi WAXAL sentences, nfe 32)
Drive consent was not answered within 15 min, so the Twi checkpoint could not be loaded.

| batch | old order RTF | audio-h/GPU-h | peak VRAM MB | bucketed RTF |
|---|---|---|---|---|
| 1 | 0.233 | 4.3 | 822 | 0.236 |
| 2 | 0.270 | 3.7 | 930 | not finished |
| 4 | 0.362 | 2.8 | 1147 | not finished |
| 8 | 0.448 | 2.2 | 1579 | not finished |
| 16 | 0.531 | 1.9 | 2442 | not finished |

The session was stopped at the time limit before the bucketed sweep finished; JSON units were on the VM and are lost.
Raw log lines: L4_pretrained_run_summary.log. CU: 991.09 before, 990.21 after (~0.9 CU). A100 not run.
