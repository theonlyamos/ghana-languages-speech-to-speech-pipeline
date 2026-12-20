# Stage 1 ASR run, 19-20 Dec 2026 (MMS `aka` adapter, Colab A100)

These files were copied from Drive `MyDrive/ghana_asr/aka_v1/` on 20 Dec 2026 (~04:38 UTC), using a CPU-only Colab
session. The A100 VM had died before anything was downloaded from it.

- **Training finished:** `train.log` ends `[00:16:20] stopped at update 1304: planned updates done` (4 epochs,
  326 updates/epoch, 3.4 s/update on A100-SXM4-40GB).
- **Final test eval did not reach Drive in the A100 run.** The last log sync was `2026-12-20 00:16:41 UTC`
  (`logsync_last.txt`). There was no `test_finetuned_best_adapter.json` or `train_summary.json`, so the VM died
  during or just before the fine-tuned test eval. The eval was rerun separately on an L4 (see below).
- **Baseline (unmodified mms-1b-all + aka adapter), WAXAL aka v1 test:** all 1,522 clips WER 56.89 / CER 19.12;
  phase-0 200-clip subset WER 56.97 / CER 19.36 (`test_baseline_mms1b_aka.json`).
- **Fine-tuned, dev only (150 validation clips, which share speakers with train, so read optimistic):** WER
  59.30 at the start, 36.38 / CER 11.52 at update 1200, and **36.06 / CER 11.47 at update 1304** (the best, in
  `best_adapter_adapter_meta.json`). See the test results below.
- **Probe projection:** 3.42 s/update, 1.47 GPU-h, 14.1 CU on A100 (`probe_projection.json`). The run log's own estimate
  was cu~15.34 at the last update. The account balance went from 933.02 to 918.40 CU, so the A100 session used
  **14.62 CU** in total (provisioned 22:42 UTC, last log sync 00:16:41 UTC).

On Drive (not copied here; weights): `best_adapter/adapter.aka_ft.safetensors` (8.8 MB, update 1304),
`ckpt/state_b.pt` (update 1304, epoch 4, final), `ckpt/state_a.pt` (update 1142).
`best_adapter_vocab.json` / `best_adapter_adapter_meta.json` are `best_adapter/vocab.json` / `adapter_meta.json`.

## Test-set eval of `best_adapter` (L4, 20 Dec 2026)

`train_asr_mms.py eval --adapter best_adapter --tag finetuned_best_adapter`, same commit (19d1398), same normalisation
and clip selection as the baseline. The update-1304 adapter was fetched from Drive through the Drive connector
(md5 `4416d07ae0da66019f60bdfadaacb021`, matched on the VM). No Drive mount was used.

| WAXAL aka v1 test | Baseline MMS (aka adapter) | Fine-tuned (`best_adapter`, update 1304) |
|---|---|---|
| All 1,522 clips (8.36 h) | WER 56.89 / CER 19.12 | **WER 37.41 / CER 11.84** |
| Phase-0 200-clip subset | WER 56.97 / CER 19.36 | **WER 38.08 / CER 12.32** |

- Per clip (word errors vs the reference): 1,363 clips got better, 99 got worse and 60 stayed the same.
  The pooled recount from the two CSVs gives the same 56.89 / 37.41.
- Many of the clips that got worse are Fante-spelled references (e.g. `enipa nain etwa`, `mbaa`). The fine-tuned
  model writes the Asante form (`nnipa nan atwa`, `mmaa`), so a correct recognition can count as errors.
- Runtime: L4 session 04:44:02-05:00:08 UTC (about 16 min). Transcription took 467 s, and the eval wall time
  including the model load was 498 s. **CU: 918.39 -> 917.73 = 0.66 CU.**
- Files: `test_finetuned_best_adapter.json` / `.csv` (per clip: ref, hyp, normalized). These were also uploaded to
  Drive `ghana_asr/aka_v1/logs/`. The VM logs are in `eval_l4_2026-12-20/`.
