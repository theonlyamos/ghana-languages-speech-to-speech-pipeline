# Stage 1 ASR run, 19-20 Dec 2026 (MMS `aka` adapter, Colab A100)

These files were copied from Drive `MyDrive/ghana_asr/aka_v1/` on 20 Dec 2026 (~04:38 UTC), using a CPU-only Colab
session. The A100 VM had died before anything was downloaded from it.

- **Training finished:** `train.log` ends `[00:16:20] stopped at update 1304: planned updates done` (4 epochs,
  326 updates/epoch, 3.4 s/update on A100-SXM4-40GB).
- **Final test eval did not reach Drive.** The last log sync was `2026-12-20 00:16:41 UTC` (`logsync_last.txt`).
  There is no `test_finetuned_best_adapter.json` or `train_summary.json`, so the VM died during or just before the
  fine-tuned test eval.
- **Baseline (unmodified mms-1b-all + aka adapter), WAXAL aka v1 test:** all 1,522 clips WER 56.89 / CER 19.12;
  phase-0 200-clip subset WER 56.97 / CER 19.36 (`test_baseline_mms1b_aka.json`).
- **Fine-tuned, dev only (150 validation clips, which share speakers with train, so read optimistic):** WER
  59.30 at the start, 36.38 / CER 11.52 at update 1200, and **36.06 / CER 11.47 at update 1304** (the best, in
  `best_adapter_adapter_meta.json`). There is no test-set number yet.
- **Probe projection:** 3.42 s/update, 1.47 GPU-h, 14.1 CU on A100 (`probe_projection.json`). The run log's own estimate
  was cu~15.34 at the last update. The account balance went from 933.02 to 918.40 CU, so the A100 session used
  **14.62 CU** in total (provisioned 22:42 UTC, last log sync 00:16:41 UTC).

On Drive (not copied here; weights): `best_adapter/adapter.aka_ft.safetensors` (8.8 MB, update 1304),
`ckpt/state_b.pt` (update 1304, epoch 4, final), `ckpt/state_a.pt` (update 1142).
`best_adapter_vocab.json` / `best_adapter_adapter_meta.json` are `best_adapter/vocab.json` / `adapter_meta.json`.

To do: score `best_adapter` on the WAXAL aka v1 test split
(`train_asr_mms.py eval --adapter .../best_adapter`).
