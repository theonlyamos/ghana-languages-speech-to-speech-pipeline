# Stage 2 MT run 1 (20 Dec 2026): NLLB-200 1.3B fine-tuned on English↔Twi

This is the full run of `scripts/train_mt_nllb.py` (mode `full`, 2 epochs, 17,370 updates, batch 32 × accum 1) using
the data described in `../README.md`. One model handles both directions (`eng_Latn`↔`aka_Latn`). The run finished
at 10:17 UTC on 20 Dec 2026 with `stop_reason: done`.

## Result: mean sentence chrF, fine-tuned vs untrained NLLB-200 1.3B

| direction | baseline (macro) | fine-tuned (macro) | change |
|---|---|---|---|
| en→tw | 43.59 | **48.93** | +5.34 |
| tw→en | 49.58 | **52.79** | +3.21 |

The fine-tuned model scores higher than the baseline on all 8 test sets.

### Per test set

| direction | test set | n | baseline | fine-tuned | change |
|---|---|---|---|---|---|
| en→tw | crowd674 | 674 | 43.49 | 46.53 | +3.04 |
| en→tw | akuapem150 | 150 | 54.96 | 65.78 | +10.82 |
| en→tw | flores_aka | 1012 | 36.30 | 39.91 | +3.61 |
| en→tw | flores_twi | 1012 | 39.60 | 43.49 | +3.89 |
| tw→en | crowd674 | 674 | 48.36 | 52.47 | +4.11 |
| tw→en | akuapem150 | 150 | 58.02 | 62.95 | +4.93 |
| tw→en | flores_aka | 1012 | 45.15 | 47.06 | +1.91 |
| tw→en | flores_twi | 1012 | 46.80 | 48.69 | +1.89 |

- The baseline column holds the earlier benchmark numbers for the untrained model. Re-scoring the untrained model
  with this script gives the same values to within 0.04 (`eval/summary.csv`, rows `pretrained`), so the comparison
  is like for like.
- Validation chrF (500-sentence MAFAND test sample, greedy) rose from en→tw 40.63 / tw→en 42.90 at update 1,000 to
  43.05 / 45.34 at update 17,370. The full curve is at the end of `eval/comparison.md` and in `train.log`.

## Cost

- **Real cost: 42.3 CU**, from `colab usage` (balance 917.73 before the first session, 875.40 after the run).
  The stage budget was 80 CU.
- **Logged by the trainer: 33.48 CU.** The trainer prices every A100 at 9.6 CU/h. The resumed session ran on an
  **A100-SXM4-80GB**, which Colab billed at 13.1 CU/h, so the trainer's count is low by about 27% for that session.
  Set `CU_RATE` to the real rate, or read `colab usage`, for future 80 GB runs.

## Sessions

1. 05:22 UTC: A100 granted on the third try (see `gpu_choice.log`). The session was reclaimed between 06:22:30 and
   06:31 UTC at update 5,075; the latest Drive backup was update 3,003.
2. Resume attempts on A100 and H100 from 06:35 to 07:24 UTC were all refused (HTTP 503).
3. 07:48 UTC: Amos started `resume_mt_run1_colab.ipynb` in the Colab web UI on an A100 80 GB. It resumed at update
   3,003, made Drive backups every 30 minutes (updates 6,157, 9,293, 12,439, 15,585 and 17,370), trained at
   1.725 updates/s (peak GPU memory 27.2 GB), then ran the final and baseline evals and exported the model.

## Where the model is

The model weights are **not** in git. They are on Google Drive (theonlyamos@gmail.com):

- `MyDrive/ghana_sts/mt/run1/final_bf16/`: the exported bf16 model (2.74 GB `model.safetensors`) with its config
  and tokenizer. Load it with `AutoModelForSeq2SeqLM.from_pretrained(...)`.
- `MyDrive/ghana_sts/mt/run1/ckpt/`: the last training checkpoint (update 17,370, with optimizer state, about
  5.5 GB). It is only needed to continue training.

## Files here

| file | what |
|---|---|
| `eval/comparison.md` | the fine-tuned vs baseline tables, the baseline re-score check and the validation curve |
| `eval/summary.csv` | mean chrF, n and eval time for each model, direction and test set |
| `eval/{finetuned,pretrained}__{en2tw,tw2en}__aka_Latn__<set>.csv` | every test sentence: source, reference, model output and sentence chrF (16 files) |
| `train.log` | the trainer log of the resumed session (07:48–10:17 UTC) |
| `status.json` | the trainer's final status (update 17,370, finished, its own CU count) |
| `probe_projection.json` | the 100-update probe on an A100 40 GB (`MyDrive/ghana_sts/mt/probe/`) and the run projection made from it (4.39 h, 46.4 CU) |
| `gpu_choice.log` | the GPU requests and session history |
| `resume_mt_run1_colab.ipynb` | the notebook used for the resumed session |
| `vm_scripts/` | the setup, run, keepalive and log-sync scripts for the CLI-driven first session |

All files except this README, `gpu_choice.log`, the notebook and `vm_scripts/` were copied from
`MyDrive/ghana_sts/mt/run1/` (and `mt/probe/` for the probe file) through the Drive connector. Their sizes match Drive.
