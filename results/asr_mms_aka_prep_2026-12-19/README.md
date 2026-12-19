# Stage 1 prep: Twi ASR fine-tune of the MMS `aka` adapter (19 Dec 2026)

This is the ASR stage of the English<->Twi interpreter demo (MMS ASR -> NLLB -> TTS). The script fine-tunes the Twi
(`aka`) adapter of `facebook/mms-1b-all` on WAXAL ASR/aka. It was prepared on CPU only: **no Colab session was
started and no CU were spent.**

| File | What it is |
|---|---|
| `scripts/train_asr_mms.py` | The script: `eval` (baseline or fine-tuned), `train` (`--probe`, `--resume`, `--cu-cap`), `make-tiny-model` (CPU smoke tests) |
| `tests/test_train_asr_mms.py` | Unit tests: vocab, text cleaning, CTC decoding, test-set blocklist, batching, phase-0 subset, CU projection, Drive slots, log sync |
| `train_asr_mms_aka.ipynb` | Browser notebook for the Colab web UI: Run all = setup, baseline, probe, CU gate, full run, results |
| `vm_scripts/` | Colab CLI route: `provision_a100_first.sh` (local), `setup_vm.sh`, `run_vm.sh baseline\|probe\|full`, `keepalive_cell.py` |
| `smoke_test_cpu.log` | CPU smoke test output (see below) |

## What the script does

- **Model.** Loads `mms-1b-all` with its own `aka` adapter. The 1B base stays frozen. Only the attention adapters and the
  CTC head train: 2,203,689 parameters with the extended vocab.
- **Vocab.** The stock `aka` vocab has 35 symbols and no `c j q v x z`. With it, 2,744 of the 10,107 WAXAL train
  transcripts (27%) could not be used, because English loanwords and code-switching ("bucket", "four", ...) need those
  letters. The script appends these six letters as ids 35-40, so the stock ids and their head rows carry over unchanged.
  The new rows start from the MMS English adapter's head rows. `--stock-vocab` turns this off.
- **Targets.** Training targets are cleaned the same way as `compare_asr.normalize` (the phase-0 scorer): NFC,
  look-alike letters mapped (`ↄ`->`ɔ`, `ℇ`->`ɛ`), lowercase, tone marks and punctuation removed. Rows that contain
  digits are dropped.
- **Audio.** WAXAL aka is 44.1 kHz stereo MP3. Every clip is decoded once, in parallel, to a 16 kHz int16 cache on the VM
  (about 8 GB, 3-6 min). Training then reads that cache through a memory map.
- **Training.** Length-bucketed batches (padded audio seconds per micro-batch: A100 320 s, A100-80GB 640 s, L4 160 s;
  gradient accumulation brings each update to about 640 s, about 32 clips). bf16 autocast, gradient checkpointing,
  AdamW lr 1e-3, 100 warmup updates then linear decay, 4 epochs (about 1,280 updates). A preflight runs the
  largest batch first and halves the batch (doubling accumulation) if it runs out of memory.
- **Model selection.** The adapter is scored on 150 fixed clips of WAXAL *validation* at the start, every 300 updates
  and at the end. The best one is kept. The test split is never used for selection.
- **(1) Baseline.** `eval` with no `--adapter` scores the unmodified model on the WAXAL aka test split: all 1,522 clips
  (0.5-30 s), plus the same 200-clip subset phase 0 scored (seed-0 order, as in `compare_asr.py`), so the numbers line
  up with `results/phase0_full_2026-12-17/asr` (MMS WER 56.97 / CER 19.35 on those 200 clips). The fine-tuned adapter
  gets the same two scores at the end of `train`. Per-clip CSVs are written alongside.
- **(2) Probe.** `train --probe` stops after 100 updates (same LR schedule as the full run). It writes
  `probe_projection.json` with the measured s/update, GPU hours and CU for the full run. `train --resume` then
  continues from update 100, so the probe is not wasted.
- **(3) Drive backup every 30 min.** The training state (adapter, optimizer, scheduler, position in the epoch, best dev
  WER) is about 30 MB. It is saved locally, and every `--backup-every 30` minutes copied to Drive
  `ckpt/state_a.pt` / `state_b.pt`. The script copies to `.tmp` and then renames, alternates slots, and always writes
  the older slot. It also saves at the end of the probe and the run. The best adapter is copied to Drive
  `best_adapter/` whenever it improves. `--resume` picks the newest readable state among local, slot A and slot B.
- **(4) A100 first, L4 fallback.** In the notebook you choose the A100 runtime and fall back to L4 only if Colab
  refuses it. `vm_scripts/provision_a100_first.sh` asks for an A100 twice, 60 s apart, stops any stray CPU assignment,
  then asks for an L4, and logs the choice and reason to `gpu_choice.log`. The script reads the GPU and sets batch
  size and CU rate (A100 9.6, L4 2.73 CU/h) to match.
- **(5) Run log synced off the VM.** `train.log` (human-readable), `events.jsonl` (machine-readable),
  `smi.csv` (nvidia-smi every 60 s), `stdout.log`, configs and results are copied to Drive `logs/` every 5 min and at
  exit, so a dead VM still leaves its log.
- **CU cap.** `--cu-cap N --cu-spent-before X` stops training once the spent CU plus a reserve for the final eval
  reaches N. The run then saves, scores the best adapter on test and exits normally. The notebook passes VM uptime x
  rate as `X`, and refuses to start the full run if the probe projects past the cap.

## Data mix and licences

| Source | Used | Split used | Size | Licence | Status |
|---|---|---|---|---|---|
| WAXAL ASR `aka` (`google/WaxalNLP`, `data/ASR/aka/*`) | **Yes** (default) | v1 `train` (6 shards) | 10,107 clips, 55.03 h, 101 speakers; 10,054 kept after filters | CC BY 4.0 (University of Ghana part of WAXAL; HF card) | Open, not gated |
| WAXAL ASR `aka` v1 `validation` | Model selection only | 150 fixed clips | 1,123 clips, 6.15 h | CC BY 4.0 | Open |
| WAXAL ASR `aka` v1 `test` | **Held out**: baseline and final eval only | all | 1,522 clips, 8.36 h, 33 speakers | CC BY 4.0 | Open |
| FISD Asante Twi (Ashesi Financial Inclusion Speech Dataset) via HF mirror `Lagyamfi/fisd-asanti-twi-100p` | Optional: `--sources waxal,fisd_asante` | mirror `train` only | 28,064 clips (the original FISD release lists about 30 h of Asante Twi from about 200 speakers) | CC BY 4.0 (original: `github.com/Ashesi-Org/Financial-Inclusion-Speech-Dataset`, GitHub licence API = CC-BY-4.0) | **Gated, manual approval** on HF. The original S3 links in `dataset_download_urls.md` now return 404 |
| UGSpeechData (Akan) | **No** | - | - | CC BY 4.0 | WAXAL aka *is* the University of Ghana UGSpeechData collection (WAXAL card, "Dataset Curation"). Adding the raw release would duplicate WAXAL and could put WAXAL **test** utterances into training, because the release has no WAXAL split map. Its clip ids (`..._image_0003_u193_...`) do match WAXAL ids, so an id-level dedupe could add any extra transcribed Akan later |
| Common Voice Twi (`tw`) | **No** | - | not checked | CC0 | The `tw` locale exists on commonvoice.mozilla.org, but the Common Voice datasets on HF are empty (`common_voice_17_0` has no `audio/tw`) and downloads moved to Mozilla Data Collective (account and terms). Its hours were not verified, and it is likely very small |

Sizes come from `data/ASR_v2/metadata/split_comparison.csv` on the WAXAL repo (v1 rows) and the FISD mirror's card.
Commercial note: everything used is CC BY 4.0, so commercial use is allowed with attribution (unlike the CC BY-NC sets in
`DATASETS.md`).

## Test-set hygiene

- The 220-sentence TTS eval texts are drawn from the WAXAL aka **v1 test** transcripts (`phase0_checks.twi_sentences`).
  So that split is never trained on and never used for model selection.
- **Use the v1 file splits, not v3.** WAXAL v3 (`data/v3/metadata/manifest/asr/aka.parquet`) re-splits aka: 1,260 of
  the 1,522 v1 test rows are `train` in v3. Training on a v3 train split would leak the TTS eval sentences. The script
  only reads `aka-train-*`, `aka-validation-*` and `aka-test-*`.
- v1 aka test is speaker-disjoint from train (WAXAL card: 0% leakage, 0 exact-transcript overlap). The script also
  drops any training row whose speaker appears in test.
- **Sentence-level blocklist.** A training row is dropped if its normalized text equals a test transcript, or if any
  sentence in it (25 or more characters) equals a test sentence (4,203 test sentences). On the real transcripts this
  removes **30 WAXAL train rows** (and 5 validation rows from the dev pool would match, though validation is not trained
  on). The same filter applies to every extra source.
- Validation shares speakers with train (WAXAL card), so dev WER will read optimistic. It is only used to pick the
  checkpoint. The reported number is the test WER.

## Launch

The script lives on this branch. **Push `interp-asr-prep`** (or merge it into main) before launch, because the
notebook and `setup_vm.sh` `git clone` it.

### Route A: browser notebook (the route that worked for the F5 v2 run)
1. Open `results/asr_mms_aka_prep_2026-12-19/train_asr_mms_aka.ipynb` in Colab and set the runtime to **A100**
   (L4 only if the A100 is refused).
2. Optionally set `SOURCES = "waxal,fisd_asante"` (this needs an `HF_TOKEN` Colab secret from an account approved
   on the FISD mirror) and `CU_CAP`.
3. **Runtime > Run all.** Approve the Drive pop-up. Keep the tab open. Outputs go to Drive `ghana_asr/aka_v1/`.
   If the session dies, Run all again: it skips the baseline and probe and resumes from the newest backup.

### Route B: Colab CLI (an agent drives it)
```bash
# local, from the repo root; check `colab sessions` and the Board first (one shared Colab login)
bash results/asr_mms_aka_prep_2026-12-19/vm_scripts/provision_a100_first.sh asr
colab upload -s asr results/asr_mms_aka_prep_2026-12-19/vm_scripts /content/vm
colab ssh -s asr -- 'setsid nohup bash /content/vm/setup_vm.sh interp-asr-prep > /dev/null 2>&1 &' </dev/null
colab drivemount -s asr            # needs Amos's approval; see memory note on headless drivemount
colab exec -s asr -f results/asr_mms_aka_prep_2026-12-19/vm_scripts/keepalive_cell.py --timeout 20
colab ssh -s asr -- 'cd /content/vm && bash run_vm.sh baseline' </dev/null
colab ssh -s asr -- 'cd /content/vm && bash run_vm.sh probe 40' </dev/null
colab ssh -s asr -- 'cat /content/asr_aka/probe_projection.json' </dev/null      # gate: projected CU under the cap?
colab ssh -s asr -- 'cd /content/vm && setsid nohup bash run_vm.sh full 40 > /dev/null 2>&1 &' </dev/null
colab ssh -s asr -- 'tail -5 /content/asr_aka/train.log' </dev/null            # check every 30 min
# when stdout.log shows "RUN_EXIT full 0": copy results into the repo BEFORE stopping the VM
colab download -s asr /content/asr_aka/best_adapter results/asr_mms_aka_prep_2026-12-19/run/best_adapter
for f in train.log events.jsonl smi.csv stdout.log run_config.json probe_projection.json train_summary.json \
         test_baseline_mms1b_aka.json test_baseline_mms1b_aka.csv test_finetuned_best_adapter.json test_finetuned_best_adapter.csv; do
  colab download -s asr /content/asr_aka/$f results/asr_mms_aka_prep_2026-12-19/run/$f; done
colab stop -s asr
```

### Direct commands (on any GPU box)
```bash
python scripts/train_asr_mms.py eval  --out /content/asr_aka --sync-dir $DRIVE/ghana_asr/aka_v1            # baseline
python scripts/train_asr_mms.py train --out /content/asr_aka --sync-dir $DRIVE/ghana_asr/aka_v1 --probe    # 100 updates
python scripts/train_asr_mms.py train --out /content/asr_aka --sync-dir $DRIVE/ghana_asr/aka_v1 --resume --cu-cap 40 --cu-spent-before 6
python scripts/train_asr_mms.py eval  --out /content/asr_aka --adapter /content/asr_aka/best_adapter       # re-score
```
Use the result in the pipeline: load `mms-1b-all` with `target_lang="aka"`, resize `lm_head` to 41 rows and load
`best_adapter/adapter.aka_ft.safetensors` (`train_asr_mms.load_model(MODEL_ID, vocab, adapter_dir, device)` does this).
Decode greedily with `best_adapter/vocab.json` (`train_asr_mms.ctc_decode`).

## GPU-hour and CU estimate

These figures are **estimated, not measured**: no GPU was used for this prep. The probe replaces them with a
measurement after 100 updates (`probe_projection.json`).

Assumptions:
- Training data: 54.7 h of audio after filters. Each update covers about 640 s of padded audio, so there are about
  320 updates per epoch and about 1,280 updates in 4 epochs.
- Compute: about 0.32 TFLOP per second of audio. That is the forward pass (about 107 GFLOP, from 48 layers x
  d1280/ffn5120 at 50 frames/s) times 3: forward, backward to the activations (the base is frozen, so there are no
  weight gradients) and the gradient-checkpointing recompute. Add 5% for padding. That gives about 6.6e16 FLOP per
  epoch.
- Speed: 15-30% of bf16 peak (A100 312 TFLOP/s, L4 121 TFLOP/s). That gives A100 12-24 min per epoch and L4
  30-60 min per epoch.
- Test eval: phase 0 measured MMS at RTF 0.015 on L4 (unbatched), so 8.36 h of test audio takes about 7.5 min. Each
  test eval is budgeted at 0.12-0.15 h.
- Setup (VM, clone, pip, 3.9 GB model and 4.4 GB data download, decode cache, Drive approval) is about 0.3 h. Model
  loads over the three runs add about 0.15 h. Dev evals add about 0.07 h.
- One VM death (every long CLI L4 session on 18-19 Dec died at least once) costs about 0.85 h: setup again plus up to
  30 min lost since the last backup.

| GPU-hours | A100 (9.6 CU/h, one measurement) | L4 (2.73 CU/h) |
|---|---|---|
| Training, 4 epochs | 0.8-1.6 h | 2.0-4.0 h |
| Setup + baseline + loads + dev + final test eval | 0.75 h | 0.85 h |
| **Total, no VM death** | **1.6-2.4 h = 15-23 CU** | **2.9-4.9 h = 8-13 CU** |
| **Total with one VM death** | **2.4-3.2 h = 23-31 CU** | **3.7-5.7 h = 10-16 CU** |
| Extra if FISD Asante is added (about +30 h of audio, about +55% training) | +0.45-0.9 h = +4-9 CU | +1.1-2.2 h = +3-6 CU |

**Proposed CU cap: 40 CU for this ASR job** (baseline, probe, full run and one VM death on A100), enforced by
`--cu-cap 40`. It covers the A100 worst case of 31 CU, or 40 CU with FISD, and leaves 20-50 of the plan's 60-90 CU for
a second ASR round (more epochs, unfreezing the top layers, or FISD) or other stages. Gate after the probe: if the
projected session total exceeds 40, cut to 3 epochs (`--epochs 3`; the LR schedule depends on it, so use a new `--out`
and `--sync-dir`) or ask Amos.
On CU per job the L4 is about half the A100's cost (its rate is 3.5x lower, for an estimated 2.5x lower speed). A100
first is kept, as Amos asked.

## CPU smoke test (what was run here)

The agent computer has 2 vCPU and 3 GB RAM, so the real 1B model (about 3.9 GB of weights) cannot be loaded here. The
smoke test (`smoke_test_cpu.log`) instead runs the **full code path** on a tiny random `Wav2Vec2ForCTC` with the same
layout (layer-norm conv stack, stable layer norm, attention adapters), built by `make-tiny-model` with fake
`adapter.aka` / `adapter.eng` files. It uses **real WAXAL aka clips**: 24 train clips (shard 5), 8 validation and 10 test.
It covered:
`eval` baseline -> `train --probe` (6 updates, dev eval, Drive backup, projection) -> `train --resume` (update 6 ->
34, 2 epochs, periodic dev evals, a 30-min-style backup at update 27, final save, final test eval of `best_adapter`)
-> `--cu-cap` stop (stopped at update 14) -> gated FISD error message. The loss fell from about 17 to about 5. WER on
the tiny random model stays at 100, which is expected.

Separate checks against the **real** `mms-1b-all` files (meta device, no weights loaded):
- The adapter key names and shapes match `adapter.aka.safetensors`.
- The aka head has 35 rows, matching the 35-symbol vocab.
- `c j q v x z` exist in the English vocab (ids 16, 29, 34, 25, 28, 33).
- With gradient checkpointing (`use_reentrant=False`) all 14 adapter tensors get gradients and the frozen base gets none.

Not tested here:
- Real-model speed and memory (batch sizes are estimates; the preflight backs off on OOM).
- The Colab image's library versions (tested with torch 2.16 / transformers 5.27.1).
- The FISD loader on real data (gated).
- The notebook and VM scripts on Colab (`bash -n` and Python parse checks only).

## Blocks launch

1. **Push the branch.** The notebook and `setup_vm.sh` clone `interp-asr-prep` from GitHub. This prep did not push, as
   the brief said.
2. **Drive mount approval** by Amos at launch (browser pop-up, or `colab drivemount` consent).
3. **Optional: FISD access.** Amos must request access to `Lagyamfi/fisd-asanti-twi-100p` on Hugging Face (manual
   approval by the mirror owner, time unknown) and add an `HF_TOKEN` Colab secret. The run does not need it:
   WAXAL-only is the default.
