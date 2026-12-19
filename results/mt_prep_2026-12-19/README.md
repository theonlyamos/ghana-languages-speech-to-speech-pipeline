# Stage 2 prep (MT): fine-tuning NLLB-200 1.3B on English↔Twi

Prepared on 19 Dec 2026 on CPU only, with no Colab session and no CU spent. This is the MT step of the interpreter demo
(MMS ASR → NLLB → TTS). Files:

| file | what |
|---|---|
| `scripts/mt_data.py` | downloads the corpora, cleans and deduplicates them, removes any overlap with the eval sets, writes `train.tsv`/`val.tsv`/`manifest.json`, then runs an independent overlap check |
| `scripts/train_mt_nllb.py` | Colab fine-tune of `facebook/nllb-200-1.3B`, both directions in one model (`eng_Latn`↔`aka_Latn`): probe / full / eval / smoke modes |
| `tests/test_mt_data.py` | unit tests (normalisation, cleaning, overlap index, batching, label layout against the real NLLB tokenizer) |
| `manifest.json` | per-source counts, licence, variety, ɛ/ɔ share, cleaning drops, and the sha256 of train/val |
| `overlap_check.json` | output of `mt_data.py verify` (zero overlap) |
| `removed_eval_overlap.tsv` | the 575 training pairs removed for overlapping a test sentence, each with the test sentence it hit |
| `cpu_checks/` | CPU smoke run (tiny random model) and resume test logs |

## 1. Data

### Sources used (final counts are after cleaning, dedup and overlap removal; seed 1)

| source | licence | Twi variety | raw | final | eval overlap removed | dups removed | Twi lines with ɛ/ɔ | where |
|---|---|---|---|---|---|---|---|---|
| azunre_verified | CC BY 4.0 | Akuapem | 25,420 | 24,963 | 200 | 252 | 84.3% | Zenodo 4432117 `verified_data.csv` |
| ghananlp_en_tw | CC BY 4.0 (card text, no licence tag) | Asante (card) | 6,090 | 6,092 | 1 | 5 | 98.7% | HF `Ghana-NLP/ENGLISH_TWI_PARALLEL_TEXT` |
| ghananlp_tw_en | CC BY 4.0 (card text, no licence tag) | Asante (card) | 4,322 | 4,291 | 0 | 20 | 98.3% | HF `Ghana-NLP/TWI_ENGLISH_PARALLEL_TEXT` |
| mafand (train+dev) | CC BY-NC 4.0 | not stated | 4,621 | 4,080 | 2 | 541 | 99.0% | github `masakhane-io/lafand-mt` en-twi |
| smol (smolsent, smoldoc, gatitos en_ak) | CC BY 4.0 | "Twi" (Akan) | 8,884 | 8,824 | 139 | 20 | 76.2% | HF `google/smol` |
| flores_dev (aka_Latn + twi_Latn) | CC BY-SA 4.0 | Asante + Akuapem | 1,994 | 1,984 | 5 | 5 | 98.8% | FLORES-200 **dev** split (the eval uses devtest) |
| agric | CC BY-NC 4.0 | spoken Twi | 15,175 | 13,123 | 16 | 45 | 98.3% | HF `ghananlpcommunity/twi-english-agric` |
| navigation (capped at 5k) | CC BY-NC 4.0 | not stated | 4,642 | 4,958 | 0 | 42 | 79.9% | HF `ghananlpcommunity/navigation-corpus-twi` |
| citizens_budget | CC BY-NC 4.0 | Asante (card) | 317 | 277 | 0 | 0 | 100% | HF `ghananlpcommunity/twi-english-citizens-budget` |
| wikimedia | CC BY-SA | Twi/Akan Wikipedia, mixed | 11,117 | 8,895 | 39 | 1,314 | 89.4% | OPUS wikimedia v20260327 en-tw + ak-en |
| translatewiki | CC BY | not stated | 3,201 | 2,707 | 28 | 393 | 80.5% | OPUS translatewiki v2026-07-01 en-tw |
| pristine (20k passages sampled, split into sentences, capped at 60k) | CC BY-NC 4.0 (+ Gemini terms on the English side) | formal written Twi | 20,000 passages | 58,755 | 145 | 1,100 | 98.4% | HF `ghanaopenai/pristine-twi-english` shard 0000 |
| **total train** | | | | **138,949** | **575** | | **92.9%** | |
| val | CC BY-NC 4.0 | | | 500 | 0 | | | random sample of the MAFAND **test** split |

- "raw" means rows before cleaning. Cleaning splits long pairs sentence by sentence when both sides have the same
  sentence count; that is why navigation and pristine end up with more pairs than they started with.
- Cleaning repairs Twi look-alike letters (Greek ε → ɛ and similar; ghananlp_tw_en had 999 rows with them). It drops
  pairs that are empty, longer than 400 characters, untranslated, or more than 3:1 apart in length. The drops per source
  are listed in `manifest.json`.
- Deduplication is global on the normalised (en, tw) pair, using the benchmark's `match` normalisation: lower case, no
  spaces or punctuation, with look-alikes folded. Sources are taken in the table's order, so the first source keeps a
  shared pair.
- **Licences:** 57,756 pairs are permissive (CC BY / BY-SA) and 81,193 are non-commercial (CC BY-NC). NLLB-200 is itself
  CC BY-NC 4.0, so the fine-tuned model is non-commercial whatever data is used. That is fine for the demo. Pass
  `--sources azunre_verified,ghananlp_en_tw,ghananlp_tw_en,smol,flores_dev,wikimedia,translatewiki` for a
  permissive-only mix. The English side of pristine is Gemini output.
- **Twi variety:** the mix is mostly Asante with a large Akuapem share (azunre and FLORES twi_Latn). We train with the
  `aka_Latn` code because it won the 13 Dec benchmark for 1.3B in both directions.
- **ɛ/ɔ:** every source keeps the open vowels; 92.9% of Twi lines contain one. Unlike the BibleTTS text, none of these
  sources has them stripped.

### Candidates left out

| candidate | size | reason |
|---|---|---|
| OPUS NLLB en-tw / ak-en | 4.04M / 133k | LASER-mined and already in NLLB-200's own training data; noisy and Bible-heavy |
| ghananlpcommunity/english-twi_sentence-pairs-4m | 4.04M | same as OPUS NLLB with a similarity column |
| ghananlpcommunity/twi-english-paragraph-dataset_news | 257k | Twi side is NLLB-3.3B output (per the card), so it would teach the model its own errors |
| michsethowusu/twi-english-parallel-synthetic-50m | 47.9M | synthetic fragments; only 45% of sampled Twi lines have ɛ/ɔ |
| ghananlpcommunity/twi-english-parallel-text | 124k | dictionary headwords and glosses, not sentences |
| kweku2088/twi_to_english | 561k | no licence; looks like JW/Watchtower text (copyrighted) |
| ghanaopenai/twi-asr-english-parallel | 1.43M | ASR podcast text + Gemini English, and every row carries audio (huge download). Good v2 candidate for spoken style |
| ghananlpcommunity/english-twi-sentences-non-nouns | 1.76M | no provenance on the card |
| ghanaopenai *-llm-instruct-160k, *-reasoning-* | | instruction formats derived from the above |
| OPUS CCAligned ak-en, QED, Ubuntu | tiny | tiny and noisy |
| rootabytes/ghanaian-language-eval, Zenodo crowdsourced_data.csv | | these **are** the test sets |

## 2. Overlap with the eval sets: zero

The four test sets are loaded exactly as `mt_baseline_colab.ipynb` loads them for results/mt_benchmark_2026-12-13:

- crowd674 and akuapem150 from `rootabytes/ghanaian-language-eval` pinned at commit `8304cbc1`, `data/twi/*.jsonl`
- flores_aka (`aka_Latn`) and flores_twi (`twi_Latn`) from the FLORES-200 **devtest** tarball, 1,012 sentences each

The loader asserts the sizes 674/150/1012/1012.

**Rule:** a training or val pair is removed if either of its sides
(a) equals any test sentence, English or Twi, after normalisation;
(b) contains any 8-word run of a test sentence; or
(c) contains a whole 6–7-word test sentence.
Normalisation also folds Greek ε to ɛ: FLORES devtest itself uses Greek ε in 135 of the aka_Latn references and 36 of
the twi_Latn ones.

This removed 575 pairs (555 exact, 20 contained):

| test set hit | removed pairs |
|---|---|
| crowd674 | 405 |
| akuapem150 | 160 |
| flores_aka | 5 |
| flores_twi | 5 |

akuapem150 was drawn from azunre's `verified_data.csv`, which explains the 200 azunre removals.

**Proof:** `mt_data.py verify` (run automatically after `build`) reloads the test sets and rescans `train.tsv` and
`val.tsv` with the same index. Its output, `overlap_check.json`:

```
train: 138,949 pairs, eval_overlaps 0, duplicate_pairs 0
val:   500 pairs,     eval_overlaps 0, duplicate_pairs 0
val_sides_seen_in_train 0, sha256_match true, ok true
```

The build is deterministic: a second full build produced a byte-identical `train.tsv`.

- train sha256 `79d049003116f35bb51584465aabc1ac9880d967371a1deb7290245baa289fd2`
- val sha256 `8c327b436f42258627b3731f91621d0a5d1dc8e6c05d8657ca1b3d50aad3eea8`

The trainer refuses to start if the data's sha256 does not match `manifest.json`.

## 3. Training script

`scripts/train_mt_nllb.py`:

- **Model and data:** full fine-tune of nllb-200-1.3B. Each pair is used in both directions, shuffled and bucketed by
  length.
- **Optimiser and precision:** Adafactor with lr 1e-4, 500 warmup updates, then linear decay to 10%. Training runs under
  bf16 autocast with fp32 weights, for 2 epochs (about 17.4k updates at 32 examples per update).
- **GPU settings:** on an A100 (≥ 39 GB) the batch is 32 × 1. On an L4 it is 16 × 2 with gradient checkpointing on.
  Other GPUs are counted at the A100 rate. A non-A100 GPU is logged as a NOTE, following the "A100 first, L4 only if
  refused" rule.
- **Drive checkpoint every 30 min** (`--backup-minutes 30`): fp32 weights, Adafactor state, scheduler, data position, RNG
  and CU spent are saved locally. A background thread then copies them to `OUT/ckpt` through `ckpt.tmp` and a swap,
  so a session that dies mid-copy never corrupts the last good copy.
  - `OUT/train.log` and `OUT/status.json` are mirrored to Drive every 5 min.
  - Re-running the same command resumes from `OUT/ckpt`.
  - `--drive-bf16` halves the backup to about 2.7 GB, but resume is then not bit-exact.
- **CU cap** (`--cu-cap`, default 45): CU is counted as wall clock × rate (A100 9.6/h, L4 2.73/h) plus 0.25 h setup per
  session, summed across sessions. The run saves and stops when that count plus the final-eval reserve reaches the cap.
- **Final eval:** uses the benchmark's settings: fp16, beam 4, max_length 200, mean sentence chrF from sacrebleu CHRF()
  with NFC normalisation. It runs on all four sets in both directions, with per-sentence CSVs. `OUT/eval/comparison.md`
  compares each cell and the macro score with the 13 Dec 1.3B `aka_Latn` baseline:

  | direction | crowd674 | akuapem150 | flores_aka | flores_twi | macro |
  |---|---|---|---|---|---|
  | en2tw | 43.49 | 54.96 | 36.30 | 39.60 | 43.587 |
  | tw2en | 48.36 | 58.02 | 45.15 | 46.80 | 49.582 |

  `--baseline-eval` also re-scores the pretrained model with this script, as a check that the scoring reproduces the
  baseline.
- **`--mode probe`:** 100 updates, then a 50-sentence-per-set eval, one Drive backup, and `OUT/probe_projection.json`.
  The projection gives the measured examples/s and the full-run hours and CU on that GPU.
- **`--mode eval --weights DIR`:** scores any saved model.
- **Output:** `--mode full` ends by exporting `OUT/final_bf16` (model + tokenizer). `utils/pipeline.py` can load it with
  `from_pretrained`.

## 4. CPU checks run (19 Dec, zero CU)

- `python -m pytest -q tests/test_mt_data.py` → `5 passed`. This includes a check that the training labels are
  identical to `NllbTokenizer(src, text_target=tgt)`.
- Smoke run (`--mode smoke`: tiny random M2M100 with the real NLLB tokenizer, 200 pairs, 6 updates) completed the whole
  path: data sha check → train → val → checkpoint → projection → 4×2 eval → comparison.md. The log is
  `cpu_checks/train.log`. The chrF of 1–9 comes from a random 2-layer model and means nothing.
- Resume test (`cpu_checks/resume_test_train.log`): a run to update 20 with backups every ~1 s, then the same command to 40.
  It logged `resuming from …/ckpt … resume at update 20`. CU carried over, 0.34 → 0.58 including one 0.25 h setup
  charge.
- The real 1.3B model was **not** run on CPU. Its first GPU run will be the probe.

## 5. Launch on Colab (A100 first)

On the VM, after the usual `colab new --gpu A100` (L4 only if A100 is refused) and `colab drivemount`:

```bash
cd /content/ghana-languages-speech-to-speech-pipeline            # repo copy at this branch
pip -q install sacrebleu==2.4.3 sentencepiece pyarrow   # as mt_baseline_colab.ipynb; Colab's own transformers/torch (CPU checks used transformers 5.27.1, torch 2.16)
D=/content/drive/MyDrive/ghana_sts/mt
# data: rebuild (deterministic; sha is checked) or copy a prebuilt mt_data/ to $D/data
python scripts/mt_data.py build --cache /content/mt_dl --out $D/data          # ~260 MB download, CPU, a few minutes
# 1) probe: 100 updates + 50-sentence eval + measured projection (~0.5 h incl. setup)
python scripts/train_mt_nllb.py --mode probe --data $D/data --out $D/probe --cu-cap 6
cat $D/probe/probe_projection.json $D/probe/eval/comparison.md
# 2) full run: 2 epochs, Drive backup every 30 min, stops itself at the cap; re-run the same line after a session death
nohup python scripts/train_mt_nllb.py --mode full --data $D/data --out $D/run1 --cu-cap 45 --baseline-eval \
  > /content/mt_full.out 2>&1 &
```

- Start the keepalive cell and the logsync script, as for F5 v2. Check progress with
  `colab ssh -s NAME -- 'tail -3 /content/drive/MyDrive/ghana_sts/mt/run1/train.log' </dev/null`, every 30 min.
- Run one session at a time, and copy the results off the VM before stopping it. Everything this script writes already
  goes to Drive except the local scratch copy.
- If the probe's measured speed projects more than the cap, cut the run with `--epochs 1` rather than raising the cap.

## 6. GPU hours and CU estimate

No NLLB training speed has been measured on any GPU yet, so these numbers are estimates and the probe replaces them with
a measurement.

**Inputs:**

- The workload is 138,949 pairs × 2 directions × 2 epochs = **555,796 training examples**.
- The mean length is 22 English + 24 Twi NLLB tokens (3k-pair sample), and 0.03% of Twi sides exceed the 128-token
  truncation.
- The assumed throughput for 1.3B full fine-tuning with bf16 autocast and Adafactor is 60–150 examples/s on an A100
  (40 GB). On an L4 it is 15–40 examples/s (about a quarter of the A100, with gradient checkpointing).
- Colab sessions die about every 1 h in practice (18–19 Dec). Each death costs about 0.25 h of setup plus up to 30 min
  of work lost since the last backup; I budget about 0.4 h per death.

| step | A100 (9.6 CU/h) | L4 (2.73 CU/h) |
|---|---|---|
| probe (setup + download + 100 updates + small eval) | ~0.5 h → **~5 CU** | ~0.6 h → **~2 CU** |
| full training, 2 epochs | 1.0–2.6 h | 3.9–10.3 h |
| setup + session deaths (≈1 per hour) | 0.6–1.4 h | 1.9–4.5 h |
| final eval (4 sets × 2 directions, beam 4) + pretrained re-score | ~0.2 h | ~0.4 h |
| **full run total** | **1.8–4.2 h → ~17–40 CU** | **6.2–15.2 h → ~17–41 CU** |

The A100 and the L4 come out about the same in CU, but the A100 finishes in one evening and survives the 1 h session
deaths with far fewer resumes. That is why the plan is A100 first. On an L4, plan the run as many sessions.

**Proposed cap: 80 CU for the whole MT stage**, the bottom of the plan's 80–120:

- probe `--cu-cap 6`;
- full run `--cu-cap 45`;
- 29 CU held back for one second run, only if the first run fails to beat the baseline macro score (e.g. 1 epoch at a
  lower lr, or adding a back-translation set) or needs a re-eval.

Caveat: the script's CU count is by wall clock. When a session dies, the minutes after the last backup are not counted,
so on each resume compare with `colab usage`.

## 7. Blockers and open points

- **No GPU speed measurement yet.** The CU table above is an estimate; run the probe first.
- **Drive copy speed** of the 5.5 GB fp32 checkpoint is unmeasured. It runs in a background thread and does not block
  training; switch to `--drive-bf16` if a copy takes over about 5 min.
- **Not every source is pinned.** MAFAND comes from GitHub `main`, and the HF sets come from `refs/convert/parquet`, which follows the latest revision. If any upstream changes, the sha check stops training and you must
  rebuild, which gives new counts; or copy the prebuilt data to Drive instead. Zenodo, OPUS and FLORES are fixed versions.
- **Licences are as stated on the cards (checked 19 Dec).** The Ghana-NLP sets state CC BY 4.0 in the card text but
  carry no licence tag.
