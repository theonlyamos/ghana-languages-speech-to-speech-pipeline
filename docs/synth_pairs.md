# Synthetic parallel speech (plan stages 5 and 6)

`scripts/synth_pairs.py` makes English ↔ Twi speech pairs for the later Hibiki-style
end-to-end interpreter. One resumable, sharded pipeline, two directions:

| direction | source speech (real) | translation | target speech (synthetic) |
|---|---|---|---|
| `tw2en` (stage 5) | WAXAL `aka_asr` **train** split + human transcripts | NLLB `aka_Latn → eng_Latn` | Kokoro-82M, 4 fixed voices (default) or F5 English |
| `en2tw` (stage 6) | LibriSpeech `train.clean.100` (or `.360`) + transcripts | NLLB `eng_Latn → aka_Latn` | F5 Twi voice (`--f5-ckpt`, `--f5-vocab`, `--ref-wav`, `--ref-text`) |

Each pair goes through: MT (batched, longest-first, batch halves on OOM) → back-translation →
TTS → target-side ASR (one CTC pass gives both the transcript and the forced alignment) →
source-side forced alignment → filter decision → FLAC audio in the shard tar + one JSONL record.

Every metric is stored, including for rejected pairs, so `export` can re-apply different
cutoffs later on CPU without regenerating anything.

## What is plugged in where

| role | argument | default | later swap |
|---|---|---|---|
| translation | `--mt-model` (HF id **or local path**) | `facebook/nllb-200-1.3B` | the stage-2 fine-tune folder from `interp-mt-prep` |
| back-translation | `--bt-model` | same as `--mt-model` | |
| Twi CTC (ASR + alignment) | `--tw-ctc-model`, `--tw-ctc-adapter`, `--tw-ctc-lora` | `facebook/mms-1b-all`, adapter `aka` | the stage-1 fine-tune from `interp-asr-prep` (path, `--tw-ctc-adapter ''` if it is a plain CTC model, or a LoRA folder) |
| English CTC (ASR + alignment) | `--en-ctc-model` | `facebook/wav2vec2-large-960h-lv60-self` | |
| target ASR for CER only | `--asr-model` | unset (the target CTC model is used) | e.g. `openai/whisper-large-v3-turbo` for English |
| English TTS | `--tts kokoro --voices …` | `af_heart am_michael bf_emma bm_george` (US/UK, female/male) | `--tts f5` (pretrained F5 English) |
| Twi TTS | `--tts f5 --f5-ckpt --f5-vocab --ref-wav --ref-text` or `--voice-file` | none (required) | the stage-3 retrained voice |

Model weights are never stored in the repo. Any local folder that
`AutoModelForSeq2SeqLM.from_pretrained` / `Wav2Vec2ForCTC.from_pretrained` can open works.
NLLB language codes are applied only if the tokenizer has them (`--src-code/--tgt-code` to override).

## Launch commands (Colab, L4 or A100)

Setup cell (once per VM):

```bash
!git clone -b interp-synth-prep https://github.com/theonlyamos/ghana-languages-speech-to-speech-pipeline /content/repo
%cd /content/repo
!apt-get -qq install -y espeak-ng          # Kokoro's fallback G2P
!pip -q install "kokoro>=0.9.4" "misaki[en]>=0.9.4" sacrebleu jiwer pyarrow soundfile f5-tts
from google.colab import drive; drive.mount('/content/drive')
```

`HF_TOKEN` must be in the environment for gated/rate-limited Hub reads (Colab Secrets do not work in
CLI-driven kernels; use a token file on Drive there).

### 1. Probe first (measures the real cost; writes `<out>/probe-N/probe.json`)

```bash
# Stage 5, Twi -> English
python scripts/synth_pairs.py run --direction tw2en --out /content/synth/tw2en \
  --drive-dir /content/drive/MyDrive/ghana_synth/tw2en \
  --mt-model /content/drive/MyDrive/ghana_mt/nllb-1.3B-ft --probe 1000

# Stage 6, English -> Twi
python scripts/synth_pairs.py run --direction en2tw --out /content/synth/en2tw \
  --drive-dir /content/drive/MyDrive/ghana_synth/en2tw --stream-source \
  --mt-model /content/drive/MyDrive/ghana_mt/nllb-1.3B-ft \
  --tw-ctc-model /content/drive/MyDrive/ghana_asr/mms-1b-aka-ft --tw-ctc-adapter '' \
  --f5-ckpt /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_last.pt \
  --f5-vocab /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/vocab.txt \
  --ref-wav /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/ref.wav \
  --ref-text /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/ref.txt --probe 1000
```

The probe prints s/sentence, s/pair and projected CU per 10k pairs (and per 10k *kept* pairs) at
A100 13.1 CU/h (stage 2 measured on the 80 GB A100) and L4 2.73 CU/h, plus the time per stage. Model loading is reported separately
and left out of the per-pair numbers. A probe only says something about the GPU it ran on.

To pick the English voices, compare engines on throughput and round-trip CER first:

```bash
python scripts/synth_pairs.py tts-bench --out /content/synth/tts_bench --engines kokoro f5 \
  --voices af_heart af_bella am_michael am_fenrir bf_emma bm_george --n 50 --save-audio
```

Keep 3–4 voices with low CER and a male/female, US/UK spread, then pass them with `--voices`.

### 2. Full run (same command without `--probe`; rerun the identical command to resume)

```bash
python scripts/synth_pairs.py run --direction tw2en --out /content/synth/tw2en \
  --drive-dir /content/drive/MyDrive/ghana_synth/tw2en \
  --mt-model /content/drive/MyDrive/ghana_mt/nllb-1.3B-ft \
  --voices af_heart am_michael bf_emma bm_george --voices-per-item 3 --match-gender \
  --shard-size 200 --cu-cap 60 --deadline-min 600
```

Session controls: `--cu-cap` (stop before the session passes N CU, from the measured rate),
`--deadline-min` (start no shard that would finish after N minutes), `--max-shards`.

### 3. Export (CPU, any time; re-apply cutoffs)

```bash
python scripts/synth_pairs.py export --out /content/drive/MyDrive/ghana_synth/tw2en --max-cer 0.08 --min-bt-chrf 40
```

Writes `pairs.jsonl` (kept pairs; `--all` for every pair) and `export_summary.json`.

### Plan only (CPU, no GPU needed)

`python scripts/synth_pairs.py plan --direction tw2en --out /content/synth/tw2en` writes
`plan.json` (which source rows go into which shard, with exclusion counts).

## Resume, shards and backups

- `plan.json` fixes the shard → source-row mapping (seeded shuffle), so every resume makes the same shards.
- A shard is written as `shards/<direction>-NNNNN.tar` (FLAC audio) + `records/<direction>-NNNNN.jsonl`,
  then `manifest.json` is rewritten atomically, and those three files plus the current log are copied
  to `--drive-dir` at once. **A reclaimed session loses at most the shard in progress.**
- On start, if Drive's manifest has more finished shards than the local one (new VM), plan,
  manifest and records are restored from Drive. A shard counts as done only if its tar
  (with the recorded size) and records exist locally or on Drive; done shards are skipped.
- Half-written shards (`work/`) are deleted and redone.
- A timer thread mirrors the whole output folder, run logs included, to Drive every
  `--backup-min` minutes (30 by default), plus a final backup on exit.
- Run logs: `logs/run-<UTC time>.log` (also echoed to stdout), synced with every shard.
- Seeds come from item ids, so a redone shard picks the same voices.

## Data hygiene

- **tw2en uses WAXAL `data/ASR/aka/aka-train-*` only.** Planning refuses any file whose name contains
  `test`/`valid`.
- Exclusions (applied when planning): every transcript of `aka-test-*` (whole text and each sentence),
  and the 220 TTS eval texts in `scripts/synth_exclude/twi_tts_eval_220.tsv` (exact, per sentence, and as
  substrings ≥ 20 chars). On the first WAXAL train file, 50 of 2000 rows matched and were dropped.
  `--exclude-file` adds more lists.
- LibriSpeech presets read the `train.clean.100` / `train.clean.360` parquet only.

## Filtering (all cutoffs are arguments; `export` can change them later)

| check | argument | default |
|---|---|---|
| target ASR round-trip CER (normalised: lower case, no punctuation, no tone marks, ɛ/ɔ look-alikes folded) | `--max-cer` | 0.10 for English targets, 0.20 for Twi |
| back-translation chrF (target text → source language vs. source transcript) | `--min-bt-chrf` (-1 disables BT) | 35 |
| target/source duration ratio | `--min-dur-ratio`, `--max-dur-ratio` | 0.3 – 3.0 |
| word alignment coverage, both sides | `--min-align-coverage`, `--no-require-align` | 0.8 |
| source clip length | `--min-src-sec`, `--max-src-sec` | 0.5 – 35 s |

Stage 6's tone-score gate (plan artifact) is not in this script: the tone metric does not exist yet.
CER does not catch tone errors.

## Manifest schema (`schema_version` 1)

`manifest.json`:

```jsonc
{
  "schema_version": 1, "direction": "tw2en", "created_utc": "...",
  "plan_n_items": 12000, "plan_n_shards": 60, "source_license": "CC-BY-4.0 ...",
  "config": { /* run arguments: models, voices, sample rates, ... */ },
  "cutoffs": {"max_cer": 0.1, "min_bt_chrf": 35, "min_dur_ratio": 0.3, "max_dur_ratio": 3.0,
              "min_align_coverage": 0.8, "require_align": true},
  "shards": {
    "tw2en-00000": {"status": "done", "tar": "shards/tw2en-00000.tar", "records": "records/tw2en-00000.jsonl",
                    "sha256": "...", "bytes": 1587200, "secs": 73.3, "finished_utc": "...", "gpu": "NVIDIA L4",
                    "pairs": 200, "ok": 198, "kept": 160, "src_hours": 0.6, "tgt_hours_kept": 0.5,
                    "median_cer": 0.04, "median_bt_chrf": 52.1, "reject_reasons": {"cer": 20, "bt_chrf": 18}}
  },
  "sessions": [{"started_utc": "...", "ended_utc": "...", "gpu": "NVIDIA L4", "cu_rate": 2.73,
                "shards_done": 5, "secs": 3600, "est_cu": 2.8, "stage_secs": {"mt": 300, "tts": 1800, "...": 0},
                "log": "run-20261228-090000.log"}],
  "totals": {"pairs": 1000, "ok": 990, "kept": 800, "bytes": 0, "secs": 0, "tgt_hours_kept": 2.5, "shards_done": 5}
}
```

Each line of `records/<shard>.jsonl` (and of `pairs.jsonl` after `export`) is one pair:

```jsonc
{
  "pair_id": "<source id>__<voice>", "direction": "tw2en", "shard": "tw2en-00000",
  "status": "ok",                 // or decode/skipped_duration/empty_translation/tts_empty/tts: ...
  "keep": true, "reject_reasons": [],   // cer, bt_chrf, dur_ratio, align_source, align_target, ...
  "source": {"dataset": "google/WaxalNLP", "split": "train", "file": "data/ASR/aka/aka-train-00000.parquet",
             "row": 1551, "orig_id": "...", "speaker_id": "72", "gender": "", "lang": "tw",
             "text": "<cleaned transcript>", "audio": "<id>.src.flac", "sr": 24000, "dur": 21.03,
             "license": "CC-BY-4.0 ..."},
  "target": {"lang": "en", "text": "<MT output>", "audio": "<pair_id>.tgt.flac", "sr": 24000, "dur": 13.7,
             "tts": {"engine": "kokoro", "model": "hexgrad/Kokoro-82M", "voice": "bf_emma"}},
  "mt": {"model": "...", "bt_model": "...", "src_code": "aka_Latn", "tgt_code": "eng_Latn", "bt_text": "..."},
  "align": {
    "source": {"model": "facebook/mms-1b-all#aka", "coverage": 1.0, "frame_sec": 0.02,
               "words": [{"w": "Aberanteɛ", "s": 0.10, "e": 0.76, "p": 0.58}]},
    "target": {"model": "facebook/wav2vec2-large-960h-lv60-self", "coverage": 1.0, "frame_sec": 0.02,
               "words": [{"w": "A", "s": 0.05, "e": 0.12, "p": 0.97}]}
  },
  "filter": {"asr_model": "...", "asr_text": "...", "cer": 0.04, "bt_chrf": 52.1, "dur_ratio": 0.65}
}
```

Audio paths are tar member names under `<shard>/` in `shards/<shard>.tar` (FLAC, 16-bit, `--store-sr`
24 kHz). Word times are seconds from the start of that clip; `p` is the mean CTC posterior of the
word's characters (`null` and zero length for words with no alignable letters, such as digits).
Characters an aligner lacks are romanised (ɛ→e, ɔ→o) for alignment only; the stored words are unchanged.
Rejected pairs keep their metrics; their target audio is kept too unless `--drop-rejected-audio`.

## Expected cost per 10k pairs — ESTIMATED, not yet measured

Not measured: these numbers come from earlier F5 throughput runs in this repo, not from a probe
of this pipeline. Replace them with `--probe 1000` results before sizing the run.

Assumptions: average source clip ~12 s, target speech of about the same length; MT 1.3B beam 4
plus back-translation ≈ 0.4 s/pair; CTC ASR + both alignments ≈ 0.2 s/pair.

| direction | TTS basis | est. GPU s/pair | L4 (2.73 CU/h) | A100 (9.6 CU/h) |
|---|---|---|---|---|
| tw2en, Kokoro | Kokoro on GPU, RTF ≈ 0.02 (not measured here) | ~0.9 | **~7 CU** | ~24 CU |
| tw2en, F5 English | F5 pretrained, L4 bucketed B=1, RTF 0.226 (`results/phase0_gaps_2026-12-18/f5`) | ~3.3 | ~25 CU | — |
| en2tw, F5 Twi | same F5 RTF on L4; A100 RTF 0.357 at B=1 (`results/phase0_full_2026-12-17`) | ~3.3 (L4) / ~4.9 (A100) | **~25 CU** | ~130 CU |

- On L4, F5 batching made throughput worse (B=1 RTF 0.226, B=16 0.375; the GPU sits at its 72 W
  power cap), so `--tts-batch-size` defaults to 1. Try 4–8 only in an A100 probe.
- For F5 the A100 costs ~5× the L4 per pair in the earlier runs. The probe should check this before
  the "A100 first" default is used for stage 6.
- Per 10k *kept* pairs, divide by the keep rate the probe reports.
- Source size: WAXAL `aka` has 6 train files (~2,000 rows each, ~12k items after exclusions,
  ~55 h). 30k+ tw2en pairs need `--voices-per-item 3`. LibriSpeech clean-100 has ~28.5k utterances,
  clean-360 ~104k.

## Licences (checked 2026-12-19 on the Hugging Face cards)

| item | licence | synthetic derivatives |
|---|---|---|
| WAXAL `aka_asr` (University of Ghana, from UGSpeechData) | CC-BY-4.0 on the WAXAL card | Allowed with attribution. **Open item:** the plan notes UGSpeechData is CC BY-NC-ND on GitHub; if that governs, ND forbids derivatives. Settle before release. |
| LibriSpeech (`openslr/librispeech_asr`) | CC-BY-4.0 | Allowed with attribution |
| NLLB-200 (600M / 1.3B), and fine-tunes of it | CC-BY-NC-4.0 (weights) | Model is non-commercial; treat translations made with it as research/non-commercial |
| MMS-1B-all (Twi CTC), MMS-TTS | CC-BY-NC-4.0 | Used for filtering/alignment (MMS-TTS only in the CPU smoke test) |
| F5-TTS base weights (`SWivid/F5-TTS`), and the Twi fine-tune | CC-BY-NC-4.0 | en2tw target audio is made by an NC model: research/non-commercial |
| Kokoro-82M | Apache-2.0 | Allowed |
| wav2vec2-large-960h-lv60-self | Apache-2.0 | Allowed |

In short: the source audio permits derivatives with attribution, but the pairs as generated
(NLLB text, F5 audio) should be treated as non-commercial research data. Each record carries its
source licence.

## CPU smoke test (19 Dec 2026, no GPU, 0 CU)

Stand-ins sized for a 2-core, 3.8 GB machine with 1.7 GB free disk (the real models do not fit):

| role | tw2en smoke | en2tw smoke |
|---|---|---|
| MT | `scripts/synth_make_tiny_nllb.py`: a random 1-layer M2M100 with the real NLLB tokenizer (exercises the NLLB code path; its output is noise) | `Helsinki-NLP/opus-mt-en-tw` (Marian, Apache-2.0, safetensors from `refs/pr/1`): real Twi, and a non-NLLB model plugged into `--mt-model` |
| back-translation | same tiny NLLB | tiny NLLB (`--bt-model`) |
| TTS | Kokoro-82M, 4 default voices | `facebook/mms-tts-aka` via `--tts mms` (F5 does not fit) |
| CTC ASR + alignment, both languages | `facebook/wav2vec2-base-960h` (MMS-1B does not fit) | same |

Commands (6 items, 3 shards of 2 each, from the first source parquet file):

```bash
python scripts/synth_make_tiny_nllb.py --out smoke/models/tiny-nllb
SMOKE="--num-beams 1 --en-ctc-model facebook/wav2vec2-base-960h --tw-ctc-model facebook/wav2vec2-base-960h \
  --tw-ctc-adapter '' --max-source-files 1 --limit 6 --shard-size 2 --low-mem --stream-source"
python scripts/synth_pairs.py run --direction tw2en --out smoke/tw2en_b --drive-dir smoke/drive/tw2en_b \
  --mt-model smoke/models/tiny-nllb --mt-max-new-tokens 40 --min-mt-latin 0 $SMOKE
python scripts/synth_pairs.py run --direction en2tw --out smoke/en2tw_b --drive-dir smoke/drive/en2tw_b \
  --mt-model smoke/models/opus-mt-en-tw --bt-model smoke/models/tiny-nllb --mt-max-new-tokens 80 \
  --tts mms --mms-tts-model facebook/mms-tts-aka $SMOKE
```

What happened:

- **Kill and resume, both directions:** each run was SIGKILLed during shard 1 (after shard 0 had
  finished). Drive then held shard 0's tar, records and manifest, and only the local `work/` held the
  half-made shard 1. The local output folder was deleted (a new VM), and the same command was run again.
  It restored plan, manifest and records from Drive, skipped shard 0, redid shards 1–2 and finished
  3/3 shards and 6 pairs. The manifest lists two sessions; the killed one has no `ended_utc`.
  All shard tar sha256 values match the manifest, and every record's audio is in its tar.
- **Same results after a resume:** the redone en2tw shard 1 has the same metrics as an uninterrupted run (CER 0.438).
- **Time per shard of 2 items on CPU:** tw2en ~128 s (Kokoro reading noise text takes 89 s of it); en2tw ~25 s.
- **Filtering:** every pair was rejected (noise MT, CPU ASR), as expected. `export --max-cer 0.6
  --min-bt-chrf 0 --max-dur-ratio 10 --min-align-coverage 0` re-decided 5/6 en2tw pairs as kept with no recomputation.
- **Probe:** `--probe 4` on en2tw wrote `probe.json`: 8.96 s/pair on CPU, with time per stage. The CU
  projection it prints is CPU time, so it does not carry over to a GPU.
- **tts-bench (Kokoro, CPU, 3 sentences):** `af_heart` 1.49 s/sentence, RTF 0.37, CER 0.0;
  `bm_george` 2.19 s/sentence, RTF 0.45, CER 0.0.
- Kokoro spells out non-Latin characters ("ARABIC LETTER SIXTY FIVE"), so the pipeline now rejects
  translations before TTS when they are under `--min-mt-latin` (0.9) Latin letters or longer than
  `--max-mt-len-ratio` (3×) the source text.

Unit tests (no models, no downloads): `python -m pytest tests/test_synth_pairs.py` (20 tests: alignment,
filters, voices, exclusion, crash-and-resume from Drive, probe, F5 batching with OOM split).

**Not exercised on CPU:** the F5 backend with real weights (covered only by a fake-F5 unit test),
MMS-1B with the `aka` adapter, NLLB-1.3B, Whisper `--asr-model`, and real Google Drive. The first GPU
probe is the first run of those.
