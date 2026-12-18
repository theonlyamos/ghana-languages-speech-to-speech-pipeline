# Plan: retrain the Twi F5 voice with the BibleTTS text restored (`twi_v2`)

Status: approved by Amos on 18 Dec 2026. This plan is being carried out on branch `f5-twi-v2-bibletts-text`,
with results in `results/f5_twi_v2_2026-12-18/`. **GPU rule: A100 first, L4 only as a fallback** (see §4).

## 0. Why

`results/phase0_gaps_2026-12-18/f5_twi_reffix/results.md` showed that all 21,629 BibleTTS Asante Twi rows used to train
`ghana_f5/models/tts_f5/twi/` (57.7 of 190.5 h, 30 % of the hours) had every non-ASCII character and punctuation mark
replaced by a space. The model therefore heard 57.7 h of the reference speaker saying ɛ/ɔ where the text had a word
break. Fixing only `ref.txt` changed nothing (WER 41.8 vs 41.0, p = 0.25). Retraining on the correct text is the
remaining fix for the word-boundary errors.

Baseline word-boundary errors (`results/f5_twi_v2_2026-12-18/word_splits.py`; an error counts only when the
concatenated words are exactly equal):

| run | ref words | synth splits | synth merges | real splits | real merges |
|---|---|---|---|---|---|
| model_backup_b, old ref.txt (41.0 / 11.2) | 6,844 | 68 | 110 | 30 | 38 |
| model_backup_b, fixed ref.txt (41.8 / 11.4) | 6,844 | 73 | 117 | 30 | 38 |

The synthesized speech has about 2.6× as many boundary errors as the real recordings.

## 1. Text restoration

**Source text.** eBible.org `twiasante` (Biblica® *Open Asante Twi Contemporary Bible*, © 1996, 2020 Biblica),
`https://ebible.org/Scriptures/twiasante_vpl.zip` → `twiasante_vpl.txt`: 31,100 lines `BOOK C:V text`, no empty verses.

**Mapping.** BibleTTS file stems are `BOOK_CCC_Verse_VVV` (e.g. `2CH_001_Verse_002`). The key is
(book, chapter, verse). BibleTTS uses USFM book codes, while the VPL file uses BibleWorks codes for 11 books:
SNG→SOL, EZK→EZE, JOL→JOE, NAM→NAH, MRK→MAR, JHN→JOH, PHP→PHI, JAS→JAM, 1JN→1JO, 2JN→2JO, 3JN→3JO.
The 18 Dec check did not map these codes. That is the likely cause of most of its 1,953 `no_verse` files
(those 11 books hold 3,411 verses). The mapping is in `USFM_TO_VPL` in `scripts/train_tts_f5.py`, so the real
`no_verse` count is measured during prepare.

**Match rule** (`restore_bible_text`). Let `strip(v)` be the BibleTTS rule (NFC, every char outside `[A-Za-z0-9 ]`
→ space, collapse spaces). The 18 Dec check showed that this rule reproduces the 2 Chronicles 1:2 reference text
character for character. BibleTTS kept `?` and `-` in some clips, so `strip` is applied to both sides.
- `exact`: `strip(verse) == strip(BibleTTS text)`. The clip gets the eBible verse.
- `markup`: the same words plus inserted USFM marker tokens only (`nd`, `wj`, `qs`, `tc1`/`tcr2`/`th1`/`thr1`…),
  found by a difflib alignment. These markers are formatting (`\nd Awurade\nd*` = small caps), not speech.
- `initial`: as `markup`, plus BibleTTS's own extraction loss and nothing else: a word that lost its first letter
  (`na`→`a`, `Mede`→`ede`, `mframa`→`frama`, `Ao`→`o`), or a one-letter stripped word that vanished (`wɔ`→`w`→gone,
  `sɛ`, `bɛ`). The narrator read the printed verse, so the eBible text is the transcript. The tier is recorded per
  clip in `bibletts_restore.csv`, so a later run can exclude it.
- `mismatch`: anything else, e.g. footnote text (`f fr 2 2 ft …`), a section heading run on after the verse, a Psalm
  title present in only one side, or any changed word. **Dropped.**
- `no_verse` / `bad_name`: **dropped.**

There is no fuzzy threshold: every allowed difference is one of the named patterns above. `--bibletts-unmatched
stripped` keeps unmatched clips with their stripped text, but that would put the bug back, so it is off.

**Measured on the CPU session (18 Dec, all 21,629 clips; `no_verse` = 0 after the book-code fix).** The first rule
(no `?`/`-` handling, no `initial` tier) kept 12,578 clips (exact 9,979 + markup 2,599; 33.7 h after the numeral and
duration filters) and rejected 9,051. Inspecting the rejects showed the `?`/`-` and lost-first-letter patterns in
most of them. With the rule above: 20,585 clips match (exact 11,356, markup-only 3,301, the rest `initial`); about
1,044 stay `mismatch`. The first letters lost most often are `n` (3,527), `m`, `a`, `M`, `N`; the vanished one-letter
words are mostly `w` (`wɔ`), `W`, `s` (`sɛ`). Final counts after the numeral and duration filters are in `sources.json`.

**Validation.** The round trip is part of the rule: every restored row satisfies
`strip(verse)` = BibleTTS text, minus marker tokens. The unit tests in `tests/test_train_tts_f5.py` cover the real
2CH 1:2 and EZR 1:5 cases. After prepare, a spot check prints 10 random restored rows next to their BibleTTS text.

**Normalisation** (the same `normalize()` used for every source): NFC; Greek ε / reversed-c lookalikes → ɛ/ɔ;
curly quotes and U+02BC `ʼ` (8,516 in the VPL, as in `nʼani`) → `'`; U+2006 and NBSP collapse to a single space.
- **Punctuation is kept** (`, . ; ? ! : " ' - ( ) —`). The other three sources and all inference text (NLLB output)
  carry punctuation, and F5 uses it for pauses.
- **Numerals:** 315 verses contain digits (e.g. `1,000`), which the reader speaks as Twi number words. These are
  **dropped** (`--bibletts-keep-digits` keeps them), as Loud Lounge rows with digits already are.
- **Letters missing from the vocab** (the VPL has 313 `ã`, 33 `õ`): F5 maps an unknown symbol to index 0, which
  is the space, so an unknown letter would become a word break again. `--vocab-from` folds such letters to their base
  letter (ã→a) if the base is in the vocab, and otherwise stops prepare.

## 2. Licences

| item | licence | commercial use | source |
|---|---|---|---|
| eBible `twiasante` text | **CC BY-SA 4.0** | yes | `https://ebible.org/find/details.php?id=twiasante` and `twiasante_about.htm` in `twiasante_vpl.zip` |
| BibleTTS (OpenSLR 129) audio + text | **CC BY-SA 4.0** ("commercial-friendly") | yes | `https://www.openslr.org/129/` |

Conditions on the twiasante text: attribution with "The original work by Biblica, Inc. is available for free at
www.biblica.com and open.bible.", a statement of the changes made, the copyright notice "Copyright © 1996, 2020 by
Biblica, Inc.", **removal of the Biblica® trademark from derivative works**, and ShareAlike. Nothing here blocks
the run. The trademark clause matters only if we redistribute a modified copy of the text. The training manifest
records only verse keys, and `sources.json` names the licence. Whether a model trained on CC BY-SA text is a ShareAlike
"adapted work" is legally unsettled; see §6. The voice is non-commercial anyway, because F5TTS_v1_Base weights and
three sources (Loud Lounge, twi_multispeaker; plus jw_twi if ever used) are CC BY-NC.

## 3. Code changes (`scripts/train_tts_f5.py`, done on this branch)

- `prepare --bibletts-text-from twiasante_vpl.txt`: restores each `--input` BibleTTS clip as described in §1 and
  writes `bibletts_restore.csv` (stem, tier, kept), with the counts added to `sources.json`.
  Options: `--bibletts-unmatched drop|stripped` (default `drop`) and `--bibletts-keep-digits`.
- `prepare --copy-folder-audio`: writes 24 kHz FLAC copies of the kept BibleTTS clips into `<out>/wavs/bibletts/`.
  The prepared folder is then self-contained and about a third of the 48 kHz size, so it can be moved to Drive.
- `prepare --vocab-from <old voice>/vocab.txt`: uses the existing voice's vocab unchanged, folds or rejects letters
  it lacks, and never grows it. The old vocab already contains ɛ/ɔ/Ɛ/Ɔ (checked on 18 Dec).
- `train --init-from …/twi/model_backup_b.pt`: copies only that checkpoint's EMA weights into
  `twi_v2/pretrained_init.pt`. F5 then starts at update 0 with a fresh optimizer and LR schedule. A plain resume would
  restore the old run's schedule, already decayed to ~0. The command checks that the embedding has `len(vocab)+1` rows.
- `LOOKALIKES` gains `ʼ`→`'`.
- New voice name **`twi_v2`**, with Drive backups in `ghana_f5/models/tts_f5/twi_v2/` (`--backup-dir`, every 30 min
  + each epoch, two alternating slots). `ghana_f5/models/tts_f5/twi/` is only read, never written.

**Continue or restart?** Continue from `model_backup_b.pt` (its EMA weights).
- A restart from F5TTS_v1_Base would have to repeat the whole original run: 20 epochs (notebook `EPOCHS = 20`,
  `BATCH_FRAMES = 4000`, A100, "about 8–10 hours" per the notebook; the exact update count is read from the
  checkpoint's `update` key on the VM). That is roughly 100+ A100 CU, far over the 40 CU cap.
- 70 % of the hours (WAXAL, Loud Lounge, twi_multispeaker) are unchanged and already learned. Only the Bible
  speaker's text-audio pairing needs correcting.
- The vocab is identical, so no embedding surgery is needed.
- Cost of this choice: the model starts with the old ɛ/ɔ→space habit, so a short run may not fully unlearn it. The
  result is compared against `model_backup_b` on the same sentences, which measures exactly that.

**Data mix.** The four sources are kept as before (BibleTTS first, so the reference clip stays the Bible speaker,
then `waxal_twi`, `loud_lounge`, `twi_multispeaker`). Only the BibleTTS text changes, minus the dropped clips. The
`waxal_twi` source is still TTS/twi, which has zero text overlap with the 220 ASR/aka eval sentences (18 Dec check).

## 4. Compute

**GPU: A100 first** (Amos's rule, 18 Dec). Request `--gpu A100` (`--high-mem` if offered). If Colab refuses
(HTTP 503 / no capacity), retry once, then fall back to L4. Record which GPU ran and why. The text restore and data
prep need **no GPU** and run on a CPU runtime.

| session | runtime | work | time | CU |
|---|---|---|---|---|
| 1 prep | CPU (high-mem if allowed) | download asante-twi.tgz (15 GB, streamed into tar), restore text, stream the 3 HF sources, write 24 kHz FLAC, tar dataset to Drive | 2–3 h | ≈ 0.2–0.5 (CPU rate measured from the balance) |
| 2 train + eval | **A100** (rate unmeasured; Colab lists ≈ 11–13 CU/h) | copy dataset from Drive, install, torch tests, 100-update probe, train, 220-sentence eval, copy results back | ≈ 3.0 h | ≈ 35 |
| | L4 fallback (2.73 CU/h measured) | same | ≈ 12 h | ≈ 33 |

**Hard cap: 40 CU in total** (balance 984.77 before the sibling speed job), checked with `colab usage` before and
after each session. The A100 rate is measured from the first 15 minutes of balance change, and the training length is
set from it:
- train budget (CU) = 40 − CPU session − measured A100 rate × (setup 0.35 h + eval 0.35 h + copy-back 0.1 h) − 2 CU margin.
- **Batch size on A100:** the probe tries `--batch-frames` 19200 (40 GB) or 38400 (80 GB, F5's own pre-training
  batch per GPU) with `--grad-accum 1`, steps down on OOM, and measures frames/s. The original run used 4000 × 2 = 8000
  frames/update on 24 GB; a larger update is fine for a continuation at `--lr 1e-5`.
- **Epochs** = floor(train budget hours × measured frames/s × 3600 / dataset frames), with dataset frames = hours ×
  93.75. At a rough guess of 30–50 k frames/s on an A100, the ~170 h dataset (≈ 57 M frames) takes 20–30 min per
  epoch, so the budget buys about 4–6 epochs. If it buys less than 1 epoch, train 1 epoch and stop at the cap; the EMA
  is still usable.
- `--warmup 300`; `--ema-beta` set so that 10/(1−β) ≈ one epoch of updates (e.g. 0.9975 for 4 k updates/epoch).
- Checkpointing: `--backup-dir /content/drive/MyDrive/ghana_f5/models/tts_f5/twi_v2`, every 30 min + each epoch,
  `--keep-checkpoints 0`. If Colab cuts the session, the next VM restores the newest complete slot and resumes.
  The cap still applies across both VMs.
- **One session at a time:** start only when `colab sessions` shows none (the speed read-back job held it until 10:32 UTC on 18 Dec).
  Post each Drive consent link on the project Board and as an urgent notification. Stop each session as soon as its
  results are copied off.

## 5. Evaluation and success criteria

- **Same read-back test:** the same 220 WAXAL ASR/aka test sentences (seed 1), NFE 32, B = 1, griot-nano-1 greedy
  CTC, `compare_asr.normalize`. The script is a copy of `f5_twi_speed/intelligibility.py` that loads `twi_v2`'s
  newest complete backup slot (EMA weights).
- **Reference clip held fixed:** the fixed `twi/ref.wav` + `ref.txt` (ɛ/ɔ restored, no punctuation), the same as
  the 18 Dec reffix and speed runs, so only the weights differ.
- **Speed: 1.0 only** (Amos, 18 Dec: the Twi F5 default speed stays 1.0). The speed test
  (`results/phase0_gaps_2026-12-18/f5_twi_speed/results.md`, commit 3bca2c6) found no WER gain at 0.85 (42.2, p = 0.42)
  and a worse WER at 0.70 (45.2, p = 0.0005), so there is no second pass at another speed. The primary comparison is
  paired with the "new ref, speed 1.0" run of `model_backup_b` (WER 41.8 / CER 11.4: same ref, same speed, same
  sentences). Output duration ÷ real duration is still reported (0.688 for that baseline), because F5 sizes the output
  by reference-text bytes.
- **Reported:** corpus WER/CER, by length bucket, against model_backup_b at speed 1.0 with the fixed ref
  (41.8/11.4, the baseline every win criterion uses), with the old-ref result (41.0/11.2) for context only, and
  real speech (35.1/11.4); per-sentence paired differences with a two-sided sign test; word splits/merges
  (`word_splits.py`); RTF and duration ratio; the same 10 listening clips as the earlier runs
  (`SAMPLE_KS`, file names comparable).
- **Win:** paired WER improves by ≥ 2.0 points with sign-test p < 0.05, CER is no worse than +0.3, and splits + merges
  drop by ≥ 25 % (from 190 with the same ref). **Clear win:** WER ≤ 38.0, half the gap to real speech.
  No significant change counts as a null result: the restored text alone does not fix the boundaries in a
  continuation of this length.

## 6. Risks and open questions

Risks:
- **Hours lost to dropping.** If many clips fail the word-for-word rule, the Bible speaker's share shrinks.
  Mitigation: report the counts, and add a markup tier for footnotes later if they turn out not to be read aloud.
- **Short continuation.** A few epochs may not undo 20 epochs of ɛ/ɔ→space. The paired test detects this.
- **Punctuation now in the Bible rows.** The fixed ref.txt has none, and the punctuation changes pauses and text
  length. Held fixed across runs for comparability.
- **Drive quota.** The dataset tar is ≈ 15–20 GB, plus two 5.4 GB `twi_v2` slots. Checked in session 1; if it is
  short, prep moves into the A100 session (≈ +1.5 h ≈ +18 CU, so training shrinks accordingly).
- **A100 rate and availability are unknown,** and an idle Colab session may be cut. Drive backups and periodic
  `colab exec` status pings mitigate this.
- **Another job** may need the single Colab session at the same time.

Open questions only Amos can decide:
1. **ShareAlike on the model:** does a voice trained on CC BY-SA text and audio have to be released under BY-SA?
   Moot while F5 base + NC sources keep it non-commercial, but it matters for any commercial Twi TTS.
2. If `twi_v2` wins, should it become the default Twi voice (`config.tts` / `utils/pipeline.py`), and should
   `twi_v2/ref.txt` carry the verse's punctuation?
3. If the partial run helps but is not finished (WER still falling), is a second 40 CU round approved?
4. Drop rather than keep-stripped for unmatched clips (chosen: drop), and dropping numeral verses (chosen: drop):
   confirm or reverse. Also the `initial` tier (about 5,900 clips whose BibleTTS text lost first letters; kept with
   the eBible verse): confirm, or exclude it by tier in a later run.
