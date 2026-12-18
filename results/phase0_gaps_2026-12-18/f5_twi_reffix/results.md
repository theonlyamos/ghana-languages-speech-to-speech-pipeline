# Twi F5: fixed ref.txt, training-text check, intelligibility rerun (Colab L4, 2026-12-18)

One L4 session (`reffix`, 08:41–09:26 UTC), shared with the codec check in `../codecs/`.
CU balance 986.70 before, 984.77 right after stopping: **1.93 CU** for the whole session (Part A + Part B).

## 1. ref.txt: what it was, what it is now, where the text comes from

| | text (UTF-8, NFC) | bytes |
|---|---|---|
| old (backed up on Drive as `ref.txt.stripped_2026-12-18`) | `fr Israel nyinaa asahene ne asraad m ntuanofo atemmufo amany ne mmusua ntuanofo nyinaa` | 86 |
| new `ref.txt` | `Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa` | 101 |

- **Source of the clip:** the first training source is `folder:data/raw/bibletis/asante_twi` (BibleTTS Asante Twi, OpenSLR 129,
  21,629 clips, 57.67 h; `sources.json`). Its file `asante-twi/train/2CH/2CH_001_Verse_002.txt` holds exactly the old ref.txt
  string; it is the only BibleTTS file that does. ref.wav is 48 kHz, 8.0 s.
- **Source of the correct text:** 2 Chronicles 1:2 in Biblica's *Open Asante Twi Contemporary Bible* (eBible.org `twiasante`,
  `twiasante_vpl.txt`): "Ɔfrɛɛ Israel nyinaa, asahene ne asraadɔm ntuanofoɔ, atemmufoɔ, amanyɛ ne mmusua ntuanofoɔ nyinaa."
  BibleTTS was built from Biblica's open.bible recordings and text. Of the 31,100 verses, this is the only one that maps to the old ref.txt.
- **How BibleTTS stripped the text:** BibleTTS did not just delete ɛ/ɔ: it replaced every non-ASCII character and every
  punctuation mark with a space and collapsed the spaces. That is why the old text has `asraad m` (from `asraadɔm`), not `asraadm`.
  - The brief's check (delete ɛ/ɔ from the recovered text and compare) therefore **fails** at one place: deletion gives `asraadm`,
    the file has `asraad m`.
  - The BibleTTS rule (non-ASCII/punctuation → space, collapse) reproduces the old file **exactly**. The same rule reproduces
    8,951 of the 19,676 BibleTTS verse files that map to an eBible verse exactly. The mismatches I inspected are leftover USFM markup in BibleTTS
    (`nd … nd` around "Awurade", `tc1`/`tcr2` table tags, footnote text), not different wording. Plain ɛ/ɔ deletion matches only 7.
  - I'm confident in the recovery: unique verse hit, character-exact under the corpus-wide rule.
- **Choice made:** the new ref.txt restores ɛ/ɔ/Ɔ only and keeps the verse's punctuation **out**. The BibleTTS training rows have
  no punctuation, and leaving it out keeps the rerun a test of the tone letters alone. `f5_ref_text()` still appends ". ".

## 2. Was the model trained on stripped text?

The `prepare` output (metadata.csv / raw.arrow) is **not on Drive**: `ghana_f5/` holds only `models/tts_f5/twi`. I therefore re-derived
each source's rows from the original data with train_tts_f5.py's own filters (text normalize, Latin-only, `keep`, 1–30 s).
The row counts reproduce `sources.json` exactly (21,629 / 793 / 36,439 / 7,800), so these are the training rows.

| source | rows | rows with no ɛ/ɔ/Ɛ/Ɔ | share | ɛ/ɔ share of characters |
|---|---|---|---|---|
| BibleTTS asante_twi (57.7 h) | 21,629 | 21,629 | **100 %** | 0.0 % |
| waxal_twi (TTS/twi, all splits, 3.0 h) | 793 | 14 | 1.8 % | 7.6 % |
| loud_lounge (64.8 h) | 36,439 | 14,418 | 39.6 % | 3.3 % |
| twi_multispeaker (65.0 h) | 7,800 | 86 | 1.1 % | 8.0 % |
| *eval: WAXAL ASR aka test* | 1,522 | 1 | 0.07 % | 7.8 % |

- **All BibleTTS text is stripped**: every one of its 21,629 rows lacks ɛ/ɔ, along with punctuation and any other non-ASCII
  letters. These rows are 32 % of the training rows and 30 % of training hours (57.7 of 190.5 h). The model learned 57.7 h of Twi with
  ɛ/ɔ replaced by word breaks, which is probably the source of the word-splitting errors seen in the first run.
- Loud Lounge's 40 % is **not** stripping: a random sample of its ɛ/ɔ-free rows (`vm_scripts/ll_sample.py`) is English or
  code-switched speech ("Hit Maker Studio in Accra, thank you so much."). WAXAL and twi_multispeaker match the eval text's density.
- Not retrained, as instructed.

## 3. Intelligibility rerun (same 220 sentences, seed 1, NFE 32, B = 1, model_backup_b.pt, griot-nano-1)

`intelligibility.py` is a copy of `../f5_twi/intelligibility.py` with one change: the checkpoint is pinned to
`model_backup_b.pt`. That file is also the newest on Drive, so the first run loaded it too. All 220 texts are identical (asserted in
`compare_runs.py`). Output: `comparison.md`.

| set | n | old WER | new WER | old CER | new CER | real WER | real CER |
|---|---|---|---|---|---|---|---|
| all | 220 | 41.0 | **41.8** | 11.2 | **11.4** | 35.1 | 11.4 |
| 80–140 chars | 64 | 42.3 | 43.1 | 11.8 | 12.0 | 36.5 | 12.8 |
| ≥ 140 chars | 156 | 40.6 | 41.4 | 11.0 | 11.2 | 34.6 | 11.0 |

| paired, new − old | improved | same | worsened | mean | median |
|---|---|---|---|---|---|
| WER | 88 | 27 | 105 | +0.74 pts | 0.00 |
| CER | 91 | 20 | 109 | +0.18 pts | 0.00 |

Sign test on per-sentence WER: 88 better / 105 worse, p = 0.25. **The fix made no measurable difference** (slightly worse, within noise).

| run | RTF (B = 1) | synth audio | synth / real duration | trailing silence |
|---|---|---|---|---|
| old | 0.203 | 3,317 s | 0.81 | 0.57 s |
| new | 0.205 | 2,833 s | **0.69** | 0.45 s |

- **Side effect:** the new audio is **15 % shorter** (mean new/old duration 0.854). F5 1.2.0 sets output length in proportion to the
  reference text's UTF-8 bytes (`f5_duration_frames`). ɛ/ɔ are 2 bytes each, so the reference text grew from 88 to 103 bytes
  (with the appended ". "), and every output got 88/103 = 0.854 of its old length. The voice now speaks faster than before and
  much faster than the WAXAL speakers (0.69 × their duration). The correct transcript may help, but the faster speech can cancel
  that out, so this run cannot separate the two effects. A follow-up worth trying is the fixed ref.txt with `speed` ≈ 0.85, or a
  character-based duration estimate (`f5_char_duration_frames` already exists). Not run here.
- Listening samples (same file names as the first run, so they can be compared directly), in `out_reffix/intel/samples/`:

| clip | old WER / CER / length | new WER / CER / length | real length |
|---|---|---|---|
| 153_89ch | 69 / 12 / 8.8 s | 81 / 14 / 7.5 s | 15.5 s |
| 211_92ch | 25 / 9 / 8.9 s | 35 / 11 / 7.6 s | 16.6 s |
| 041_158ch | 22 / 7 / 15.9 s | 28 / 8 / 13.6 s | 18.3 s |
| 182_157ch | 53 / 15 / 15.5 s | 53 / 13 / 13.3 s | 20.0 s |
| 096_200ch | 46 / 12 / 19.9 s | 41 / 13 / 17.0 s | 27.6 s |

## 4. Were WAXAL test rows in the training data?

- `waxal_twi` in train_tts_f5.py is **WaxalNLP `twi_tts`** (`data/TTS/twi/`), with **all three splits** used for training
  (train 637 + validation 82 + test 74 = 793 rows after filters). So yes: the TTS config's *test* split was trained on.
- The intelligibility sentences come from a **different config**, WaxalNLP **ASR `aka`** test (`data/ASR/aka/aka-test-00000.parquet`).
  After `compare_asr.normalize`, **none** of the 220 eval texts appears in any TTS/twi split (0/0/0), and no TTS/twi row's
  text appears anywhere in the ASR aka test set (0/0/0). The eval sentences were not seen in training as text.
- Not established: speaker overlap between WAXAL TTS twi and ASR aka. This does not affect TTS intelligibility, because the output voice
  is the BibleTTS reference speaker.

## Files
- `intelligibility.py` (pinned copy), `compare_runs.py` → `comparison.md`
- `out_reffix/intel/{per_sentence.csv, summary.json, samples/}`, `out_reffix/intel.log`
- `out_reffix/bible_check.json` (verse-rule validation), `out_reffix/text_stats.json` (table in §2 and overlap counts),
  `out_reffix/ref.txt.fixed`, `out_reffix/ref.txt.stripped_2026-12-18`
- `vm_scripts/`: inspect_drive.py, bible_check.py, fix_ref.py, text_stats.py, ll_sample.py, queue_intel.sh (run on the VM)
- Not kept: the other 210 synthesized wavs (90 MB). The local disk was full when downloading them, and the VM is gone.
