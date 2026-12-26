# Stage 3 Wave 2 Step 2.2 v3 Design Specification: TBU-Aligned Contextual Tone Tagger

**Status:** Implementation-Ready Design Spec  
**Target Branch / Worktree:** `stage3-wave2-tone` (`.worktrees/stage3-wave2-tone`)  
**Supersedes:** Step 2.2 v1/v2 seq2seq `google/byt5-small` diacritizer (`scripts/wave2_byt5_diacritizer.py`)  
**Primary Artifacts Audited:**
- Local: `scripts/wave2_byt5_diacritizer.py`, `scripts/twi_tone_bootstrap.py`, `scripts/wave2_tone_extractor.py`, `scripts/wave2_toned_tts.py`, `results/stage3_eval_v2/minimal_pairs_40.json`, `results/stage3_voice_round1/eval_sentences_30.json`, `results/stage3_tone_distill/wiktionary_akan_tones.json`
- Google Drive (`wave2_tone/`, `1RNn60mSvXFWj81tWzyG5OzzTqED-gEUI`): `step21_extractor_v2/{prep_stats.json,extract_state.json}`, `byt5/{kill_gate_22_summary.md,cu_ledger.json}`, `byt5_v2/{kill_gate_22_summary.md,train_summary.json,split_manifest.json,minimal_pairs_40_toned.json,cu_ledger.json,logs/train_wave2_byt5.log}`, `tts_oracle_probe/oracle_probe_summary.json`, `tts_cer_diag/{stage_a_cer_diag_summary.json,stage_b_cer_diag_summary.json}`
- HuggingFace Hub (verified empirically via `config.json`, `tokenizer.json`, `sentencepiece.bpe.model`/`spm.model`, `safetensors` metadata, and model cards)

---

## Executive Decision Summary

Step 2.2 v2 (`google/byt5-small` seq2seq) failed Kill-Gate 2.2 (`32.74%` 3-class DER, `25.69%` binary H/L DER, `0/20` minimal pairs, `6.50%` guard intervention, `22.21 CU`) and caused a **`-0.0546`** `2-cl tone_bacc` and **`-0.1625`** `unit_r` drop on downstream Step 2.3 TTS (`checkpoint-1000`) relative to Step 2.1 oracle tones.

**Step 2.2 v3 replaces autoregressive byte-to-byte generation with a TBU-aligned encoder-classifier:**
1. **Backbone:** **`Davlan/afro-xlmr-large-76L`** (560.1M params, explicitly MLM-pretrained on **Twi** across 76 African languages) with **`google/canine-s`** (132.1M, tokenization-free Unicode char encoder) as a fast `~1.0 CU` baseline ablation. Applies an encoder-input `Ɛ -> ɛ` fold (preserving original `untoned_text` verbatim) to eliminate the verified XLM-R `<unk>` bug on capital `Ɛ` (`U+0190`).
2. **Alignment & Head:** Exact character-to-TBU pooling via `find_akan_tbu_positions(text)` + `return_offsets_mapping=True` fused with a multi-scale **Local Character CNN** + within-subword offset embeddings -> **2-layer BiLSTM** -> **Factored Multi-Task Head**: primary binary **`H/L` Partial-Label Linear-Chain CRF** + auxiliary conditional **`P(!H | H)`** head trained only on `conf >= 0.95` TBUs with strict phonological legality masking (`!H` forbidden utterance-initially and after `L`).
3. **Structural Zero-Hallucination:** Output strings are rendered deterministically via `apply_surface_tones(untoned_text, pred_tones)`. Raw and final base-text preservation are **mathematically guaranteed `100.00%`** (`0.00%` guard intervention; Needleman-Wunsch guard retired).
4. **Data & Minimal Pairs:** Per-TBU confidence marginalization in the CRF + continuous reliability weighting, `5×` `waxal_twi` upsampling, optional Stage 2 speaker-disjoint OOF self-distillation, Wiktionary converted from noisy isolated training rows into a 4-dim soft lexical prior, and a **400–600 sentence curated contextual curriculum** (strictly disjoint lemmas & 4-grams verified against `minimal_pairs_40.json` and `eval_sentences_30.json`) mixed at `6–10%` of every mini-batch.
5. **Compute Budget:** **`~6.0–6.8 CU`** core path (single-run cap **`7.5–8.0 CU`** on Colab A100 — a **69–73% reduction** from v2's `22.21 CU`), including an immediate **`~1.0–1.4 CU` E2E TTS parity check** on existing `checkpoint-1000` (60 clips across 2 arms + Eval v2 + CER); optional Stage 2 self-distillation adds `~2.2–2.7 CU` (`~8.5–9.5 CU` full path if triggered).

---

## 1. Step 2.2 v2 Data-Backed Postmortem

### 1.1 Headline Metrics (v1 vs v2 vs Kill-Gate Targets)

| Metric | Step 2.2 v1 (`byt5/`) | Step 2.2 v2 (`byt5_v2/`) | Kill-Gate 2.2 Target | Status |
| --- | ---: | ---: | ---: | :---: |
| Unseen-speaker 3-class DER-tone | `21.95%` (`59,795/272,472`) | **`32.74%`** (`85,262/260,423`) | `<= 15.0%` (`<= 12.0%` stretch) | **FAIL** |
| Binary H/L DER (`!H -> H`) | `21.95%` | **`25.69%`** (`~66,903/260,423`) | `<= 15.0%` | **FAIL** |
| High-conf TBU DER (`conf >= 0.95`) | N/A | **`22.66%`** (`34,182/150,822`) | diagnostic | — |
| Implied Lower-conf DER (`conf < 0.95`) | N/A | **`46.61%`** (`51,080/109,601`) | diagnostic | — |
| `!H` Precision / Recall / F1 | N/A (`0%` `!H` in v1) | **`0.2907` / `0.3752` / `0.3276`** (`gold=22,580`, `pred=29,148`) | diagnostic | — |
| Raw base-text preservation (`ɛ/ɔ` raw) | **`99.93%`** (`99.96%`) | **`93.66%`** (`93.89%`) | `100.00%` (v3 structural) | **REGRESSED** |
| Guarded base-text preservation | `100.00%` | `100.00%` | `100.00%` | PASS |
| Guard intervention rate | **`0.12%`** | **`6.50%`** (**54× worse**) | `0.00%` (v3 structural) | **REGRESSED** |
| Minimal pairs (20 pairs / 40 items) | `0.0%` (`0/20`) / `35.0%` (`14/40`) | **`0.0%` (`0/20`) / `27.5%` (`11/40`)** | `>= 70.0%` (`>= 14/20` pairs) | **FAIL** |
| Colab A100 compute consumed | `30.73 CU` | **`22.21 CU`** (`7,675` steps) | `<= 7.5–8.0 CU` core cap (v3) | **OVERBUDGET** |

> *Note on test count:* `train_summary.json` evaluated `7,927` test utterances filtered at `min_confidence=0.65` (`32.73%` DER, `22.67%` high-conf DER); standalone `eval` (`kill_gate_22_summary.md`) ran at `min_confidence=0.0` on `7,938` utterances (`260,423` TBUs, `32.74%` DER, `22.66%` high-conf DER).

### 1.2 Root-Cause Decomposition

#### Root Cause A — `!H` Acoustic Label Noise (`9.12%` Corpus Share, `+7.05 pp` Pure `H <-> !H` Error)
- In Step 2.1 v2 (`step21_extractor_v2/extract_state.json`), total corpus TBUs = **`1,642,256`** across `54,796` records (`52,030` `new_twi_tts` / `60.00 h`, `2,766` `waxal_twi` / `10.48 h`):
  - `H`: `731,394` (`44.54%`)
  - `L`: `761,116` (`46.35%`)
  - **`!H`: `149,746` (`9.12%`)**
- Collapsing `!H -> H` drops v2 test DER from **`32.74%` to `25.69%`** — meaning **`7.05` percentage points** of total error is pure `H <-> !H` boundary noise.
- On the test set, ByT5 v2 achieved **`!H` F1 = `0.3276`** (`P=0.2907`, `R=0.3752`) while **over-predicting `!H` by `+29.1%`** (`29,148` predicted vs `22,580` gold). On `minimal_pairs_40_toned.json`, `56/524` (`10.7%`) of all predicted TBUs were `!H` and `9/40` items contained spurious `!H` inside the target span (e.g., `Àmá dáꜜ há`, `Mààmé nó páꜜḿ`, `Àbɔ́frá nó kúꜜrà`).
- Why did v2 over-predict `!H`? `train_summary.json` shows `tbu_conf_mask_threshold=0.90` for `H/L` vs a much looser `tbu_conf_mask_threshold_downstep=0.60` for `!H`! Keeping noisy `0.60–0.90` `!H` labels unmasked while masking `0.60–0.90` `H/L` labels skewed the effective `!H` training prior upward and flooded the decoder with acoustic false-positive downsteps.

#### Root Cause B — Seq2Seq ByT5 Overhead & Fragile NFC Byte-Level Masking Bug
- `google/byt5-small` (`299.64M` params, `12` encoder / `4` decoder layers, `d_model=1472`) spends >85% of its generation budget and `22.21 CU` (`7,675` steps) autoregressively copying untoned UTF-8 bytes verbatim, while also having **zero Twi pretraining** (`mC4` omits Twi/Akan).
- **Direct empirical bug in `_find_tbu_diacritic_byte_spans()` (`scripts/wave2_byt5_diacritizer.py:1074-1166`, NFC precomposed masking at `L1153-1160`):** For Unicode NFC targets (`target_style="unicode"`), vowels `a, e, i, o, u` and nasals `n, m` are **precomposed** (`á = 0xC3 0xA1`, `à = 0xC3 0xA0`), fusing base character and tone into a single 2-byte UTF-8 sequence. Masking low-confidence TBUs (`5,881,335 / 19,884,465 = 29.58%` of all diacritic bytes) set `label = -100` on the **entire precomposed vowel**, stripping base-character copy supervision on ~30% of all TBUs while teacher-forcing still conditioned future decoder steps on the noisy bytes!
- **Smoking-gun proof from `logs/train_wave2_byt5.log`:** As training progressed, `raw_base_preservation_rate` **degraded monotonically**:
  - Step `1000`: val DER `40.33%` | `base_raw = 96.9%`
  - Step `2000`: val DER `37.98%` | `base_raw = 94.9%`
  - Step `3000`: val DER `34.89%` | `base_raw = 94.3%`
  - Step `6000`: val DER `33.07%` | `base_raw = 92.9%`
  - Step `7675`: val DER `32.82%` | `base_raw = 93.3%` (test `93.66%`, guard rate `6.50%` vs v1's `99.93%` / `0.12%`!).

#### Root Cause C — Severe Supervision Dilution & Context-Free Lexicon Contradictions (`0/20` Minimal Pairs)
- Effective v2 training set size (`train_summary.json`):
  - Base Step 2.1 train split: `40,732` records (10 speakers)
  - `5×` WAXAL upsampling (`1,938` waxal rows): `+7,752` -> `48,484` rows
  - Wiktionary isolated words (`204 × 3` after `19 × 3 = 57` leakage exclusions): `612` rows (`1.25%`)
  - Grammatical-tone templates: **`13` rows (`0.0265%` of `49,109` train rows; `0.0250%` vs `52,030` `new_twi_tts` rows)**
- **Double failure of isolated Wiktionary supervision:** Auditing `results/stage3_tone_distill/wiktionary_akan_tones.json` (`293` entries / `202` unique orthographies) against `_build_lexicon_training_examples()` reveals:
  1. `19` target words overlapping `minimal_pairs_40.json` were stripped by zero-leakage filtering (`57` rows after `3×` upsample).
  2. Of the `152` remaining unique orthographies (`204` aligned entries), **`31` lemmas are lexically ambiguous** (e.g., `bo -> {H, L}`, `boa -> {L.L, L.H}`, `dua -> {L.L, L.H}`, `dɔ -> {H, L}`, `gye -> {H, L}`, `kasa -> {H.!H, L.L}`, `bɛgyina -> {L.L.H, H.L.H, H.H.L}`). Feeding bare single-word inputs with conflicting targets forces the model to average out tone distinctions rather than use context.
- **Empirical `minimal_pairs_40_toned.json` failure audit (`0/20` pairs, `11/40 = 27.5%` items):**

| Category | Pairs | Pairs Distinct | Pairs Disambiguated | Items Exact | Primary Observed Failure Mode in `byt5_v2` |
| --- | ---: | ---: | ---: | ---: | --- |
| `grammatical_aspect` | 5 | **`0/5` (`0.0%`)** | `0/5` | `3/10` (`30.0%`) | Predicted **identical** verb tones for Habitual (`da biara`) vs Stative (`seesei`) on all 5 verbs (`da`=`!H`, `gyina`=`L.H`, `te`=`L`, `kura`=`!H.L`, `hyɛ`=`H`). |
| `lexical_minimal_pair` | 8 | `2/8` (`25.0%`) | `0/8` | `4/16` (`25.0%`) | Identical predictions on `6/8` pairs (`papa` fan/good both `L.H`, `ba/tɔ/bɔ` all `H`, `kɔkɔɔ` both `L.L.L`, `pam` both `!H.H`); inverted `lex_01` (`papa` good=`L.L`, father=`H.H`). |
| `negation_polarity` | 4 | `4/4` (`100%`) | `0/4` | `3/8` (`37.5%`) | Matched 3/4 affirmative verbs (`kɔɔ`=`L.L`, `di`=`H`, `tɔɔ`=`L.L`), failed **0/4 negative verbs** — never flipped negative stem to Low (`ankɔ`=`!H.L.H`, `nni`=`H.H`, `ɔnkɔ`=`L.L.H`, `antɔ`=`H.!H.H`). |
| `downstep_terracing` | 3 | `3/3` (`100%`) | `0/3` | `1/6` (`16.7%`) | Only `mp_38` (`Ɛdan kɛseɛ`) matched; tagged `Kofi` as `L.H` instead of `H.H` and inserted spurious `!H` on plateaus. |
| **Total** | **20** | **9/20 (`45.0%`)** | **`0/20` (`0.0%`)** | **`11/40` (`27.5%`)** | **11/20 pairs predicted identical tones across contrasting contexts.** |

- Additionally, `_generate_grammatical_tone_examples()` in v2 silently padded/truncated misaligned templates (`len(tones) != len(find_akan_tbu_positions(text))`), shifting tones onto wrong TBUs (e.g., `Mennkɔ fie.` -> `Mèńǹkɔ́` with High `kɔ́`, `Sika dua` -> `Síkà dúáꜜ`).

#### Root Cause D — Step 2.1 v2 Acoustic Noise Floor & Speaker Shift
- Step 2.1 v2 has `mean_utterance_confidence = 0.8685` across `54,796` utterances (`9` `new_twi_tts` ECAPA pseudo-speakers + `4` `waxal_twi` speakers; `new_twi_spk_spk_0009` has only `0.0011 h`).
- On the unseen-speaker test split (`new_twi_spk_spk_0019`, ref F0 `138.54 Hz` + `waxal_twi_spk_2`, ref F0 `264.42 Hz`):
  - **`conf >= 0.95`** (`150,822 / 260,423 = 57.9%` of test TBUs): **`22.66%`** 3-class DER (`34,182` errors).
  - **`conf < 0.95`** (`109,601 / 260,423 = 42.1%` of test TBUs): **`46.61%`** implied 3-class DER (`51,080` errors — **`59.9%` of all errors**!).
- This proves an irreducible acoustic pseudo-label noise floor on low-confidence Step 2.1 TBUs: predicting raw acoustic labels on noisy TBUs is partially predicting F0-tracker / Viterbi jitter rather than linguistic tone.

#### Downstream Impact on Step 2.3 TTS (`tts_oracle_probe/oracle_probe_summary.json`)
- On Eval-30 with Step 2.3 `checkpoint-1000`:
  - **Oracle tones:** `2-cl tone_bacc = 0.7013`, `unit_r = 0.5130`, `frame_r = 0.4144`, `CER = 17.70%`
  - **ByT5 v2 tones:** `2-cl tone_bacc = 0.6466`, `unit_r = 0.3505`, `frame_r = 0.2978`, `CER = 17.52%`
  - **Measured gap:** **`-0.0546` (`-0.055`)** `2-cl tone_bacc`, **`-0.1625` (`-0.163`)** `unit_r` — pushing toned TTS *below* Wave 1 untoned OmniVoice (`tone_bacc = 0.6818`, `unit_r = 0.4004`). Fixing Step 2.2 is the single highest-leverage blocker to unlocking Wave 2 TTS.

---

## 2. Label Formulation: Pure 2-Class `H/L` vs Factored `H/L` + Auxiliary `!H`

### 2.1 Evidence from Step 2.3 `checkpoint-1000` (`tts_cer_diag`)

Existing Step 2.3 `checkpoint-1000` was fine-tuned on `waxal_twi` Unicode-toned prompts containing `ꜜ` (`U+A71C`) on `~9%` of TBUs. Auditing `tts_cer_diag/stage_a_cer_diag_summary.json` (10-clip subset) and `stage_b_cer_diag_summary.json` (full 30-clip Eval-30 + 40 counterfactuals):

| Arm (`checkpoint-1000`) | Eval N | Mean CER | Opening Drops | CF Valid Rate | ΔF0 (st) | Flip Acc | `p`-value | `N<1s` | `2-cl tone_bacc` | `unit_r` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0_baseline_s1000` (with `!H`) | 10 | `25.02%` | `2/10` | `0.300` (`3/10`) | `+0.36` | `0.667` | `0.500` | `6` | — | — |
| `A2_strip_downstep` (`--strip-downstep`) | 10 | `24.38%` | **`4/10`** | **`0.200`** (`2/10`) | `+3.96` | `1.000` | `0.250` | **`13`** | — | — |
| `A4_ref_1sent` (Stage B, with `!H`) | 30 | **`11.41%`** | **`1/30`** | `0.700` (`28/40`) | `+2.36` | `0.714` | `2.6e-4` | `15` | **`0.7245`** | **`0.5120`** |
| `B_combo` (`1-sent ref` + `untoned_dur_floor`) | 30 | `15.51%` | `2/30` | **`0.900`** (`36/40`) | **`+2.97`** | **`0.861`** | `<1e-6` | **`4`** | **`0.7255`** | `0.4974` |

**Key takeaway from `A2_strip_downstep` vs `A0_baseline_s1000`:**
- Blindly stripping `ꜜ` from prompts fed to existing `checkpoint-1000` did **not** fix CER (`24.38%` vs `25.02%`, `-0.64 pp`), while **doubling** opening drops (`2 -> 4`), **more than doubling** `<1s` short-clip truncations (`6 -> 13`), and lowering CF valid rate (`0.300 -> 0.200`) due to prompt-token distribution shift (though the 2 valid CF pairs showed strong `+3.96 st` ΔF0).
- Conversely, training a joint 3-class softmax (`H`, `L`, `!H`) in Step 2.2 hurts primary `H/L` accuracy because `9.12%` noisy acoustic `!H` competes directly against `H` in cross-entropy.

### 2.2 Comparison of Formulations

| Dimension | Option 1: Pure 2-Class `H/L` (`!H -> H`) | Option 2: Factored Multi-Task Head (`H/L` primary + gated `P(!H \| H)` aux) |
| --- | --- | --- |
| Primary `H/L` representation quality | Maximum (zero `!H` gradient noise) | **Identical** (`!H -> H` in primary head; aux head uses `0.15×` grad scale / optional detach) |
| Compatibility with Step 2.3 `checkpoint-1000` | Prompt mismatch (`0%` `ꜜ` vs `~9%` trained); risk of `A2`-style truncation | **100% compatible** via inference toggle `--emit-downstep {off, calibrated}` — A/B testable in `<0.5 CU` |
| Compatibility with future 2-class Step 2.3 retrain | Native | Native (`--emit-downstep off`) |
| `downstep_terracing` minimal pairs (`mp_37`, `mp_39`) | Cannot emit `!H` (`0/1` on `mp_37` `H.H.!H`; note `mp_39` `L.H.L.!H` passes via `enforce_akan_tone_phonology()` fallback in `_match_expected_tone_pattern()`) | Can emit phonologically legal `!H` on associative `H.!H` contexts (`mp_37` `Kofi dan`, plus `mp_39`) |
| Risk of `!H` over-prediction | None | Eliminated via `conf >= 0.95` aux mask + calibrated threshold `theta_ds` + hard phonological legality mask |

### 2.3 Recommendation

**Adopt Option 2 — Factored Multi-Task Head (`H/L` Primary + Gated Auxiliary `P(!H | H)`):**
1. **Primary task (`y_hl ∈ {0: L, 1: H}`):** Maps Step 2.1 `{"H", "!H"} -> 1`, `{"L"} -> 0`. Every training update focuses purely on the linguistically fundamental Akan `H` vs `L` contrast.
2. **Auxiliary conditional task (`y_ds ∈ {0: H, 1: !H}`):** Trained with masked binary cross-entropy **strictly on TBUs satisfying all three conditions**:
   - `gold_tone[m] in {"H", "!H"}`
   - `m > 0 and gold_tone[m - 1] in {"H", "!H"}` (phonologically legal downstep position — never initial, never after `L`)
   - `tbu_confidence[m] >= 0.95` (or curated downstep template with `conf == 1.0`)
   - Auxiliary loss weight $\lambda_{\text{ds}} = 0.25$ with `0.15×` gradient scaling into the shared BiLSTM/encoder so `!H` noise cannot degrade `H/L` accuracy.
3. **Inference-time decoding & `--emit-downstep` toggle:**
   - First decode optimal binary sequence $\hat{y}^{\text{HL}} \in \{L, H\}^M$ via CRF Viterbi.
   - If `--emit-downstep off`: emit $\hat{y}^{\text{HL}}$ directly (pure 2-class `H/L`).
   - If `--emit-downstep calibrated` (default for existing `checkpoint-1000`): promote $\hat{y}_m = \text{H} \to \text{!H}$ iff $m > 0$, $\hat{y}_{m-1} \in \{\text{H}, \text{!H}\}$, and $P(\text{!H} \mid \text{H}, m) \ge \theta_{\text{ds}}$, where $\theta_{\text{ds}} \in [0.40, 0.85]$ is tuned on `val` to maximize `!H` F1 while bounding predicted `!H` rate to `<= 8.5%` (preventing v2's `10.7%` / `+29%` over-prediction).

---

## 3. Architecture Specification: TBU-Aligned Encoder-Classifier

### 3.1 Empirically Verified Backbone Comparison

Every entry below was verified directly against HuggingFace Hub (`config.json`, `tokenizer.json`, `sentencepiece.bpe.model`/`spm.model`, `safetensors` API, and model cards) on 2026-12-26.

| Rank | Backbone (HF ID) | Params | Layers / Hidden | Twi/Akan Pretraining | Empirical `ɛ`/`Ɛ`/`ɔ`/`Ɔ` Vocab Support | Byte Fallback | Est. A100 VRAM (`bf16`, B=32) | Rel. Speed vs ByT5-v2 | Verdict |
| :---: | --- | ---: | :---: | :---: | --- | :---: | ---: | ---: | --- |
| **1** | **`Davlan/afro-xlmr-large-76L`** | **560.1M** | 24L / 1024H | **YES (`twi` in 76 African langs)** | `ɛ`(✓), `ɔ`(✓), `Ɔ`(✓), **`Ɛ` missing (`<unk>`)** — fixed with 1-char encoder fold `Ɛ->ɛ` | `No` | ~7.8 GB | **~6× faster** | **PRIMARY** |
| **2** | **`google/canine-s`** | **132.1M** | 12L / 768H (4× char downsample) | No (104 Wiki langs) | **All 4 native (0% `<unk>`, Unicode codepoint hashing)**; 1:1 char alignment | N/A (char) | ~3.2 GB | **~14× faster** | **FAST ABLATION** |
| **3** | `Davlan/afro-xlmr-base` | 278.3M | 12L / 768H | No (17+2 langs: `yo`/`ig`/`ha` transfer) | `ɛ`(✓), `ɔ`(✓), `Ɔ`(✓), **`Ɛ` missing (`<unk>`)** — fixed with `Ɛ->ɛ` fold | `No` | ~4.4 GB | **~11× faster** | Optional mid-size ablation |
| **4** | `Davlan/afro-xlmr-large` | 560.1M | 24L / 1024H | No (17+2 langs; **no Twi**) | `ɛ`(✓), `ɔ`(✓), `Ɔ`(✓), **`Ɛ` missing (`<unk>`)** | `No` | ~7.8 GB | ~6× faster | Strictly dominated by `-76L` |
| **5** | `microsoft/mdeberta-v3-base` | 277.8M (85.1M body) | 12L / 768H | No/negligible (CC100) | **All 4 native** (`ɛ`,`Ɛ`,`ɔ`,`Ɔ` + Twi pieces `yɛ`,`bɛ`,`wɔ`,`kɔ`) | `Yes` (`35:1`) | ~5.0 GB | ~9× faster | Strong non-Twi fallback |
| **6** | `google/byt5-small` (encoder-only) | 217.7M | 12L / 1472H | No (mC4 omits Twi) | **All 4 native** (UTF-8 bytes, 2 bytes each, 0% `<unk>`) | Native byte | ~8.5 GB | ~2.5× faster | Slow (4× seq len, wide `d=1472`), no Twi |
| **7** | `castorini/afriberta_large` | 125.0M | 10L / 768H (6 heads) | No (11 African langs) | **All 4 missing from vocab** (falls back to 2 raw `<0x..>` byte tokens per vowel) | `Yes` (`35:1`) | ~3.0 GB | ~12× faster | **Reject** (fragmented Twi vowels + no Twi) |

> **Critical Empirical Finding on `Ɛ` (`U+0190`) in XLM-R / AfroXLMR:**
> All three AfroXLMR checkpoints share XLM-R's 250,002-token Unigram vocabulary with `byte_fallback=None`. While `ɛ` (`U+025B`), `ɔ` (`U+0254`), and `Ɔ` (`U+0186`) are exact vocabulary entries, capital **`Ɛ` (`U+0190`) is absent and maps silently to `<unk>` (ID `3`)** — corrupting sentence-initial Twi words like `Ɛdan`, `Ɛha`, `Ɛhyɛn`, `Ɛbi`, `Ɛnneɛma` (which occur in `eval_sentences_30.json` and `minimal_pairs_40.json` `mp_38`).
>
> **Exact Fix (zero offset shift, zero untrained embedding row):** Before passing text to the AfroXLMR tokenizer, construct `encoder_text = untoned_text.replace("Ɛ", "ɛ")`. Because `len("Ɛ") == len("ɛ") == 1`, every character index and `offset_mapping` span remains **bit-for-bit identical** to `untoned_text`; the Local Character CNN still sees original `untoned_text` (preserving capitalization signal!), and `apply_surface_tones()` always renders onto the untouched original `untoned_text`. Unit test `test_zero_unk_on_twi_orthography` asserts `unk_token_id not in input_ids` across `eval_sentences_30.json`, `minimal_pairs_40.json`, and all Akan vowel/nasal test strings.

### 3.2 Exact Character-to-TBU Pooling Mathematics

Let $x = (x_0, \dots, x_{L-1})$ be the NFC-normalized untoned Akan string of length $L$, and let
$$\mathcal{P}(x) = [c_0, c_1, \dots, c_{M-1}] = \text{find\_akan\_tbu\_positions}(x)$$
be the exact ordered character indices of all $M$ Akan TBUs (vowels `aAeEɛƐiIoOɔƆuU` + syllabic/coda nasals `mMnN` not preceding a vowel or `ny/nw`+vowel onset).

**The Subword Collision Problem:** Subword tokenizers frequently merge multiple TBUs into a single token (e.g., `"papa"` $\to$ single token spanning `[0, 4)` with TBUs at $c_0=1, c_1=3$; `"adwuma"` $\to$ `[0, 6)` with TBUs at $0, 3, 5$; `"kwan"` $\to$ `[0, 4)` with vowel `a` at $2$ and coda nasal `n` at $3$). Naively copying $h_{s(m)}$ gives identical encoder representations to distinct TBUs inside the same subword.

**Solution — Contextual Subword + Local Character-CNN + Subword-Offset Fusion:**

1. **Contextual Subword Extraction (`AfroXLMR` / `mDeBERTa` / `CANINE`):**
   - Tokenize `encoder_text` with fast tokenizer (`return_offsets_mapping=True`, `add_special_tokens=True`, `truncation=True`, `max_length=512` for XLM-R/mDeBERTa; `max_length=2048` for `google/canine-s`), yielding hidden states $H \in \mathbb{R}^{S \times D_{\text{enc}}}$ (weighted scalar mix of the top 4 transformer layers: $H = \sum_{\ell=L-3}^{L} \alpha_\ell H^{(\ell)}$, $\alpha = \text{softmax}(w)$ — standard in sequence tagging to retain both lexical-morphological and syntactic features) and character spans $[(a_s, b_s)]_{s=0}^{S-1}$.
   - For each TBU $m \in \{0, \dots, M-1\}$ at char index $c_m$, find covering token set $\mathcal{S}(m) = \{s : a_s \le c_m < b_s \text{ and } b_s > a_s\}$.
   - **Empty Covering Set Guard ($|\mathcal{S}(m)| = 0$) & Long-Input Chunking:** If an utterance exceeds `max_length` (possible on long multi-sentence paragraphs), run overlapping sliding-window encoding (stride `384` tokens for XLM-R / `1536` chars for CANINE, assigning each TBU to the window where it is furthest from window edges). As a defensive final guard against tokenizer edge cases, if $|\mathcal{S}(m)| = 0$, map $m$ to the nearest non-special token $s^* = \arg\min_s |c_m - \frac{a_s + b_s}{2}|$ so every TBU always has a valid vector and `apply_surface_tones(..., strict=True)` always receives exactly $M$ tones.
   - Compute subword vector:
     $$\bar{h}_m = \frac{1}{|\mathcal{S}(m)|} \sum_{s \in \mathcal{S}(m)} H_s \in \mathbb{R}^{D_{\text{enc}}}$$
     (For `google/canine-s`, $\mathcal{S}(m) = \{c_m + 1\}$ directly at character resolution; for `byt5-small` encoder-only, $\mathcal{S}(m)$ spans the 1–2 UTF-8 byte indices of $x_{c_m}$.)
   - Project to compact encoder space: $\tilde{h}_m = \text{GELU}(W_{\text{enc}} \bar{h}_m + b_{\text{enc}}) \in \mathbb{R}^{256}$.

2. **Multi-Scale Local Character CNN (Full-Sentence Character Resolution):**
   - Map each character of original `untoned_text` $x$ to a fixed Twi-aware character vocabulary (`ASCII + ɛƐɔƆ + <pad> + <unk>`, size `~128`, embedding dim $d_c = 64$): $E \in \mathbb{R}^{L \times 64}$.
   - Apply 3 parallel depthwise-separable / standard 1D convolutions with `padding="same"` and kernels $k \in \{3, 5, 7\}$ (64 channels each), concatenate, apply `GELU + LayerNorm + Dropout(0.1)`:
     $$G = \text{LayerNorm}\Big(\text{GELU}\big([\text{Conv1D}_{k=3}(E); \text{Conv1D}_{k=5}(E); \text{Conv1D}_{k=7}(E)]\big)\Big) \in \mathbb{R}^{L \times 192}$$
   - Gather exact TBU character representations: $g_m = G_{c_m} \in \mathbb{R}^{192}$.
   - *Why this works:* Even when `"papa"` is a single subword, $g_0$ sees local window `"_pa"` (word-initial syllable) while $g_1$ sees `"apa_"` (word-final syllable); in `"kwan"`, `a` sees `"kwan"` while coda `n` sees `"an_"`; in `"ɔnkɔ"`, the syllabic nasal `n` sees `"ɔnk"` (distinct from onset `n` in `"no"`).

3. **Within-Subword Relative Offset Embeddings ($\phi_{\text{sub}} \in \mathbb{R}^{48}$):**
   - Let $s_0 = \min \mathcal{S}(m)$ be the covering subword, $k_m \in \{0, \dots, K_{s_0}-1\}$ be the TBU's 0-based ordinal among all TBUs inside subword $s_0$, and $K_{s_0} \ge 1$ be the count of TBUs in $s_0$.
   - **Leading-Whitespace Span Normalization:** SentencePiece tokens starting with `▁` often include the preceding space in `offset_mapping` for non-initial words (`encoder_text[a_{s_0}] == " "`), shifting raw `c_m - a_{s_0}` by `+1` relative to utterance-initial words. Define the stripped token start $a'_{s_0} = a_{s_0} + 1$ while $a'_{s_0} < c_m$ and `encoder_text[a'_{s_0}]` is whitespace (typically 0 or 1 char), ensuring identical relative offsets across initial and non-initial words:
     $$\phi_{\text{sub}}(m) = \big[\text{Emb}_{\text{char\_off}}(\min(c_m - a'_{s_0}, 15));\; \text{Emb}_{\text{ord}}(\min(k_m, 7));\; \text{Emb}_{\text{cnt}}(\min(K_{s_0} - 1, 7))\big] \in \mathbb{R}^{16+16+16=48}$$
     with table sizes `Emb_char_off: (16, 16)`, `Emb_ord: (8, 16)`, and `Emb_cnt: (8, 16)` (mapping $K_{s_0} \in \{1..8+\} \mapsto \{0..7\}$, zero out-of-bounds risk).

4. **Linguistic / Positional Micro-Features ($u_m \in \mathbb{R}^{16}$ + optional 4-dim Wiktionary prior):**
   - Deterministic per-TBU vector (`12` binary/continuous features projected to `16` dims via Linear+GELU):
     `[is_vowel, is_syllabic_nasal, is_coda_nasal, is_open_vowel_eps_openo, is_geminate_first, is_geminate_second, is_word_initial_tbu, is_word_final_tbu, is_utt_initial, is_utt_final, norm_tbu_pos_in_word, norm_tbu_pos_in_utt]`.
   - Optional 4-dim Wiktionary soft prior `w_m = [in_wikt, p_H, p_L, is_ambiguous]` (Section 5.4), trained with `50%` feature dropout so the model never over-relies on dictionary lookup.

5. **TBU Tensor Construction:**
   $$z_m = \text{LayerNorm}\big(\text{Dropout}([\tilde{h}_m;\; g_m;\; \phi_{\text{sub}}(m);\; u_m;\; (w_m)])\big) \in \mathbb{R}^{D_{\text{tbu}}}$$
   with $D_{\text{tbu}} = 256 + 192 + 48 + 16 = 512$ (`516` with Wiktionary prior). Batched across utterances with TBU padding mask `tbu_mask: BoolTensor[B, T_max]`, yielding $Z \in \mathbb{R}^{B \times T_{\text{tbu}} \times D_{\text{tbu}}}$.

### 3.3 Sequence Head: 2-Layer BiLSTM + Partial-Label Linear-Chain CRF + Factored `!H` Head

```
untoned_text (B)
  ├─► [Ɛ->ɛ fold] ─► AfroXLMR-large-76L (top-4 layer mix) ─► offset gather ─► Linear(1024→256)
  ├─► [orig text] ─► CharEmb(64) ─► MultiScale Conv1D(k=3,5,7 → 192) ─► gather at c_m
  ├─► Within-Subword Offset Embeddings (48) + TBU Linguistic Features (16) [+ Wikt prior (4)]
  └─► Concat + LayerNorm → Z (B, T_tbu, 512)
        └─► 2-Layer Packed BiLSTM (hidden=256×2=512, dropout=0.2) → O (B, T_tbu, 512)
              ├─► Primary Head: Linear(512→2) → 2-State Partial-Label Linear-Chain CRF → ŷ_HL ∈ {L, H}^M
              └─► Aux !H Head: [grad_scale(0.15)(O_m); grad_scale(0.15)(O_{m-1}); sg(p_H_{m-1})]
                               → MLP(1025→128→1) → σ → P(!H | H, m)
                               → Phonological Mask (m>0 & ŷ_{m-1} ∈ {H,!H}) + θ_ds → ŷ ∈ {L, H, !H}^M
                                    └─► apply_surface_tones(untoned_text, ŷ)  [100.00% base preserved]
```

- **Why BiLSTM in TBU space?** Akan tone sandhi (high-tone spreading across word boundaries, regressive assimilation, downstep terracing, phrase-final lowering) operates directly on the TBU tier, ignoring intervening consonants. A 2-layer BiLSTM over $Z$ sees adjacent TBUs at stride 1 regardless of consonant cluster length (`ntw`, `hy`, `kyw`).
- **Why Partial-Label Linear-Chain CRF (pure PyTorch, zero extra pip packages)?**
  - Standard CRFs require every token in a sequence to have an observed label; dropping low-confidence TBUs breaks sandhi adjacency $(m-1, m+1)$.
  - In a **Partial-Label CRF**, each TBU $m$ has an allowed label set $\mathcal{A}_m \subseteq \{0, 1\}$:
    - $\mathcal{A}_m = \{y_m^{\text{gold}}\}$ if `tbu_conf[m] >= tau_mask` (observed),
    - $\mathcal{A}_m = \{0, 1\}$ if `tbu_conf[m] < tau_mask` (unobserved / marginalized).
  - **Exact Normalized Partial-CRF Loss:** Let $M_{\text{obs}} = \sum_{m=0}^{M-1} \mathbb{1}(|\mathcal{A}_m| = 1)$ be the observed TBU count for an utterance. Normalize per utterance by `M_obs.clamp(min=1)` and clamp the difference to `min=0.0` (so an utterance where every TBU has `c_m < tau_mask` — i.e., `M_obs == 0`, where numerator equals denominator identically — contributes `0.0` rather than numerical noise):
    $$\mathcal{L}_{\text{pCRF}}(Z, y, \mathcal{A}) = \frac{\text{clamp}\!\left(\log \sum_{y' \in \{0,1\}^M} \exp\big(s(Z, y')\big) - \log \sum_{y' \in \prod_{m=0}^{M-1} \mathcal{A}_m} \exp\big(s(Z, y')\big),\; \min=0.0\right)}{\max(M_{\text{obs}}, 1)}$$
    Batch loss averages over utterances with $M_{\text{obs}} > 0$ (returning `0.0` if none exist), matching the per-TBU scale of $\mathcal{L}_{\text{weighted-CE}}$ cleanly (`~50` lines of fp32-safe pure PyTorch, $O(4M)$).
  - **Explicit Tensor Edge-Case Guards (`M == 0`, `M == 1`, Aux `!H` Head):**
    - **`M == 0` TBUs** (e.g., pure digits/punctuation): filter `M == 0` records out during dataset loading for training; at inference, short-circuit `if len(tbu_positions) == 0: return untoned_text` (`tbu_tones = []`); inside `forward()`, guard empty `tbu_mask` so `pack_padded_sequence` is never called with length `0`.
    - **`M == 1` & Aux `!H` Left-Shift Definition:** Define `p_H = softmax(emit_hl, dim=-1)[..., 1]` (per-TBU primary emission probability of `H`). Construct left-shifted inputs `O_prev` and `p_H_prev` for all $M \ge 1$ by prepending zeros at $m = 0$ (`O_prev[:, 0] = 0`, `O_prev[:, 1:] = O[:, :-1]`; `p_H_prev[:, 0] = 0.0`, `p_H_prev[:, 1:] = p_H[:, :-1].detach()`), feeding `[grad_scale(0.15)(O), grad_scale(0.15)(O_prev), p_H_prev.unsqueeze(-1)]` into `MLP(1025 -> 128 -> 1)`.
    - **Aux `!H` Zero-Mask Guard:** Compute masked `!H` BCE strictly as:
      $$\mathcal{L}_{\text{ds}} = \frac{\sum_{b,m} \text{BCE}(\hat{z}_{b,m}^{\text{ds}}, y_{b,m}^{\text{ds}}) \cdot \mathbb{1}_{\text{ds}}(b, m)}{\max\!\left(\sum_{b,m} \mathbb{1}_{\text{ds}}(b, m),\; 1.0\right)}$$
      (short-circuiting to `0.0` when `ds_mask.sum() == 0` so batches with zero legal post-`H` `conf >= 0.95` TBUs never produce `0/0 = NaN`).
  - A `--no-crf` CLI ablation flag replaces the CRF with per-TBU confidence-weighted BCE/CE so we can directly verify CRF gain on Akan tone transitions.

### 3.4 Structural `100.00%` Base-Text Preservation

Because the model predicts **only** a discrete tone vector $\hat{y} \in \{\text{L}, \text{H}, \text{!H}\}^M$ of exact length $M = |\mathcal{P}(x)|$ and renders outputs exclusively via `apply_surface_tones(untoned_text, pred_tones, style=..., strict=True)` (imported from `scripts/twi_tone_bootstrap.py`), the invariant
$$\text{strip\_surface\_tones}(\text{apply\_surface\_tones}(x, \hat{y})) \equiv \text{NFC}(x)$$
holds **identically for 100.00% of inputs**. All `ɛ`/`Ɛ`/`ɔ`/`Ɔ`, casing, spaces, numbers, loanwords, and punctuation are untouchable; the `6.50%` Needleman-Wunsch guard intervention from v2 drops to **`0.00%` permanently**.

---

## 4. Noise-Robust Training & Self-Distillation

### 4.1 Stage 1: Per-TBU Confidence Masking & Reliability Weighting

Using Step 2.1 v2's per-TBU confidence vector `tbu_confidences` (aligned 1:1 with `tbu_tones`):

1. **Per-TBU Confidence Masking (Partial-CRF / CE):**
   - Primary `H/L` threshold: **`tau_mask = 0.88`** (ablatable over `{0.85, 0.90}`; masks the noisiest ~25–30% of TBUs where acoustic DER is `>45%`, without harming base-text preservation because base text is never generated!).
   - Auxiliary `!H` threshold: **`tau_mask_ds = 0.95`** (strictly stricter than v2's `0.60`, eliminating low-confidence acoustic `!H` false positives).
   - Utterance-level `min_confidence = 0.65` retains `54,723 / 54,796` records (`99.87%`).
2. **Continuous Per-TBU Loss Weighting & Asymmetric Noise Regularization:**
   - For observed TBUs (`c_m >= tau_mask`), scale emission gradient / per-TBU CE weight by:
     $$w_m = \text{clip}\!\left(w_{\min} + (1 - w_{\min}) \cdot \frac{c_m - \tau_{\text{mask}}}{1 - \tau_{\text{mask}}},\; w_{\min},\; 1.0\right), \quad w_{\min} = 0.40$$
   - Apply **label smoothing $\epsilon = 0.05$** (or symmetric cross-entropy $\alpha \text{CE} + \beta \text{RCE}$ with $\beta = 0.1$) on `new_twi_tts` utterances to prevent memorization of remaining Step 2.1 pseudo-label errors, while using **exact hard labels ($\epsilon = 0.0$, $w_m = 1.0$)** on clean curated contextual minimal-pair/grammatical examples!
   - When using Partial-CRF, combine $\mathcal{L}_{\text{primary}} = \mathcal{L}_{\text{pCRF}} + 0.3 \cdot \mathcal{L}_{\text{weighted-CE}}$ (both terms are per-TBU normalized, so their gradient scales match; the emission CE carries exact per-TBU weights $w_m$ and label smoothing $\epsilon$, giving both CRF transition modeling and fine-grained per-TBU noise weighting!).
3. **`waxal_twi` Domain Upsampling (`10.48 h`, `1,938` Train Rows):**
   - Use a `WeightedRandomSampler` / stratified epoch builder giving `waxal_twi` a **`5×`** multiplier (`9,690` effective rows vs `38,794` `new_twi_tts` rows $\approx 20\%$ of acoustic corpus batches), strictly train-only (identical speaker-disjoint split to v2: `train=10` speakers, `val=1` speaker `new_twi_spk_spk_0005`, `test=2` speakers `new_twi_spk_spk_0019` + `waxal_twi_spk_2`).
   - Also compute and log `waxal_twi_spk_2` and `new_twi_spk_spk_0019` DER **separately** so clean studio Asante performance isn't masked by `new_twi_tts` pseudo-speaker noise.
4. **Differential Learning Rates & Optimization:**
   - `AfroXLMR-large-76L` backbone: `lr = 2e-5`, `weight_decay = 0.01`, cosine schedule with `6%` warmup, `bf16` autocast (`fp32` CRF + loss), `max_grad_norm = 1.0`.
   - New task modules (`CharCNN + OffsetEmb + BiLSTM + CRF + !H head`): `lr = 3e-4` (`15×` backbone LR) for rapid convergence in 4–5 epochs (`batch_size = 32`).
   - Optional 200-step frozen-backbone warmup (head-only) to prevent noisy early gradients from perturbing Twi MLM representations.

### 4.2 Stage 2 (Conditional): Out-of-Fold Self-Distillation / Low-Confidence Denoising

Run Stage 2 **only if** Stage 1 unseen-speaker 2-class H/L DER lands in `(13.0%, 19.0%]` (if Stage 1 already clears `<= 13.0%`, skip Stage 2 and save `~2.2–2.7 CU`).

- **Leakage-Safe Protocol (Speaker-Disjoint 2-Fold OOF Teacher):**
  1. Partition the 10 training speakers into 2 balanced speaker-disjoint folds (5 speakers each, balanced across `waxal_twi` and `new_twi_tts`). Alternatively, for a faster single-pass variant, use the Stage 1 checkpoint's **EMA teacher** (`decay=0.999`) with MC-dropout agreement (3 stochastic forward passes) and evaluate early stopping strictly on untouched `val` speaker `new_twi_spk_spk_0005`.
  2. For every training TBU $m$ with original Step 2.1 confidence `c_m < 0.88` (which was masked out in Stage 1):
     - Compute teacher posterior $q_m = P_{\text{teacher}}(H \mid x, m)$.
     - If $\max(q_m, 1 - q_m) \ge 0.90$ (high-confidence linguistic consensus), assign soft distillation target $\tilde{y}_m = q_m$ (temperature $T = 1.5$) with weight $w_m^{\text{distill}} = 0.5 \cdot (2\max(q_m, 1-q_m) - 1)$.
     - **CRF vs Soft-Target Compatibility:** Because `PartialLinearChainCRF` accepts discrete allowed sets $\mathcal{A}_m \subseteq \{0, 1\}$, continuous soft targets $\tilde{y}_m = q_m$ supervise **only the emission head** via temperature-scaled KL / soft-BCE inside $\mathcal{L}_{\text{weighted-CE}}$ while keeping `c_m < 0.88` TBUs **marginalized** ($\mathcal{A}_m = \{0, 1\}$) in $\mathcal{L}_{\text{pCRF}}$ (default, preserving full uncertainty calibration). An optional `--distill-hard-crf` flag promotes ultra-high-consensus teacher predictions ($\max(q_m, 1 - q_m) \ge 0.95$) into discrete CRF sets $\mathcal{A}_m = \{\mathbb{1}(q_m \ge 0.5)\}$.
     - Leave all `c_m >= 0.95` acoustic TBUs and all curated contextual examples 100% unchanged (ground-truth anchor prevents model collapse / confirmation bias).
  3. Fine-tune for 3 epochs from Stage 1 (or fresh init from `afro-xlmr-large-76L` with denoised targets) with `lr = 1e-5` backbone / `1e-4` head.

---

## 5. Minimal-Pair & Grammatical-Tone Strategy (`0/20 -> >= 70%`, 100% Zero Leakage)

### 5.1 Root Fix: Stratified Mini-Batch Mixing (`6–10%` of Every Gradient Step)

In v2, `13` grammatical templates represented `0.0265%` of training rows (less than 1 example every `120` gradient steps). In v3:
- Build a curated, linguistically verified **Asante Twi Contextual Tone Curriculum** of **`400–600` sentences** (`~200–300` contrasting minimal pairs) stored as a deterministic versioned builder in `scripts/wave2_tone_tagger.py` (or `results/stage3_tone_distill/contextual_tone_curriculum_v3.json`).
- **Stratified Mini-Batch Mixing:** Every training batch of size `B = 32` is composed of:
  - `29–30` acoustic corpus utterances (`~80%` `new_twi_tts`, `~20%` `waxal_twi` via `5×` upsampling), AND
  - **`2–3` curated contextual utterances (`6.25%–9.38%` of every step — ~`300×` higher gradient share than v2)**, sampled **as matched contrast pairs** so both members of a minimal pair appear in the same batch!
- **Optional Pairwise Contrast Margin Loss (Per-Pair Index Alignment):** Because contrasting sentences in a minimal pair often have different prefix lengths or TBU counts, each curated pair record stores explicit aligned target TBU index pairs `contrast_tbu_pairs: list[tuple[int, int]]` (`(k_a, k_b)`). For each aligned pair $(k_a, k_b)$ where $y_{k_a}^{(a)} \neq y_{k_b}^{(b)}$ (mapping `H -> +1, L -> -1`), let $s_k = \text{emit}_{k, H} - \text{emit}_{k, L}$ and add:
  $$\mathcal{L}_{\text{pair}} = \lambda_{\text{pair}} \cdot \max\!\Big(0,\; \delta - \big(s_{k_a}^{(a)} - s_{k_b}^{(b)}\big) \cdot \text{sign}\big(y_{k_a}^{(a)} - y_{k_b}^{(b)}\big)\Big), \quad \delta = 2.0,\; \lambda_{\text{pair}} = 0.2$$
  directly penalizing the v2 failure mode where `11/20` pairs collapsed to identical tones.

### 5.2 Concrete Disjoint Training Recipe Across All 4 `minimal_pairs_40.json` Phenomena

All target lemmas, phrases, and carrier frames from `minimal_pairs_40.json` are **strictly banned** from synthetic curated templates. Rather than relying on a hardcoded static list, `verify_zero_leakage_strict()` **dynamically tokenizes every `target_word` entry** in `results/stage3_eval_v2/minimal_pairs_40.json` (currently **27 unique normalized tokens**: `{ankɔ, antɔ, ba, borɔdeɛ, bɔ, bɛtɔ, da, dan, di, gyina, hyɛ, kofi, kura, kɔkɔɔ, kɔɔ, kɛseɛ, nni, pam, papa, pɛ, sika, te, tɔ, tɔɔ, ɔhene, ɔnkɔ, ɛdan}`) and enforces `0` overlap against all synthetic target tokens:
- **Banned carrier phrases:** `{da biara, anɔpa biara, anwummerɛ biara, Kwasida biara, seesei, seesei ara, wɔ dan no mu, wɔ mfonini yi mu, kwan no so, kwan no ano, bepɔ no so}`

| Category | Target Share of Curated Set | Strictly Disjoint Akan Vocabulary & Carrier Frames (Verified 0 Overlap vs All 27 MP Target Tokens & Eval-30) |
| --- | :---: | --- |
| **1. `lexical_minimal_pair`** | `~160` sentences (`80` pairs) | Disjoint Dolphyne (1988) / Wiktionary minimal pairs in natural contrasting syntactic frames (verb vs noun, modifier vs subject, transitive vs intransitive): `dɔ̀` (clear farm) vs `dɔ́` (love); `hù` (see) vs `hú` (blow); `bù` (break) vs `bú` (count/respect); `kà` (bite/remain) vs `ká` (speak/drive); `sò` (carry on head) vs `só` (be large); `kwàǹ` (road) vs `kwáǹ` (soup); `ǹsà` (hand) vs `ǹsá` (drink); `àbà` (seed) vs `àbá` (has come); `pàtá` (appease) vs `pátá` (shed); `dàà` (never) vs `dáá` (always); `kòrò` (town) vs `kóró` (one); `gyè` (receive) vs `gyé` (rescue/shout); `bòà` (gather) vs `bòá` (help); `dùà` (plant) vs `dùá` (tree). **Additionally**, mine existing Step 2.1 `train`-split sentences containing high-conf (`>= 0.95`) natural contexts of polysemous words (verified zero 4-gram overlap with eval). |
| **2. `grammatical_aspect`** | `~140` sentences (`70` pairs) | Paired **Habitual (`H` / `L.H`) vs Stative (`L` / `L.L`)** on strictly disjoint posture/state/holding verbs: `tena` (sit/dwell), `butu` (lie face down), `sɛn` (hang), `bata` (lean), `kata` (cover), `kɔtɔ` (squat), `soa` (carry on head), `sɔ` (hold/grip), `gu` (lie scattered), `ta` (perch), `twa` (surround), `hyia` (meet/surround). Habitual temporal cues: `nnawɔtwe biara`, `bosome biara`, `Dwowda biara`, `bere biara`, `mmerɛ pii`; Stative locative/present cues: `mprempren`, `saa bere yi`, `wɔ abɔnten hɔ`, `wɔ dua no ase`, `wɔ pono no so`, `wɔ asɔre mu`. |
| **3. `negation_polarity`** | `~120` sentences (`60` pairs) | Three sub-patterns on strictly disjoint verbs whose nasal prefixes are verified TBU-bearing under `find_akan_tbu_positions()` (`fa`/`amfa`/`mmfa`/`ɔmfa`, `nom`/`annom`/`nnom`/`ɔnnom`, `twa`/`antwa`/`ntwa`/`ɔntwa`, `ka`/`anka`/`nka`/`ɔnka`, `sua`/`ansua`/`nsua`, `soa`/`ansoa`, `didi`/`annidi`, `bisa`/`ammisa`, `kenkan`/`ankenkan`, `sere`/`ansere`, `kyerɛ`/`ankyerɛ`, `pra`/`ampra` — intentionally excluding `nyɛ`/`anyɛ`/`ɔnyɛ` because `find_akan_tbu_positions()` treats `ny + vowel` as an onset digraph with no nasal TBU): (a) Affirmative Past `V̀V̀` vs Negative Past `áń-V̀` (aligned to exact TBU count, e.g., `amfa` = 3 TBUs `['a','m','a']` $\to$ `[H, H, L]`, `annom` = 4 TBUs `['a','n','o','m']` $\to$ `[H, H, L, L]`); (b) Affirmative Habitual `V́` `[H]` vs Negative Habitual `ń-/ḿ-V̀` (`nka` = 2 TBUs `[H, L]`, `ntwa` = 2 TBUs `[H, L]`, `mmfa` = 3 TBUs `[H, H, L]`, explicitly teaching high-tone homorganic nasal + stem tone flip to Low!); (c) Optative/Subjunctive `Ma ɔ̀ǹ-V́` `[L, L, H]` vs Negative `ɔ̀ń-V̀` `[L, H, L]` (`ɔmfa`, `ɔntwa`, `ɔnka`, `ɔnnom`). |
| **4. `downstep_terracing`** | `~80` sentences (`40` pairs) | (a) Associative possessive non-automatic downstep `H.!H` from deleted noun prefix (`Yaa man`, `Yaw kwan`, `Abena dua`, `Kwabena fie`, `Ɔsɔfo pɔn`, `Adwoa tadeɛ`, `Kwaku nsuo`, `Maame kɛntɛn`) paired with overt-prefix `L.H` controls (`Aban tenten`, `Ɔman kronkron`, `Atadeɛ foforɔ`, `Adaka tuntum`, `Ɛkwan tenten` — zero token overlap with `mp_38` `Ɛdan kɛseɛ`); (b) Alternating `H-L-H-L-H` downdrift phrases paired with `H-H-H` high-plateau controls using disjoint nouns/verbs. |

**Programmatic Alignment Gate on Every Curated Example:** Every single curated sentence MUST pass `len(tones) == len(find_akan_tbu_positions(text))` (`strict=True`) AND `enforce_akan_tone_phonology(tones)[1] == 0` (zero repairs needed) — preventing v2's silent pad/truncate tone-shift bugs.

### 5.3 Automated Multi-Layer Zero-Leakage Filter (Hard Pre-Training Gate)

Before training step `0`, `scripts/wave2_tone_tagger.py` runs `verify_zero_leakage_strict()` and writes `leakage_audit.json` (aborting training if any check fails):
1. **Exact Normalized Sentence Check:** Zero overlap (tone-stripped, NFC, lowercased, punctuation-stripped) between all training sources (Step 2.1 `train`, curated curriculum) and `{results/stage3_eval_v2/minimal_pairs_40.json, results/stage3_voice_round1/eval_sentences_30.json, scripts/synth_exclude/twi_tts_eval_220.tsv, val split, test split}`.
2. **Word 4-Gram Overlap Check:** Reject/fail if ANY curated curriculum sentence shares ANY normalized word 4-gram (or `>= 25`-char clause) with `minimal_pairs_40.json` or `eval_sentences_30.json`.
3. **Dynamic Target-Token Disjointness Check:** Dynamically tokenize all `target_word` entries from `minimal_pairs_40.json` (all 27 unique tokens) and assert `0` overlap against every synthetic curated pair's target tokens and control phrases.
4. **Speaker Disjointness Check:** Reuse `verify_speaker_disjoint_splits()` asserting `speaker_overlaps == {}` across `train` / `val` / `test`.

### 5.4 Wiktionary Soft Lexical Prior (Replaces Context-Free Training Rows)

Instead of injecting `612` isolated single-word Wiktionary rows into training (which created contradictory supervision on 31 ambiguous lemmas in v2), build a deterministic lookup table from `results/stage3_tone_distill/wiktionary_akan_tones.json` (excluding `minimal_pairs_40.json` `target_word`s when `--strict-lexicon-exclude` is enabled) emitting a 4-dim per-TBU feature vector:
$$w_m = \big[\mathbb{1}(\text{word} \in \text{Wikt}),\; p_H(\text{word}, k_{\text{word}}),\; p_L(\text{word}, k_{\text{word}}),\; \mathbb{1}(|\text{melodies}(\text{word})| > 1)\big] \in [0, 1]^4$$
- When a word is **unambiguous** in Wiktionary (e.g. `abɔfra -> L.L.H`), $w_m$ supplies a clean lexical anchor (`is_ambiguous = 0`).
- When a word is **ambiguous** (e.g. `boa -> {L.L, L.H}`), $p_H = 0.5, p_L = 0.5, \text{is\_ambiguous} = 1.0$, explicitly signaling the BiLSTM/Transformer to resolve the tone from sentence context!
- Trained with `50%` feature dropout (`w_m <- 0`) and tested as a clean ablation (`--use-wiktionary-prior` ON vs OFF).

---

## 6. Kill-Gate 2.2 v3 & Immediate E2E TTS Parity Gate

### 6.1 Kill-Gate 2.2 v3 Thresholds

Evaluated on the exact same speaker-disjoint `test` split as v2 (`new_twi_spk_spk_0019` + `waxal_twi_spk_2`, `7,938` utterances / `260,423` TBUs) + `results/stage3_eval_v2/minimal_pairs_40.json`:

| Gate | Metric | Step 2.2 v2 (Baseline) | Step 2.2 v3 PASS Target | Stretch Target |
| --- | --- | ---: | ---: | ---: |
| **G1 (Primary DER)** | Unseen-speaker **2-class H/L DER** (`all test TBUs`) | `25.69%` | **`<= 15.0%`** | `<= 12.0%` |
| **G1b (Clean DER)** | Unseen-speaker 2-class H/L DER (`conf >= 0.95` TBUs) | `~18–20%` (`22.66%` 3-cl) | **`<= 10.0%`** | `<= 8.0%` |
| **G1c (3-class diag)** | Unseen-speaker 3-class DER (`--emit-downstep calibrated`) + `!H` F1 | `32.74%` / F1 `0.3276` | `<= 20.0%` / F1 `>= 0.50` | `<= 16.0%` / F1 `>= 0.60` |
| **G2 (Orthography)** | Raw & final base-text preservation (`ɛ/Ɛ/ɔ/Ɔ` exact) | `93.66%` raw / `6.50%` guard | **`100.00%` raw / `0.00%` guard** | Structural invariant |
| **G3 (Minimal Pairs)** | `minimal_pairs_40.json` pair disambiguation (20 pairs) | `0.0%` (`0/20`) | **`>= 70.0%` (`>= 14/20`)** | `>= 85.0%` (`>= 17/20`) |
| **G4 (Zero Leakage)** | Speaker overlap + exact eval + curated 4-gram / lemma overlap | Speaker clean | **`0` across all 4 layers** | Hard CI assert |

> **Kill-Gate 2.2 v3 Evaluator Contract (`compute_tone_tagger_metrics_v3` & `evaluate_kill_gate_22_v3`):**
> Because `compute_syllable_der_tone()` (`scripts/wave2_byt5_diacritizer.py:1546`) does **not** compute `binary_hl_der_high_conf` or per-speaker 2-class H/L DER, and `evaluate_kill_gate_22()` (`L1958`) gates `der_pass` on 3-class `der_tone <= 0.15` while omitting `mp_pass` from `overall_kill_gate_22_pass`, `scripts/wave2_tone_tagger.py` implements two thin v3 wrappers:
> 1. `compute_tone_tagger_metrics_v3(gold_records, predictions)`: calls `compute_syllable_der_tone()` for full backward-compatible 3-class/base-preservation stats and augments it with `binary_hl_der_high_conf` (`conf >= 0.95` TBUs), `binary_hl_der_low_conf` (`conf < 0.95` TBUs), and per-speaker 2-class H/L DER (`waxal_twi_spk_2` vs `new_twi_spk_spk_0019`).
> 2. `evaluate_kill_gate_22_v3(...)`: reuses `evaluate_minimal_pairs()` and enforces `overall_kill_gate_22_v3_pass = bool(g1_hl_der_pass and g2_base_pres_pass and g3_mp_pass and g4_zero_leakage_pass)` (explicitly requiring **both** `minimal_pairs_pass` and 4-layer `zero_leakage_pass` alongside `binary_hl_der <= 0.15` and `100.00%` raw/final base preservation), plus `format_kill_gate_summary_v3_md()`.

### 6.2 Immediate `~1.0–1.4 CU` End-to-End TTS Parity Gate (Existing `checkpoint-1000`)

Before spending any CU retraining Step 2.3 TTS, run an immediate E2E parity check on existing `tts_oracle_probe/checkpoints/checkpoint-1000` using `eval_sentences_30.json` with **`--production-defaults`** (`short_floor_only` duration mode + 1-sentence `waxal_s4_twi_968` reference WAV/text — combining Stage B `A4_ref_1sent`'s `11.41%` long-clip CER with `B_combo`'s `0.900` CF valid / `0.861` flip acc on short prompts):

1. **Diacritize Eval-30** (`~5 s` on A100) in two inference modes:
   - **Arm V3-2CL:** `--emit-downstep off` (pure 2-class `H/L` — tests whether clean `H/L` without `ꜜ` works under `short_floor_only` + `1-sent ref`)
   - **Arm V3-CAL:** `--emit-downstep calibrated` (factored `H/L` + calibrated `!H` — matches `checkpoint-1000`'s training distribution)
2. **Synthesize Eval-30 (`30` clips × 2 arms)** via `scripts/wave2_toned_tts.py synth-eval30` and score with `stage3_eval_v2.py` (`2-cl tone_bacc`, `unit_r`, `frame_r`) + Whisper Twi CER.
3. **E2E Parity Pass Criteria (Closing the `-0.055` `tone_bacc` & `-0.163` `unit_r` Gap vs Oracle):**

| E2E Metric (Eval-30, `checkpoint-1000`) | Wave 1 Untoned SFT | Step 2.2 v2 (ByT5) | Step 2.1 Oracle (`oracle_probe` / Stage B `A4`) | **Step 2.2 v3 Parity PASS** | Stretch |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2-cl tone_bacc` | `0.6818` | `0.6466` (`-0.055` gap) | `0.7013` / `0.7245` | **`>= 0.690`** (`>= 80%` gap closed) | `>= 0.705` |
| `unit_r` | `0.4004` | `0.3505` (`-0.163` gap) | `0.5130` / `0.5120` | **`>= 0.450`** (`>= 60%` gap closed) | `>= 0.485` |
| Mean CER (`--production-defaults`) | `9.27%` | `17.52%` (pre-fix) | `17.70%` / `11.41%` (`A4`) | **`<= 12.5%`** | `<= 11.5%` |
| Opening drops | — | — | `1/30` (`A4`) | **`<= 2/30`** | `<= 1/30` |

> **Decision Rule:** If **V3-CAL** or **V3-2CL** passes E2E Parity on existing `checkpoint-1000`, Wave 2 immediately achieves end-to-end untoned-text -> toned-speech parity without even retraining Step 2.3; the winning mode also dictates whether Step 2.3 full-scale training uses 2-class `H/L` or calibrated `!H`.

---

## 7. Module Blueprint & Colab A100 CU Budget

### 7.1 Exact Files to Build Next

No existing `.py` files need breaking changes. Reuse `scripts/wave2_byt5_diacritizer.py` and `scripts/twi_tone_bootstrap.py` utilities directly via import:

| File | Responsibility | Reused Primitives |
| --- | --- | --- |
| **`scripts/wave2_tone_tagger.py`** | Core Step 2.2 v3 engine: `TBUAlignmentTokenizer` (with `Ɛ -> ɛ` encoder fold, `▁` leading-whitespace span stripping, sliding-window long-input chunking & zero-`<unk>` check), `CharToTBUPooler` (top-4 layer mix + offset gather + multi-scale `CharCNN` + within-subword offset embeddings + optional Wiktionary prior), `AkanToneTaggerModel` (2-layer packed BiLSTM + per-TBU normalized pure-PyTorch `PartialLinearChainCRF` + factored `DownstepAuxHead` with `M=0`/`M=1`/zero-mask guards + `--no-crf` ablation), curated 400–600 sentence contextual curriculum + `verify_zero_leakage_strict()` (dynamic 27-token + 4-gram audit), `compute_tone_tagger_metrics_v3()` + `evaluate_kill_gate_22_v3()` + `format_kill_gate_summary_v3_md()`, Stage 1 noise-robust trainer + Stage 2 OOF self-distillation, threshold calibrator (`theta_ds`), CLI subcommands: `train`, `eval`, `infer`, `distill`, `audit-leakage`, `smoke-test`. | From `twi_tone_bootstrap.py`: `find_akan_tbu_positions`, `apply_surface_tones`, `strip_surface_tones`, `TONE_STATES`, `AKAN_VOWELS`, `AKAN_NASALS`. From `wave2_byt5_diacritizer.py`: `enforce_akan_tone_phonology` (`L555-569`), `load_step21_jsonl`, `assign_speaker_disjoint_splits`, `verify_speaker_disjoint_splits`, `compute_syllable_der_tone`, `evaluate_minimal_pairs`, `ProjectionResult`, `write_json_atomic`, `write_jsonl_atomic`, `backup_dir_rotating_tar`, `restore_latest_backup_tar`, `read_cu_ledger_total`. |
| **`tests/test_wave2_tone_tagger.py`** | Fast CPU-only pytest suite (`<15s`): (1) `Ɛ -> ɛ` fold preserves exact char offsets & zero `<unk>` on `eval_sentences_30`/`minimal_pairs_40` (including `▁` leading-space offset consistency); (2) multi-TBU subword pooling produces distinct vectors for `papa`, `adwuma`, `kwan`, `nnipa` plus `M=0`/`M=1`/empty-span guards; (3) normalized `PartialLinearChainCRF` matches brute-force exact partition & marginalization on synthetic sequences with masked TBUs to `<1e-5` and returns `0.0` when `M_obs=0`; (4) phonological `!H` legality mask forbids initial/post-`L` `!H` and guards `ds_mask.sum()==0` (zero NaN); (5) `100.00%` structural base-text preservation on adversarial Twi/loanword/punctuation strings; (6) every curated curriculum item passes strict TBU alignment + dynamic 27-token / 4-gram zero-leakage check; (7) `evaluate_kill_gate_22_v3()` gates on 2-cl H/L DER + `mp_pass` + `zero_leakage_pass`; (8) checkpoint save/resume continuity + tiny offline encoder `smoke-test` (`train -> eval -> infer`). | Uses offline tiny mock encoder (`d=64`, 2 layers) — zero HF download required for CI. |
| **`stage3_wave2_step22_v3_tagger_colab.ipynb`** | Crash-safe, CU-capped Colab A100 notebook saving to `/content/drive/MyDrive/ghana_sts/tts_stage3/wave2_tone/tone_tagger_v3` with isolated `cu_ledger.json`, 30-min rotating backups, and 8 clean cells: (1) env/repo setup + empirical `ɛ/Ɛ/ɔ/Ɔ` tokenizer check; (2) Step 2.1 v2 data load + 4-layer zero-leakage audit; (3) fast `google/canine-s` baseline ablation; (4) primary `Davlan/afro-xlmr-large-76L` Stage 1 training (with `--no-crf` gated to a separate run or 2-epoch mini-ablation to stay within the single-run CU cap); (5) `theta_ds` val calibration + full Kill-Gate 2.2 v3 evaluation; (6) conditional Stage 2 self-distillation (auto-skipped if Stage 1 2-cl DER `<= 13.0%`; resumable in a follow-up session if approaching cap); (7) immediate `~1.0–1.4 CU` E2E TTS parity check on `checkpoint-1000` (`V3-2CL` vs `V3-CAL`); (8) summary dashboard & Drive artifact verification. | Mirrors `stage3_wave2_step22_byt5_colab.ipynb` & `stage3_wave2_step23_cer_diag_colab.ipynb` conventions. |

### 7.2 Colab A100 (40GB, `9.6 CU/hr`) Compute Budget

Effective train epoch size: `40,732` base + `7,752` WAXAL (`5×`) + `~3,800` curated contextual batches (`~7.3%`) $\approx$ **`52,300` rows/epoch** (`1,635` steps at `B=32`, dynamic padding, `bf16`, average XLM-R length ~45 tokens — **~4× shorter than ByT5 bytes and zero autoregressive decoder**).

| Phase | Model / Task | Est. A100 Wall Time | Est. CU (`9.6 CU/hr`) | Notes |
| --- | --- | ---: | ---: | --- |
| 0. Setup & Audits | Repo checkout, HF download, tokenizer & 4-layer leakage audit | `~4 min` | `0.64 CU` | Verifies `0` `<unk>` and `0` eval leakage before training |
| 1. Fast Ablation | `google/canine-s` (132M, `B=64`, 5 epochs + Kill-Gate v3) | `~6–8 min` | `0.96–1.28 CU` | Native char-level baseline; validates CharCNN/CRF pipeline |
| 2. Primary Stage 1 | `Davlan/afro-xlmr-large-76L` (560M + BiLSTM + CRF, `B=32`, `bf16`, 5 epochs) | `~18–25 min` | `2.88–4.00 CU` | `~3.6–5.0 min/epoch` incl. CRF forward + val checks; `--no-crf` ablation gated to separate run or 2-epoch mini-ablation (`~1.2 CU`) |
| 3. Kill-Gate 2.2 v3 | Full unseen-speaker test (`7,938` utts) + `minimal_pairs_40` + `theta_ds` cal | `~2–3 min` | `0.32–0.48 CU` | Single forward pass (~25× faster than ByT5 autoregressive eval) |
| 4. E2E TTS Parity | Re-diacritize Eval-30 + synth `checkpoint-1000` (`60` clips: `V3-2CL` & `V3-CAL`) + Eval v2 + Whisper CER | `~6–9 min` | `0.96–1.44 CU` | Immediate proof of closing `-0.055` `tone_bacc` / `-0.163` `unit_r` gap |
| **Core Path Total** | **Phases 0–4 (Single-Run Cap = `7.5–8.0 CU`)** | **`~37–46 min`** | **`~6.0–6.8 CU`** | **69–73% cheaper than Step 2.2 v2 (`22.21 CU`); safely under `8.0 CU` cap** |
| 5. Optional Stage 2 | Speaker-disjoint / EMA self-distillation (relabel `2 min` + 3 epochs `11–13 min` + eval `2 min`) | `~14–17 min` | `2.24–2.72 CU` | Triggered only if Stage 1 unseen 2-cl DER $\in (13\%, 19\%]$; run in follow-up session if needed |
| **Full Path Total** | **Phases 0–5 (Combined Cap = `10.0 CU`)** | **`~51–63 min`** | **`~8.5–9.5 CU`** | **57–62% cheaper than Step 2.2 v2 (`22.21 CU`)** |
