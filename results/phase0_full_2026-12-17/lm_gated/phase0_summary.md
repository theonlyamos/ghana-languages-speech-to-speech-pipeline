# Phase 0 full-duplex checks

Results folder: `/content/lm_gated`

## ASR (scripts/compare_asr.py, WAXAL Akan test)

_no results yet_

## Codecs (encode -> decode, metrics at 16 kHz)

_no results yet_

## 0.6–1.7B LLMs on WAXAL Akan/Twi text (base models + Llama-3.2-1B-Instruct, the F-Actor reference)

bits_per_byte = total NLL (nats) / (UTF-8 bytes x ln 2) over every token (sliding windows); comparable across tokenizers. token_ppl is not. unscored_first_tokens > 0 means the tokenizer has no BOS/EOS, so each text's first token was not scored.

| model | status | tokens_per_word | tokens_per_byte | bits_per_byte | word_ppl | token_ppl | unscored_first_tokens | peak_vram_mb | run_secs |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | ok | 2.371 | 0.445 | 3.173 | 123153.242 | 140.370 | 0 | 6343.900 | 2.243 |
| google/gemma-3-1b-pt | ok | 2.171 | 0.407 | 2.899 | 44791.738 | 138.824 | 0 | 7535.600 | 1.996 |
| meta-llama/Llama-3.2-1B-Instruct | ok | 2.739 | 0.514 | 3.121 | 101878.651 | 67.395 | 0 | 5717.600 | 1.924 |
| meta-llama/Llama-3.2-1B | ok | 2.739 | 0.514 | 2.783 | 29164.745 | 42.685 | 0 | 5717.600 | 2.720 |

## F5-TTS batched throughput

_no results yet_

## F5-TTS English reference -> Twi

_no results yet_

## CosyVoice 3 (isolated venv, English streaming)

_no results yet_

Measured GPU run time 0.00 h, est. 0.01 CU at 2.73 CU/h for codecs, LLMs, F5 and CosyVoice 3 (ASR, model downloads and loading not included).
