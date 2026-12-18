# Phase 0 LM on WAXAL Akan/Twi text: six models

300 texts, 53,218 UTF-8 bytes, 9,985 words, seed 0, L4, bf16, torch 2.14.1+cu130, transformers 5.24.1. Qwen rows from the full run (17 Dec); Llama/Gemma from the gated run (18 Dec), same script (fc9d324) and settings. Last row is the Qwen2.5-1.5B repeat check.

| model | run | params | prefix | tok/word | tok/byte | bits/byte | word_ppl | token_ppl | unscored first | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|
| meta-llama/Llama-3.2-1B | lm_gated_2026-12-18 | 1235814400 | bos | 2.739 | 0.514 | 2.783 | 29,164.7 | 42.685 | 0 | 5,717.6 |
| google/gemma-3-1b-pt | lm_gated_2026-12-18 | 999885952 | bos | 2.171 | 0.407 | 2.899 | 44,791.7 | 138.824 | 0 | 7,535.6 |
| meta-llama/Llama-3.2-1B-Instruct | lm_gated_2026-12-18 | 1235814400 | bos | 2.739 | 0.514 | 3.121 | 101,878.7 | 67.395 | 0 | 5,717.6 |
| Qwen/Qwen2.5-1.5B | full_2026-12-17 | 1543714304 | eos | 2.371 | 0.445 | 3.173 | 123,153.2 | 140.370 | 0 | 6,343.7 |
| Qwen/Qwen3-1.7B-Base | full_2026-12-17 | 1720574976 | eos | 2.371 | 0.445 | 3.195 | 133,461.2 | 145.211 | 0 | 6,680.4 |
| Qwen/Qwen3-0.6B-Base | full_2026-12-17 | 596049920 | eos | 2.371 | 0.445 | 3.370 | 255,138.6 | 190.857 | 0 | 4,535.1 |
| Qwen/Qwen2.5-1.5B | lm_gated_2026-12-18 | 1543714304 | eos | 2.371 | 0.445 | 3.173 | 123,153.2 | 140.370 | 0 | 6,343.9 |
