# Phase 0 full-duplex checks

Results folder: `/content/phase0_out/quick`

## ASR (scripts/compare_asr.py, WAXAL Akan test)

| model | lang | clips | WER | CER | rtf | errors |
|---|---|---|---|---|---|---|
| griot-nano-1 | aka | 20.000 | 31.318 | 10.491 | 0.002 | 0.000 |
| mms-1b-all | aka | 20.000 | 55.659 | 18.367 | 0.015 | 0.000 |

## Codecs (encode -> decode, metrics at 16 kHz)

| model | status | n_clips | mean_codebooks | mean_frames_per_sec | mean_len_delta_secs | mean_overlap_ratio | mean_si_snr_db | mean_log_mel_l1 | mean_f0_corr | mean_f0_rmse_cents | mean_f0_vde | mean_pesq_wb | mean_stoi | mean_enc_rtf | mean_dec_rtf | peak_vram_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kyutai/mimi | ok | 5 | 8.000 | 12.528 | 0.000 | 1.000 | 4.232 | 0.707 | 0.951 | 93.251 | 0.117 | 2.015 | 0.815 | 0.002 | 0.002 | 934.600 |
| nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps | ok | 5 | 4.000 | 12.528 | 0.044 | 1.000 | -7.698 | 0.691 | 0.849 | 189.439 | 0.159 | 1.869 | 0.797 | 0.006 | 0.010 | 1662.000 |
| nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps | ok | 5 | 8.000 | 21.558 | 0.025 | 1.000 | 5.989 | 0.520 | 0.941 | 92.245 | 0.094 | 2.666 | 0.890 | 0.008 | 0.012 | 1595.100 |

## 0.6–1.7B LLMs on WAXAL Akan/Twi text (base models + Llama-3.2-1B-Instruct, the F-Actor reference)

bits_per_byte = total NLL (nats) / (UTF-8 bytes x ln 2) over every token (sliding windows); comparable across tokenizers. token_ppl is not. unscored_first_tokens > 0 means the tokenizer has no BOS/EOS, so each text's first token was not scored.

| model | status | tokens_per_word | tokens_per_byte | bits_per_byte | word_ppl | token_ppl | unscored_first_tokens | peak_vram_mb | run_secs |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | ok | 2.367 | 0.446 | 3.144 | 106704.178 | 133.098 | 0 | 5927.600 | 0.449 |
| Qwen/Qwen3-0.6B-Base | ok | 2.367 | 0.446 | 3.335 | 215684.404 | 179.180 | 0 | 4119.200 | 0.757 |
| Qwen/Qwen3-1.7B-Base | ok | 2.367 | 0.446 | 3.171 | 117824.214 | 138.790 | 0 | 6264.600 | 0.522 |
| google/gemma-3-1b-pt | skipped_gated | - | - | - | - | - | - | - | - |
| meta-llama/Llama-3.2-1B-Instruct | skipped_gated | - | - | - | - | - | - | - | - |
| meta-llama/Llama-3.2-1B | skipped_gated | - | - | - | - | - | - | - | - |

## F5-TTS batched throughput

| ckpt_name | fallback | ckpt_loaded | ref_source | batch_size | status | stage | nfe | rtf | audio_hours_per_gpu_hour | cu_per_100h_audio | mean_batch_latency_secs | peak_vram_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretrained | True | pretrained:F5TTS_v1_Base | bundled_en_fallback | 1 | ok | sweep | 32 | 0.259 | 3.854 | 50.331 | 1.275 | 779.400 |
| pretrained | True | pretrained:F5TTS_v1_Base | bundled_en_fallback | 2 | ok | sweep | 32 | 0.276 | 3.626 | 53.503 | 2.711 | 843.100 |
| pretrained | True | pretrained:F5TTS_v1_Base | bundled_en_fallback | 4 | ok | sweep | 32 | 0.327 | 3.061 | 63.372 | 6.422 | 973.900 |

## F5-TTS English reference -> Twi

| ckpt_name | fallback | ckpt_loaded | status | stage | mean_speech_secs_per_char | mean_trailing_silence_secs | bytes_over_chars_duration | run_secs |
|---|---|---|---|---|---|---|---|---|
| pretrained | True | pretrained:F5TTS_v1_Base | ok | en_to_twi | 0.121 | 0.000 | 1.159 | 3.738 |

## CosyVoice 3 (isolated venv, English streaming)

| status | stage | device | gpu_name | is_l4 | ttfa_cold_secs | ttfa_warm_mean_secs | rtf | peak_vram_mb | error |
|---|---|---|---|---|---|---|---|---|---|
| ok | done | cuda | NVIDIA L4 | True | 7.241 | 3.870 | 1.568 | 3425.700 | - |

Measured GPU run time 0.01 h, est. 0.02 CU at 1.94 CU/h for codecs, LLMs, F5 and CosyVoice 3 (ASR, model downloads and loading not included).
