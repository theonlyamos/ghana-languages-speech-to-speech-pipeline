# Phase 0 full-duplex checks

Results folder: `/content/drive/MyDrive/ghana_sts/phase0/full`

## ASR (scripts/compare_asr.py, WAXAL Akan test)

| model | lang | clips | WER | CER | rtf | errors |
|---|---|---|---|---|---|---|
| griot-nano-1 | aka | 200.000 | 35.065 | 11.867 | 0.002 | 0.000 |
| mms-1b-all | aka | 200.000 | 56.966 | 19.351 | 0.015 | 0.000 |

## Codecs (encode -> decode, metrics at 16 kHz)

| model | status | n_clips | mean_codebooks | mean_frames_per_sec | mean_len_delta_secs | mean_overlap_ratio | mean_si_snr_db | mean_log_mel_l1 | mean_f0_corr | mean_f0_rmse_cents | mean_f0_vde | mean_pesq_wb | mean_stoi | mean_enc_rtf | mean_dec_rtf | peak_vram_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kyutai/mimi | ok | 20 | 8.000 | 12.522 | 0.000 | 1.000 | 3.935 | 0.705 | 0.919 | 99.743 | 0.132 | 2.025 | 0.810 | 0.002 | 0.002 | 965.200 |
| nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps | ok | 20 | 4.000 | 12.522 | 0.034 | 1.000 | -6.660 | 0.691 | 0.934 | 117.607 | 0.191 | 1.866 | 0.778 | 0.006 | 0.010 | 1517.300 |
| nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps | ok | 20 | 8.000 | 21.548 | 0.014 | 1.000 | 5.409 | 0.516 | 0.936 | 99.032 | 0.128 | 2.643 | 0.877 | 0.008 | 0.012 | 1595.100 |

## 0.6–1.7B LLMs on WAXAL Akan/Twi text (base models + Llama-3.2-1B-Instruct, the F-Actor reference)

bits_per_byte = total NLL (nats) / (UTF-8 bytes x ln 2) over every token (sliding windows); comparable across tokenizers. token_ppl is not. unscored_first_tokens > 0 means the tokenizer has no BOS/EOS, so each text's first token was not scored.

| model | status | tokens_per_word | tokens_per_byte | bits_per_byte | word_ppl | token_ppl | unscored_first_tokens | peak_vram_mb | run_secs |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | ok | 2.371 | 0.445 | 3.173 | 123153.242 | 140.370 | 0 | 6343.700 | 2.327 |
| Qwen/Qwen3-0.6B-Base | ok | 2.371 | 0.445 | 3.370 | 255138.645 | 190.857 | 0 | 4535.100 | 1.862 |
| Qwen/Qwen3-1.7B-Base | ok | 2.371 | 0.445 | 3.195 | 133461.192 | 145.211 | 0 | 6680.400 | 2.581 |
| google/gemma-3-1b-pt | skipped_gated | - | - | - | - | - | - | - | - |
| meta-llama/Llama-3.2-1B-Instruct | skipped_gated | - | - | - | - | - | - | - | - |
| meta-llama/Llama-3.2-1B | skipped_gated | - | - | - | - | - | - | - | - |

## F5-TTS batched throughput

| ckpt_name | fallback | ckpt_loaded | ref_source | batch_size | status | stage | nfe | rtf | audio_hours_per_gpu_hour | cu_per_100h_audio | mean_batch_latency_secs | peak_vram_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twi | False | /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | twi_dir | 1 | ok | sweep | 32 | 0.357 | 2.798 | 97.579 | 1.530 | 808.100 |
| twi | False | /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | twi_dir | 2 | ok | sweep | 32 | 0.403 | 2.482 | 109.987 | 3.449 | 901.300 |
| twi | False | /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | twi_dir | 4 | ok | sweep | 32 | 0.523 | 1.913 | 142.697 | 8.949 | 1090.000 |
| twi | False | /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | twi_dir | 8 | ok | sweep | 32 | 0.633 | 1.581 | 172.724 | 21.663 | 1461.700 |
| twi | False | /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | twi_dir | 16 | ok | sweep | 32 | 0.695 | 1.438 | 189.857 | 47.624 | 2208.800 |

## F5-TTS English reference -> Twi

| ckpt_name | fallback | ckpt_loaded | status | stage | mean_speech_secs_per_char | mean_trailing_silence_secs | bytes_over_chars_duration | run_secs |
|---|---|---|---|---|---|---|---|---|
| twi | False | /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | ok | en_to_twi | 0.113 | 0.016 | 1.097 | 12.485 |

## CosyVoice 3 (isolated venv, English streaming)

| status | stage | device | gpu_name | is_l4 | ttfa_cold_secs | ttfa_warm_mean_secs | rtf | peak_vram_mb | error |
|---|---|---|---|---|---|---|---|---|---|
| ok | done | cuda | NVIDIA L4 | True | 7.703 | 4.938 | 1.151 | 3428.500 | - |

Measured GPU run time 0.07 h, est. 0.19 CU at 2.73 CU/h for codecs, LLMs, F5 and CosyVoice 3 (ASR, model downloads and loading not included).
