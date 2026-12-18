# CosyVoice 3 streaming: L4 results (2026-12-18)

Fun-CosyVoice3-0.5B-2512, CosyVoice commit 06becc8. The English reference is F5's basic_ref_en.wav (no Drive needed). There are 5 sentences: one cold call, then a warm pass over all 5. Raw data is in `l4/<tag>/results.json` and `run.log`.

| GPU | tag | settings | TTFA cold | TTFA warm mean / max | gapless start warm mean / max | RTF (warm) | chunks (cold, warm×5) | peak VRAM alloc / reserved |
|---|---|---|---|---|---|---|---|---|
| L4 | legacy | fp32, hop grows (old behaviour), no speaker cache | 6.28 s | 4.88 / 5.90 s | 4.88 / 5.90 s | 0.895 | 3,1,1,1,1,1 | 3.43 / 3.70 GB |
| L4 | base | hop reset + speaker cache | 3.79 s | 1.97 / 1.99 s | 2.43 / 2.95 s | 1.000 | 3,3,3,3,3,3 | 3.43 / 3.72 GB |
| L4 | trt | + `--load-trt` (engine build 69 s, at load time) | 2.33 s | 1.76 / 1.77 s | 2.02 / 2.54 s | 0.907 | 3,3,3,3,3,3 | 2.16 / 3.62 GB |
| L4 | vllm_trt | + `--load-vllm --load-trt` (torch 2.8, vLLM 0.11.0) | 1.16 s | **0.90 / 0.91 s** | **0.90 / 0.91 s** | **0.412** | 3,3,3,4,3,4 | 5.17 / 7.24 GB |
| A100 | – | not run: allocation refused with HTTP 503 (no capacity) at 07:17 UTC | – | – | – | – | – | – |

Verdict: **real time on L4 with vLLM + TensorRT**. It runs at RTF 0.41, warm TTFA 0.90 s, and playback never stalls once started. Without vLLM the L4 is only borderline (RTF 0.9–1.0), because the language model (LLM) generates speech tokens at about 25 tokens/s, the same rate real-time playback needs.

CU: 990.21 → 989.30 (0.91 CU, one L4 session from 06:53 to 07:14 UTC). A100 CU/h was not measured.

Caveats:
- With vLLM, warm sentences 2 and 4 produced longer audio (8.3 s and 8.9 s, against 5.8 s and 6.7 s without vLLM). vLLM samples differently, so there may be extra silence or babble. Listen to the WAVs before relying on this setting. The WAVs stayed on the VM and in the local scratch folder; they are not in the repo.
- `run_bench.sh setup_b` originally excluded `lightning`, which is needed. This is now fixed.
