n paired = 220 (80-140 chars: 64, >=140 chars: 156); seed 1, NFE 32, B 1, griot-nano-1, compare_asr.normalize

- baseline v1 (fixed ref, 1.0): ckpt `model_backup_b.pt`, speed 1.0, GPU NVIDIA L4, ref_text 'Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa'
- v2 (update 62,965): ckpt `model_last.pt`, speed 1.0, GPU NVIDIA A100-SXM4-40GB, ref_text 'Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa'

| run | WER | CER | WER 80-140 | CER 80-140 | WER >=140 | CER >=140 | mean synth/real dur | trailing silence s | RTF (B=1) | synth audio s |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline v1 (fixed ref, 1.0) | 41.8 | 11.4 | 43.1 | 12.0 | 41.4 | 11.2 | 0.688 | 0.45 | 0.205 | 2833 |
| v2 (update 62,965) | 34.0 | 8.7 | 36.2 | 9.4 | 33.4 | 8.4 | 0.688 | 0.52 | 0.098 | 2833 |
| real recordings (ceiling) | 35.1 | 11.4 | 36.5 | 12.8 | 34.6 | 11.0 | 1.000 | | | |

Paired per-sentence sign tests (run - baseline; better = lower; ties dropped; exact two-sided binomial):

| run | vs | metric | better | same | worse | mean diff (pts) | median diff | p |
|---|---|---|---|---|---|---|---|---|
| v2 (update 62,965) | baseline v1 (fixed ref, 1.0) | WER | 160 | 23 | 37 | -7.66 | -7.02 | 1.99e-19 |
| v2 (update 62,965) | baseline v1 (fixed ref, 1.0) | CER | 167 | 20 | 33 | -2.72 | -2.38 | 9.34e-23 |
