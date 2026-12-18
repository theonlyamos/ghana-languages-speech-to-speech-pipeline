n paired = 220 (80-140 chars: 64, >=140 chars: 156); seed 1, NFE 32, B 1, griot-nano-1, compare_asr.normalize

- old ref (stripped), 1.0: ckpt `model_backup_b.pt`, speed 1.0, GPU NVIDIA L4, ref_text 'fr Israel nyinaa asahene ne asraad m ntuanofo atemmufo amany ne mmusua ntuanofo nyinaa'
- new ref, 1.0: ckpt `model_backup_b.pt`, speed 1.0, GPU NVIDIA L4, ref_text 'Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa'
- new ref, 0.85: ckpt `model_backup_b.pt`, speed 0.85, GPU NVIDIA L4, ref_text 'Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa'
- new ref, 0.70: ckpt `model_backup_b.pt`, speed 0.7, GPU NVIDIA L4, ref_text 'Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa'

| run | WER | CER | WER 80-140 | CER 80-140 | WER >=140 | CER >=140 | mean synth/real dur | trailing silence s | RTF (B=1) | synth audio s |
|---|---|---|---|---|---|---|---|---|---|---|
| old ref (stripped), 1.0 | 41.0 | 11.2 | 42.3 | 11.8 | 40.6 | 11.0 | 0.806 | 0.57 | 0.203 | 3317 |
| new ref, 1.0 | 41.8 | 11.4 | 43.1 | 12.0 | 41.4 | 11.2 | 0.688 | 0.45 | 0.205 | 2833 |
| new ref, 0.85 | 42.2 | 11.6 | 45.0 | 12.7 | 41.3 | 11.2 | 0.810 | 0.61 | 0.195 | 3334 |
| new ref, 0.70 | 45.2 | 12.5 | 46.4 | 13.0 | 44.8 | 12.3 | 0.984 | 1.02 | 0.190 | 4049 |
| real recordings (ceiling) | 35.1 | 11.4 | 36.5 | 12.8 | 34.6 | 11.0 | 1.000 | | | |

Paired per-sentence sign tests (run - baseline; better = lower; ties dropped; exact two-sided binomial):

| run | vs | metric | better | same | worse | mean diff (pts) | median diff | p |
|---|---|---|---|---|---|---|---|---|
| new ref, 0.85 | new ref, 1.0 | WER | 88 | 32 | 100 | +0.61 | +0.00 | 0.422 |
| new ref, 0.85 | new ref, 1.0 | CER | 97 | 23 | 100 | +0.29 | +0.00 | 0.887 |
| new ref, 0.70 | new ref, 1.0 | WER | 74 | 22 | 124 | +3.30 | +3.33 | 0.000467 |
| new ref, 0.70 | new ref, 1.0 | CER | 89 | 16 | 115 | +1.06 | +0.56 | 0.0798 |
| new ref, 1.0 | old ref (stripped), 1.0 | WER | 88 | 27 | 105 | +0.74 | +0.00 | 0.249 |
| new ref, 1.0 | old ref (stripped), 1.0 | CER | 91 | 20 | 109 | +0.18 | +0.00 | 0.229 |
| new ref, 0.85 | old ref (stripped), 1.0 | WER | 83 | 35 | 102 | +1.35 | +0.00 | 0.186 |
| new ref, 0.85 | old ref (stripped), 1.0 | CER | 79 | 35 | 106 | +0.48 | +0.00 | 0.0556 |
| new ref, 0.70 | old ref (stripped), 1.0 | WER | 69 | 26 | 125 | +4.04 | +3.57 | 7.06e-05 |
| new ref, 0.70 | old ref (stripped), 1.0 | CER | 81 | 16 | 123 | +1.25 | +0.73 | 0.00399 |
