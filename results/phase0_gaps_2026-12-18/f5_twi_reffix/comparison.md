ref_text old: 'fr Israel nyinaa asahene ne asraad m ntuanofo atemmufo amany ne mmusua ntuanofo nyinaa'
ref_text new: 'Ɔfrɛɛ Israel nyinaa asahene ne asraadɔm ntuanofoɔ atemmufoɔ amanyɛ ne mmusua ntuanofoɔ nyinaa'

ckpt old /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt | new /content/drive/MyDrive/ghana_f5/models/tts_f5/twi/model_backup_b.pt; n paired = 220; seed 1, NFE 32, B 1

| set | n | old WER | new WER | old CER | new CER | real WER | real CER |
|---|---|---|---|---|---|---|---|
| all | 220 | 41.0 | 41.8 | 11.2 | 11.4 | 35.1 | 11.4 |
| 80-140 chars | 64 | 42.3 | 43.1 | 11.8 | 12.0 | 36.5 | 12.8 |
| >=140 chars | 156 | 40.6 | 41.4 | 11.0 | 11.2 | 34.6 | 11.0 |

Paired per-sentence (new - old):

| metric | improved | same | worsened | mean diff (pts) | median diff |
|---|---|---|---|---|---|
| WER | 88 | 27 | 105 | +0.74 | +0.00 |
| CER | 91 | 20 | 109 | +0.18 | +0.00 |

Sign test on per-sentence WER (ties dropped): 88 better / 105 worse, two-sided p = 0.249

| run | RTF (B=1) | synth audio s | mean synth s / real s | trailing silence s |
|---|---|---|---|---|
| old | 0.203 | 3317 | 0.806 | 0.57 |
| new | 0.205 | 2833 | 0.688 | 0.45 |
