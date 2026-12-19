# Fine-tuned NLLB-200 1.3B vs pretrained (aka_Latn), mean sentence chrF

**Subset eval (probe/smoke): not comparable with the full-set baseline.**

## en2tw

| test set | baseline 1.3B | fine-tuned | delta |
|---|---|---|---|
| crowd674 | 43.49 | 1.03 | -42.46 |
| akuapem150 | 54.96 | 1.25 | -53.71 |
| flores_aka | 36.30 | 8.14 | -28.16 |
| flores_twi | 39.60 | 7.41 | -32.19 |
| **macro** | **43.587** | **4.458** | **-39.129** |

## tw2en

| test set | baseline 1.3B | fine-tuned | delta |
|---|---|---|---|
| crowd674 | 48.36 | 1.54 | -46.82 |
| akuapem150 | 58.02 | 1.89 | -56.13 |
| flores_aka | 45.15 | 9.32 | -35.83 |
| flores_twi | 46.80 | 9.33 | -37.47 |
| **macro** | **49.582** | **5.520** | **-44.062** |

updates 6, stop: done, CU spent 0.00, val curve [[3, {'en2tw': 8.24, 'tw2en': 10.5}], [6, {'en2tw': 8.24, 'tw2en': 10.5}]], speed {'updates': 6, 'train_seconds': 26.3, 'examples_per_s': 1.83, 'tokens_per_s': 37, 'updates_per_s': 0.228, 'peak_gpu_gb': None, 'gpu': 'cpu', 'cu_rate': 0.0}
