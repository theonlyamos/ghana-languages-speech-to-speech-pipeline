# Fine-tuned NLLB-200 1.3B vs pretrained (aka_Latn), mean sentence chrF

## en2tw

| test set | baseline 1.3B | fine-tuned | delta |
|---|---|---|---|
| crowd674 | 43.49 | 46.53 | +3.04 |
| akuapem150 | 54.96 | 65.78 | +10.82 |
| flores_aka | 36.30 | 39.91 | +3.61 |
| flores_twi | 39.60 | 43.49 | +3.89 |
| **macro** | **43.587** | **48.928** | **+5.341** |

## tw2en

| test set | baseline 1.3B | fine-tuned | delta |
|---|---|---|---|
| crowd674 | 48.36 | 52.47 | +4.11 |
| akuapem150 | 58.02 | 62.95 | +4.93 |
| flores_aka | 45.15 | 47.06 | +1.91 |
| flores_twi | 46.80 | 48.69 | +1.89 |
| **macro** | **49.582** | **52.793** | **+3.211** |

## pretrained re-scored with this script (should reproduce the baseline on full sets)

- en2tw crowd674: 43.52 (benchmark 43.49)
- en2tw akuapem150: 54.96 (benchmark 54.96)
- en2tw flores_aka: 36.30 (benchmark 36.30)
- en2tw flores_twi: 39.61 (benchmark 39.60)
- tw2en crowd674: 48.33 (benchmark 48.36)
- tw2en akuapem150: 58.02 (benchmark 58.02)
- tw2en flores_aka: 45.15 (benchmark 45.15)
- tw2en flores_twi: 46.76 (benchmark 46.80)

updates 17370, stop: done, CU spent 33.44, val curve [[1000, {'en2tw': 40.63, 'tw2en': 42.9}], [2000, {'en2tw': 41.51, 'tw2en': 43.44}], [3000, {'en2tw': 40.93, 'tw2en': 43.56}], [4000, {'en2tw': 41.19, 'tw2en': 43.88}], [5000, {'en2tw': 41.51, 'tw2en': 43.89}], [6000, {'en2tw': 42.42, 'tw2en': 44.06}], [7000, {'en2tw': 42.37, 'tw2en': 44.86}], [8000, {'en2tw': 42.43, 'tw2en': 43.95}], [9000, {'en2tw': 42.57, 'tw2en': 44.63}], [10000, {'en2tw': 42.91, 'tw2en': 44.7}], [11000, {'en2tw': 43.05, 'tw2en': 44.83}], [12000, {'en2tw': 43.08, 'tw2en': 45.0}], [13000, {'en2tw': 43.27, 'tw2en': 45.23}], [14000, {'en2tw': 43.42, 'tw2en': 45.13}], [15000, {'en2tw': 43.26, 'tw2en': 45.18}], [16000, {'en2tw': 43.08, 'tw2en': 45.49}], [17000, {'en2tw': 43.13, 'tw2en': 45.33}], [17370, {'en2tw': 43.05, 'tw2en': 45.34}]], speed {'updates': 14367, 'train_seconds': 8327.2, 'examples_per_s': 55.21, 'tokens_per_s': 2782, 'updates_per_s': 1.725, 'peak_gpu_gb': 27.2, 'gpu': 'NVIDIA A100-SXM4-80GB', 'cu_rate': 9.6}
