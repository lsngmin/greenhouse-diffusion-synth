## Table 1. Training and test windows

| Greenhouse | Train windows (2-week / full) | Test windows |
|---|---|---|
| Cartagena winter | 168 / 1,181 | 1,214 |
| Cartagena summer | 168 / 777 | 960 |
| Navarra winter | 108 / 790 | 784 |
| Álava winter | 56 / 381 | 416 |

## Table 2. Generation and forecasting I/O (fixed by scripts/gen_synth.py and src/forecast.py)

| Stage | Input | Output |
|---|---|---|
| Unconditional generation | – | External variables, indoor temperature |
| Conditional generation | External variables | Indoor temperature |
| Forecasting | External variables, indoor temperature | Indoor temperature |

## Table 3. Gradient updates selected on the validation split (real data only, validation MAE in °C)

| Model | Period | 380 | 760 | 1,520 | 3,040 | 6,080 | Selected |
|---|---|---|---|---|---|---|---|
| patchtst | 14d | 1.725 | 1.709 | 1.897 | 2.110 | 2.084 | 760 |
| patchtst | full | 1.632 | 1.364 | 1.280 | 1.267 | 1.367 | 3,040 |
| gru | 14d | 2.011 | 1.722 | 1.845 | 2.102 | 2.229 | 760 |
| gru | full | 2.928 | 2.525 | 1.776 | 1.341 | 1.274 | 6,080 |

Training settings as in the paper (fixed in src/forecast.py and scripts/04_forecast.sh)

| Setting | PatchTST | GRU |
|---|---|---|
| Gradient updates (2-week / full) | 760 / 3,040 | 760 / 6,080 |
| Loss, optimizer | MSE, Adam | MSE, Adam |
| Learning rate, batch size | 0.001 (cosine decay), 64 | 0.001 (cosine decay), 64 |
| Dropout | 0.1 | 0.1 |
| Seeds | 5 | 5 |

## Table 4. Indoor temperature forecast MAE by training data (°C)

| Training data | PatchTST 2-week | PatchTST full | GRU 2-week | GRU full |
|---|---|---|---|---|
| Real data | 2.06 ± 0.06 | 1.48 ± 0.08 | 2.34 ± 0.10 | 1.30 ± 0.02 |
| Unconditional diffusion | 2.17 ± 0.07 | 1.48 ± 0.07 | 2.53 ± 0.10 | 1.28 ± 0.03 |
| Conditional diffusion | 2.15 ± 0.07 | 1.39 ± 0.05 | 2.47 ± 0.10 | 1.24 ± 0.04 |
| GAN | 4.22 ± 0.18 | 1.92 ± 0.10 | 4.14 ± 0.12 | 1.69 ± 0.04 |
| Real data duplicated | 2.10 ± 0.04 | 1.48 ± 0.09 | 2.35 ± 0.08 | 1.30 ± 0.02 |
| Real + unconditional diffusion | 2.10 ± 0.06 | 1.36 ± 0.06 | 2.43 ± 0.07 | 1.22 ± 0.05 |
| Real + conditional diffusion | 2.11 ± 0.06 | 1.42 ± 0.08 | 2.41 ± 0.08 | 1.25 ± 0.02 |
| Real + GAN | 2.23 ± 0.03 | 1.55 ± 0.06 | 2.69 ± 0.08 | 1.36 ± 0.02 |

Change (%) of synthetic-only training vs. real data (Fig. 2)

| Training data | PatchTST 2-week | PatchTST full | GRU 2-week | GRU full |
|---|---|---|---|---|
| Unconditional diffusion | +5.7 | -0.3 | +8.1 | -1.3 |
| Conditional diffusion | +4.4 | -6.3 | +5.5 | -4.2 |
| GAN | +105.2 | +29.4 | +76.8 | +30.0 |

Change (%) of real + synthetic vs. real data duplicated (Fig. 3)

| Training data | PatchTST 2-week | PatchTST full | GRU 2-week | GRU full |
|---|---|---|---|---|
| Real + unconditional diffusion | -0.2 | -8.2 | +3.2 | -6.2 |
| Real + conditional diffusion | +0.5 | -4.3 | +2.6 | -3.5 |
| Real + GAN | +6.2 | +4.8 | +14.4 | +5.1 |

## Table 5. PatchTST MAE under other conditions

| Condition, target | Period | Real | Conditional | Unconditional |
|---|---|---|---|---|
| Cartagena summer, temperature | 2-week | 1.47 ± 0.25 | 1.33 ± 0.18 | 1.44 ± 0.22 |
| Cartagena summer, temperature | full | 0.85 ± 0.05 | 1.12 ± 0.06 | 1.10 ± 0.03 |
| Navarra winter, temperature | 2-week | 3.98 ± 0.30 | 3.93 ± 0.23 | 3.64 ± 0.12 |
| Navarra winter, temperature | full | 1.51 ± 0.04 | 1.54 ± 0.02 | 1.64 ± 0.02 |
| Navarra winter, humidity | 2-week | 10.96 ± 0.75 | 11.02 ± 0.51 | 8.56 ± 0.58 |
| Navarra winter, humidity | full | 4.87 ± 0.16 | 4.91 ± 0.18 | 5.35 ± 0.08 |
| Álava winter, temperature | 2-week | 3.18 ± 0.14 | 3.12 ± 0.13 | 3.26 ± 0.17 |
| Álava winter, temperature | full | 2.34 ± 0.09 | 2.25 ± 0.04 | 2.37 ± 0.05 |
| Álava winter, humidity | 2-week | 9.96 ± 0.29 | 10.72 ± 0.74 | 9.94 ± 0.19 |
| Álava winter, humidity | full | 7.47 ± 0.19 | 7.41 ± 0.09 | 7.93 ± 0.22 |

## Table 6. Statistical similarity and discriminative score, full-winter synthetic data

| Metric | Real | Unconditional diffusion | Conditional diffusion | GAN |
|---|---|---|---|---|
| Correlation difference | – | 0.307 | 0.024 | 0.124 |
| 12-h autocorrelation | -0.63 | -0.59 | -0.62 | -0.63 |
| ΔT mean (°C) | 2.27 | 1.80 | 2.49 | 2.33 |
| ΔT standard deviation (°C) | 3.30 | 2.56 | 2.93 | 3.34 |
| Discriminative score | – | 0.057 | 0.019 | 0.091 |

Discriminative score per seed, |accuracy − 0.5|: Unconditional diffusion 0.071, 0.009, 0.090; Conditional diffusion 0.023, 0.002, 0.032; GAN 0.004, 0.266, 0.005
