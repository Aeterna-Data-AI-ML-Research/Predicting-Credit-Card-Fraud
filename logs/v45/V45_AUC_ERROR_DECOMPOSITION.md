# V45 AUC Error Decomposition

**NO_SUBMIT=True · 0 GPU pods · Day 1 diagnostic**

## Baseline

- `z_modern_pub` OOF AUC = **0.952598**
- `z_modern_pub+Zr` OOF AUC = **0.952652** (Δ = 5.36 e-5)
- Pair ranking error (1−AUC) = **0.047402** (4.740%)
- Positives = 11689 / 699960
- Public tip 0.95726 − OOF 0.952652 = **0.004608** (not same population; diagnostic only)

## Fraud rank percentiles (higher = ranked more fraudulent)

| p10 | p25 | p50 | p75 | p90 | frac&lt;0.5 | frac&lt;0.9 | frac bottom 10% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8451 | 0.9465 | 0.9850 | 0.9952 | 0.9983 | 0.0106 | 0.1584 | 0.0000 |

## AUC error by score decile (of positives)

| decile | n_pos | mean P(neg&gt;pos) | score lo | score hi |
|---:|---:|---:|---:|---:|
| 0 | 0 | — | 7.14326e-07 | 0.100001 |
| 1 | 13 | 0.8465 | 0.100001 | 0.2 |
| 2 | 23 | 0.7414 | 0.2 | 0.3 |
| 3 | 28 | 0.6457 | 0.3 | 0.4 |
| 4 | 60 | 0.5414 | 0.4 | 0.5 |
| 5 | 120 | 0.4313 | 0.5 | 0.6 |
| 6 | 215 | 0.3363 | 0.6 | 0.700001 |
| 7 | 406 | 0.2325 | 0.700001 | 0.799999 |
| 8 | 986 | 0.1283 | 0.799999 | 0.899999 |
| 9 | 9838 | 0.0133 | 0.899999 | 0.999999 |

## Error by regime (positives)

| regime | n_pos | n_all | fraud_rate | mean_pair_err | AUC in regime |
|---|---:|---:|---:|---:|---:|
| low_vel | 83 | 70275 | 0.00118 | 0.1972 | 0.953917 |
| low_risk | 112 | 69902 | 0.00160 | 0.1913 | 0.940170 |
| high_vel | 11357 | 585830 | 0.01939 | 0.0448 | 0.948724 |
| high_risk | 4236 | 83768 | 0.05057 | 0.0247 | 0.937603 |
| new_merchant | 5052 | 106720 | 0.04734 | 0.0247 | 0.943176 |
| vpn | 1550 | 23665 | 0.06550 | 0.0195 | 0.946060 |
| cvv_retry>0 | 5699 | 57872 | 0.09848 | 0.0137 | 0.935764 |
| ai_scam_flag | 350 | 2299 | 0.15224 | 0.0120 | 0.939261 |
| foreign | 1521 | 12098 | 0.12572 | 0.0104 | 0.950590 |

## Zones

| zone | n | frauds | rate |
|---|---:|---:|---:|
| Z1 | 12736 | 0 | 0.00000000 |
| Z2 | 7436 | 0 | 0.00000000 |
| Z3 | 22573 | 0 | 0.00000000 |
| Z4 | 12446 | 0 | 0.00000000 |
| ZALL | 39149 | 0 | 0.00000000 |

Hard `Zr` vs raw on OOF: ΔAUC = **5.36 e-5** (zones help OOF slightly here; public tip still uses them for rank hygiene).

## Cross-fold consistency of hard positives

| fold | AUC | n hard-in-fold | hard share |
|---:|---:|---:|---:|
| 0 | 0.951780 | 486 | 0.208 |
| 1 | 0.952560 | 483 | 0.207 |
| 2 | 0.957469 | 402 | 0.172 |
| 3 | 0.952855 | 467 | 0.200 |
| 4 | 0.948396 | 499 | 0.214 |

## Residual conditional on base score (Platt)

Platt(s) AUC=0.952531, Brier=0.013038

| decile | n | fraud_rate | mean_p | mean_resid | mean_abs_resid |
|---:|---:|---:|---:|---:|---:|
| 0 | 69996 | 0.00000 | 0.00000 | -0.00000 | 0.00000 |
| 1 | 69996 | 0.00019 | 0.00000 | 0.00019 | 0.00019 |
| 2 | 69996 | 0.00033 | 0.00000 | 0.00033 | 0.00033 |
| 3 | 69996 | 0.00040 | 0.00000 | 0.00040 | 0.00040 |
| 4 | 69996 | 0.00086 | 0.00001 | 0.00085 | 0.00087 |
| 5 | 69996 | 0.00171 | 0.00008 | 0.00164 | 0.00179 |
| 6 | 69995 | 0.00307 | 0.00054 | 0.00254 | 0.00360 |
| 7 | 69997 | 0.00580 | 0.00363 | 0.00217 | 0.00938 |
| 8 | 69996 | 0.01409 | 0.02398 | -0.00989 | 0.03728 |
| 9 | 69996 | 0.14055 | 0.13904 | 0.00151 | 0.21964 |

## Headroom (OOF math)

- To reach OOF 0.958: need to eliminate **11.40%** of current pair errors
- To reach OOF 0.960: need **15.62%**
- Public 0.958/0.960 targets are not the same as OOF targets.

## Implications for V45

1. Hardest positives concentrate in regime **`low_vel`** — specialist / LLR / HPR focus.
2. Mid–high score deciles of positives still show non-trivial pair error → ranking repair (R2) is warranted.
3. Zone hard-zero is statistically soft: see Bayesian section in Day1 status.
4. Next: R1-B/E density ratios + R2 hard-pair ranking on frozen z_modern.
